//! Title pipelines' compiled code on disk, pipeline by pipeline (`larp_vk::binaries`), as the
//! D3D12 host kept a blob for each: a pipeline is read back when it is made again and nothing
//! of it stays in memory, so every one of the title's 90,000 can be made ahead, where one
//! pipeline cache holding them all would hold some 20 GB in the process.
//!
//! In the cache folder (`super::cache::dir`):
//! - `vulkan.bins`: each pipeline's binaries, compressed, one record after another;
//! - `vulkan.bins.idx`: a line for each record, written after it: the pipeline's name
//!   (`super::cache::name`), where its record begins, and its length. A later line for a name
//!   replaces an earlier one; a line past the end of `vulkan.bins` (a run ended mid-write) is
//!   passed over;
//! - `vulkan.bins.id`: the card and driver they are for. With another, both files are begun
//!   anew: no other driver takes them;
//! - `vulkan.bins.warm`: the title pipelines warmed into them (`super::make`), by the title's
//!   key (its shaders and state), with the name each was kept under, after a first line that
//!   names this build (the executable's size and time). A start of the same build passes over
//!   a listed one whose name is kept without translating its shaders; another build's list is
//!   begun anew, as its translations may differ.
//!
//! A record is zlib's compression of: the binaries' count, the length of the driver's key for
//! the pipeline's create info and the key, then for each binary its key's length, the key, its
//! data's length and the data (lengths as little-endian `u32`), after the uncompressed length
//! (`u32`). A pipeline the driver keeps itself (`larp_vk::Made::Internal`)
//! has a record of no binaries: the name alone says it was made.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use larp_vk::{Binary, PipelineBinaries};

const PACK: &str = "vulkan.bins";
const INDEX: &str = "vulkan.bins.idx";
const ID: &str = "vulkan.bins.id";
const WARM: &str = "vulkan.bins.warm";

/// The store, once the device is made with binaries ([`store`]).
struct Store {
    /// Where each pipeline's record is: its start and length.
    index: Mutex<HashMap<String, (u64, u32)>>,
    /// The records, read from.
    pack: File,
    /// The writer: the records' file and the index, appended to, and the records' length.
    writer: Mutex<Option<(File, File, u64)>>,
    /// Title pipelines warmed, by the title's key: their names; and the list, appended to.
    warm: Mutex<(HashMap<String, String>, Option<File>)>,
}

/// Pipelines read back, written, and the bytes written.
pub(crate) static READ: AtomicU64 = AtomicU64::new(0);
pub(crate) static WRITTEN: AtomicU64 = AtomicU64::new(0);
pub(crate) static WRITTEN_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether pipelines are kept as binaries here: the cache folder is set and the device makes
/// them. Then the device's pipeline cache keeps none of the title's.
pub(crate) fn on() -> bool {
    store().is_some()
}

/// Deletes the binaries kept in `dir` (they are kept with `LARP_VK_BINARIES=1` alone), saying
/// how much they held.
pub(crate) fn remove(dir: &Path) {
    let files = [PACK, INDEX, ID, WARM].map(|f| dir.join(f));
    let size: u64 = files
        .iter()
        .filter_map(|f| std::fs::metadata(f).ok())
        .map(|m| m.len())
        .sum();
    if !files.iter().any(|f| f.exists()) {
        return;
    }
    for f in &files {
        let _ = std::fs::remove_file(f);
    }
    tracing::info!(
        mb = format_args!("{:.1}", size as f64 / 1e6),
        "pipeline binaries: those kept by an earlier run are deleted (they are kept with LARP_VK_BINARIES=1 alone)"
    );
}

/// Whether the binaries of the last run were this folder's: then the whole pipeline cache of
/// before them is neither given to the device nor kept (`super::cache::prepare_host`).
pub(crate) fn used_before(dir: &Path) -> bool {
    dir.join(ID).exists()
}

fn store() -> Option<&'static Store> {
    static STORE: OnceLock<Option<Store>> = OnceLock::new();
    if let Some(store) = STORE.get() {
        return store.as_ref();
    }
    // (none until the device is made, and asked again then)
    let host = crate::host::host()?;
    STORE
        .get_or_init(|| {
            let dir = super::cache::dir()?;
            let device = host.device.vk();
            if !device.caps.pipeline_binary {
                return None;
            }
            match open(dir, &identity(device)) {
                Ok(store) => Some(store),
                Err(e) => {
                    tracing::warn!(error = %e, dir = %dir.display(), "pipeline binaries: not kept (their files)");
                    None
                }
            }
        })
        .as_ref()
}

/// The card and driver binaries are for.
pub(super) fn identity(device: &larp_vk::Device) -> String {
    let p = &device.props;
    let uuid: String = p
        .pipeline_cache_uuid
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    format!(
        "{:04x} {:04x} {:08x} {uuid}\n",
        p.vendor_id, p.device_id, p.driver_version
    )
}

fn open(dir: &Path, id: &str) -> std::io::Result<Store> {
    std::fs::create_dir_all(dir)?;
    let same = std::fs::read_to_string(dir.join(ID)).is_ok_and(|saved| saved == id);
    if !same {
        if dir.join(PACK).exists() {
            tracing::info!(
                "pipeline binaries: those kept were another card's or driver's; every pipeline is made anew"
            );
        }
        File::create(dir.join(PACK))?;
        File::create(dir.join(INDEX))?;
        std::fs::write(dir.join(ID), id)?;
    }
    let pack = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(dir.join(PACK))?;
    let len = pack.metadata()?.len();
    let mut index = HashMap::new();
    let mut past_end = 0u32;
    for line in std::fs::read_to_string(dir.join(INDEX))
        .unwrap_or_default()
        .lines()
    {
        let mut words = line.split(' ');
        let (Some(name), Some(at), Some(n)) = (words.next(), words.next(), words.next()) else {
            continue;
        };
        let (Ok(at), Ok(n)) = (at.parse::<u64>(), n.parse::<u32>()) else {
            continue;
        };
        if at + u64::from(n) > len {
            past_end += 1;
            continue;
        }
        index.insert(name.to_owned(), (at, n));
    }
    let index_file = OpenOptions::new()
        .append(true)
        .create(true)
        .open(dir.join(INDEX))?;
    let warm = warm_list(&dir.join(WARM), same);
    tracing::info!(
        pipelines = index.len(),
        mb = format_args!("{:.1}", len as f64 / 1e6),
        past_end,
        warmed = warm.0.len(),
        "pipeline binaries: those kept, read back when each is made"
    );
    Ok(Store {
        index: Mutex::new(index),
        pack: pack.try_clone()?,
        writer: Mutex::new(Some((pack, index_file, len))),
        warm: Mutex::new(warm),
    })
}

/// This build: the executable's size and time.
pub(super) fn build() -> String {
    let meta = std::env::current_exe().and_then(std::fs::metadata);
    let (size, time) = meta.map_or((0, 0), |m| {
        let time = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        (m.len(), time.map_or(0, |t| t.as_secs()))
    });
    format!("build {size} {time}")
}

/// The list of warmed pipelines at `path`, if it is this build's and the binaries are kept
/// (`same`), else begun anew; and the list to append to.
fn warm_list(path: &Path, same: bool) -> (HashMap<String, String>, Option<File>) {
    let build = build();
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut lines = text.lines();
    if same && lines.next() == Some(build.as_str()) {
        let listed = lines
            .filter_map(|l| l.split_once(' '))
            .map(|(key, name)| (key.to_owned(), name.to_owned()))
            .collect();
        return (listed, OpenOptions::new().append(true).open(path).ok());
    }
    let file = std::fs::write(path, format!("{build}\n"))
        .and_then(|()| OpenOptions::new().append(true).open(path))
        .ok();
    (HashMap::new(), file)
}

/// Whether the title pipeline of key `key` was warmed at an earlier start of this build and
/// its binaries are kept.
pub(crate) fn warmed(key: &str) -> bool {
    let Some(s) = store() else { return false };
    let name = s
        .warm
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .0
        .get(key)
        .cloned();
    name.is_some_and(|n| has(&n))
}

/// The title pipeline of key `key` is kept under `name`, if it is kept.
pub(crate) fn note_warmed(key: &str, name: &str) {
    let Some(s) = store() else { return };
    if !has(name) {
        return;
    }
    let mut warm = s.warm.lock().unwrap_or_else(|e| e.into_inner());
    if warm.0.get(key).is_some_and(|n| n == name) {
        return;
    }
    warm.0.insert(key.to_owned(), name.to_owned());
    if let Some(f) = warm.1.as_mut() {
        let _ = f.write_all(format!("{key} {name}\n").as_bytes());
    }
}

/// Whether the pipeline `name` was kept.
pub(crate) fn has(name: &str) -> bool {
    store().is_some_and(|s| {
        s.index
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(name)
    })
}

/// The binaries kept for `name`, if they read back whole (none for one the driver keeps).
pub(crate) fn get(name: &str) -> Option<PipelineBinaries> {
    let s = store()?;
    let (at, n) = *s
        .index
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(name)?;
    let mut record = vec![0u8; n as usize];
    read_at(&s.pack, &mut record, at).ok()?;
    let bins = decode(&record);
    if bins.is_some() {
        READ.fetch_add(1, Relaxed);
    }
    bins
}

/// Keeps `bins` as the pipeline `name`'s.
pub(crate) fn put(name: &str, bins: &PipelineBinaries) {
    let Some(s) = store() else { return };
    let record = encode(bins);
    let mut writer = s.writer.lock().unwrap_or_else(|e| e.into_inner());
    let Some((pack, index, len)) = writer.as_mut() else {
        return;
    };
    let at = *len;
    let written = pack
        .write_all(&record)
        .and_then(|()| index.write_all(format!("{name} {at} {}\n", record.len()).as_bytes()));
    match written {
        Ok(()) => {
            *len += record.len() as u64;
            s.index
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(name.to_owned(), (at, record.len() as u32));
            WRITTEN.fetch_add(1, Relaxed);
            WRITTEN_BYTES.fetch_add(record.len() as u64, Relaxed);
        }
        Err(e) => {
            tracing::warn!(error = %e, "pipeline binaries: not written; none are kept from now on (the disk?)");
            *writer = None;
        }
    }
}

/// A record of `bins` (module comment).
fn encode(kept: &PipelineBinaries) -> Vec<u8> {
    let bins = &kept.binaries;
    let size = 8
        + kept.key.len()
        + bins
            .iter()
            .map(|b| 8 + b.key.len() + b.data.len())
            .sum::<usize>();
    let mut raw = Vec::with_capacity(size);
    raw.extend_from_slice(&(bins.len() as u32).to_le_bytes());
    for part in std::iter::once(&kept.key).chain(bins.iter().flat_map(|b| [&b.key, &b.data])) {
        raw.extend_from_slice(&(part.len() as u32).to_le_bytes());
        raw.extend_from_slice(part);
    }
    let mut out = vec![0u8; 4 + zlib_rs::compress_bound(raw.len())];
    out[..4].copy_from_slice(&(raw.len() as u32).to_le_bytes());
    let (packed, rc) = zlib_rs::compress_slice(&mut out[4..], &raw, zlib_rs::DeflateConfig::new(1));
    if rc != zlib_rs::ReturnCode::Ok {
        // (stored as it is: a length of 0 says so)
        out.truncate(4);
        out[..4].copy_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&raw);
        return out;
    }
    let n = 4 + packed.len();
    out.truncate(n);
    out
}

/// The binaries of a record, if it is whole.
fn decode(record: &[u8]) -> Option<PipelineBinaries> {
    let u32_at = |b: &[u8], at: usize| {
        Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize)
    };
    let n = u32_at(record, 0)?;
    let raw = if n == 0 {
        record[4..].to_vec()
    } else {
        let mut raw = vec![0u8; n];
        let (out, rc) =
            zlib_rs::decompress_slice(&mut raw, &record[4..], zlib_rs::InflateConfig::default());
        if rc != zlib_rs::ReturnCode::Ok || out.len() != n {
            return None;
        }
        raw
    };
    let count = u32_at(&raw, 0)?;
    let mut at = 4;
    let mut part = |raw: &[u8]| {
        let len = u32_at(raw, at)?;
        let bytes = raw.get(at + 4..at + 4 + len)?.to_vec();
        at += 4 + len;
        Some(bytes)
    };
    let key = part(&raw)?;
    let mut binaries = Vec::with_capacity(count.min(16));
    for _ in 0..count {
        let key = part(&raw)?;
        let data = part(&raw)?;
        binaries.push(Binary { key, data });
    }
    Some(PipelineBinaries { key, binaries })
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], mut at: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        let n = file.seek_read(&mut buf[done..], at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        done += n;
        at += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_read_back() {
        let kept = PipelineBinaries {
            key: vec![7; 32],
            binaries: vec![
                Binary {
                    key: vec![1; 32],
                    data: (0..5000u32).flat_map(|i| (i % 7).to_le_bytes()).collect(),
                },
                Binary {
                    key: vec![2; 20],
                    data: vec![],
                },
            ],
        };
        assert_eq!(decode(&encode(&kept)), Some(kept));
        let none = PipelineBinaries::default();
        assert_eq!(decode(&encode(&none)), Some(none));
        let record = encode(&PipelineBinaries {
            key: vec![],
            binaries: vec![Binary {
                key: vec![3],
                data: vec![9; 100],
            }],
        });
        assert_eq!(decode(&record[..record.len() - 1]), None);
    }
}
