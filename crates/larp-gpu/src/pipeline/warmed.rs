//! `warm_up = all` (`LARP_WARM=all`) without pipeline binaries: every title pipeline the list
//! of earlier runs names is made at the menu, without the device's pipeline cache
//! (`larp_vk::uncached`), and released. The driver keeps what it compiled in its own cache on
//! disk, so a draw that asks for one later makes it from there, and nothing of it stays in the
//! process: the device's cache, held whole in memory, keeps only the pipelines drawn with.
//!
//! `vulkan.warmed-<id>` in the cache folder (`super::cache::dir`) lists the title pipelines made
//! so, by the title's key (`super::make::key_of`), after a first line that names the translator
//! (`crate::shader_cache::build_id`: its sources and settings, not the executable) and the card
//! and driver; `<id>` is a hash of that line, so the plain and the capture build (whose
//! translations differ where it counts ray sites) each keep their own list and do not begin the
//! other's anew. A start with the same translator on the same driver passes over a listed one
//! before its shaders are translated. A pipeline the driver's cache let go since is compiled at
//! its first draw, as one not warmed is.

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::{Mutex, OnceLock};

/// The list's name before it named its translator (deleted).
const OLD_FILE: &str = "vulkan.warmed";

/// The title pipelines warmed, by key, and the list, appended to.
struct Warmed {
    keys: HashSet<String>,
    file: Option<File>,
}

/// Whether every listed title pipeline is made at the start (`LARP_WARM=all`).
pub(crate) fn all() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| std::env::var("LARP_WARM").is_ok_and(|v| v.trim() == "all"))
}

/// Whether warmed pipelines are made without the device's cache and listed here: with
/// `LARP_WARM=all`, the cache folder set and no pipeline binaries (`super::binaries`).
pub(crate) fn on() -> bool {
    list().is_some()
}

fn list() -> Option<&'static Mutex<Warmed>> {
    static LIST: OnceLock<Option<Mutex<Warmed>>> = OnceLock::new();
    if let Some(list) = LIST.get() {
        return list.as_ref();
    }
    if !all() {
        return None;
    }
    // (none until the device is made, and asked again then)
    let host = crate::host::host()?;
    LIST.get_or_init(|| {
        if super::binaries::on() {
            return None;
        }
        let dir = super::cache::dir()?;
        let _ = std::fs::remove_file(dir.join(OLD_FILE));
        let head = format!(
            "translator {} {}",
            crate::shader_cache::build_id(),
            super::binaries::identity(host.device.vk()).trim_end()
        );
        let path = dir.join(format!("vulkan.warmed-{}", &blake3::hash(head.as_bytes()).to_hex()[..16]));
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let mut lines = text.lines();
        let warmed = if lines.next() == Some(head.as_str()) {
            Warmed {
                keys: lines.map(str::to_owned).collect(),
                file: OpenOptions::new().append(true).open(&path).ok(),
            }
        } else {
            Warmed {
                keys: HashSet::new(),
                file: std::fs::write(&path, format!("{head}\n"))
                    .and_then(|()| OpenOptions::new().append(true).open(&path))
                    .ok(),
            }
        };
        tracing::info!(
            warmed = warmed.keys.len(),
            "pipelines: every listed one made at the start without the device's pipeline cache, the driver's \
             own cache on disk keeping it, and released; those warmed at an earlier start with this translator and driver passed \
             over (LARP_WARM=all)"
        );
        Some(Mutex::new(warmed))
    })
    .as_ref()
}

/// Whether the title pipeline of key `key` was warmed at an earlier start of this build.
pub(crate) fn has(key: &str) -> bool {
    list().is_some_and(|l| {
        l.lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys
            .contains(key)
    })
}

/// The title pipeline of key `key` is warmed.
pub(crate) fn note(key: &str) {
    let Some(list) = list() else { return };
    let mut l = list.lock().unwrap_or_else(|e| e.into_inner());
    if l.keys.insert(key.to_owned())
        && let Some(f) = l.file.as_mut()
    {
        let _ = f.write_all(format!("{key}\n").as_bytes());
    }
}
