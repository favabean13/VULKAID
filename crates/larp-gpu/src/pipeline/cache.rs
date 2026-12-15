//! Compiled host pipelines kept on disk: the host device's Vulkan pipeline cache, saved whole
//! and given to the device at the next start, and the names of the pipelines it holds.
//!
//! - A pipeline's name is a hash of all that its host description holds ([`name`]: kind, root
//!   signature, the translated shaders' code, which changes when a translation does, and the
//!   graphics state).
//! - `vulkan.cache` in the cache folder is `vkGetPipelineCacheData`'s whole answer, given back
//!   at the next start ([`prepare_host`]); `vulkan.names` lists, one to a line, the pipelines
//!   made into it. Both are written by one writer thread below normal priority, to a temporary
//!   name and renamed when whole (the names after the cache that holds them): at most every
//!   2 minutes while new pipelines are made, and at the end.
//! - The names are taken only while the saved cache is this device's: its header's vendor,
//!   device and `pipelineCacheUUID` are the device's. With another card or driver the driver
//!   takes nothing of the data, so every pipeline is made again, and the list is written anew.
//! - A graphics or mesh pipeline made at the menu only to warm the cache is not made when it is
//!   in the list ([`unless_on_disk`]): a draw that asks for it makes it from the cache.
//! - The list of the title's creations (`created`) is appended to by the writer (at most every
//!   20 s, from the sweep), and at the end.

use crate::pso::Pso;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};


/// The cache's folder for pipelines: the cache and its names, and the lists of the title's
/// creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

const CACHE_FILE: &str = "vulkan.cache";
const NAMES_FILE: &str = "vulkan.names";

/// Keeps compiled pipelines and the lists of the title's creations in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// Appends the title's creations the list on disk lacks (`super::created::save`), and says so.
pub(crate) fn save_created() {
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => {
            tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved")
        }
        _ => {}
    }
}

/// `VkPipelineCacheHeaderVersionOne`: its length, version, vendor, device and UUID.
const HEADER: usize = 32;

/// The saved cache's header, and the names listed with it ([`prepare_host`]).
static SAVED: OnceLock<([u8; HEADER], HashSet<String>)> = OnceLock::new();

/// Called before the host device is made: gives it the saved cache, and keeps the names
/// listed with it for [`known`].
pub(crate) fn prepare_host() {
    let Some(dir) = DIR.get() else { return };
    // The D3D12 host's blobs (one file each, many GB): nothing reads them now.
    let old: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n == "blobs" || n.starts_with("blobs-"))
        .collect();
    if !old.is_empty() {
        tracing::info!(dir = %dir.display(), ?old, "pipeline cache: the D3D12 host's blob folders here are no longer read and can be deleted");
    }
    // Kept pipeline by pipeline since (`super::binaries`): the cache of before is let go.
    let binaries = std::env::var_os("LARP_VK_BINARIES").is_some_and(|v| v == "1");
    if !binaries {
        super::binaries::remove(dir);
    } else if super::binaries::used_before(dir) {
        let size = std::fs::metadata(dir.join(CACHE_FILE)).map_or(0, |m| m.len());
        if size > 0 {
            tracing::info!(
                mb = format_args!("{:.1}", size as f64 / 1e6),
                "pipeline cache: the whole cache of before is deleted; pipelines are kept one by one now"
            );
        }
        let _ = std::fs::remove_file(dir.join(CACHE_FILE));
        let _ = std::fs::remove_file(dir.join(NAMES_FILE));
        return;
    }
    let Ok(data) = std::fs::read(dir.join(CACHE_FILE)) else {
        return;
    };
    let Some(header) = data
        .get(..HEADER)
        .and_then(|h| <[u8; HEADER]>::try_from(h).ok())
    else {
        return;
    };
    let names: HashSet<String> = std::fs::read_to_string(dir.join(NAMES_FILE))
        .map(|text| text.lines().map(str::to_owned).collect())
        .unwrap_or_default();
    tracing::info!(
        mb = format_args!("{:.1}", data.len() as f64 / 1e6),
        pipelines = names.len(),
        "pipeline cache: the saved one given to the host device"
    );
    crate::gpu::use_pipeline_cache(data);
    let _ = SAVED.set((header, names));
}

/// The names of the pipelines the device's cache holds from the start: those saved with it, if
/// it is this device's (module comment).
fn known() -> &'static HashSet<String> {
    static KNOWN: OnceLock<HashSet<String>> = OnceLock::new();
    KNOWN.get_or_init(|| {
        let (Some((header, names)), Some(host)) = (SAVED.get(), crate::host::host()) else { return HashSet::new() };
        let props = &host.device.vk().props;
        let word = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().unwrap_or_default());
        let this = word(8) == props.vendor_id && word(12) == props.device_id && header[16..] == props.pipeline_cache_uuid;
        if this {
            names.clone()
        } else {
            tracing::info!("pipeline cache: the saved one is another card's or driver's; every pipeline is made again");
            STALE.store(1, Relaxed);
            HashSet::new()
        }
    })
}

/// 1: the names on disk are not the cache's (another card or driver), and are written anew.
static STALE: AtomicU64 = AtomicU64::new(0);

/// Host pipelines made since the start, and of them those the saved cache held.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// Names of the pipelines made this run and not in the saved list, in order; `NAMES_SAVED`
/// of them are on disk.
static NEW_NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());
static NAMES_SAVED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, the pipeline, and since when
/// (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = label_now();
    let zone = larp_tracy::Zone::at(larp_tracy::location!("pipeline: create"));
    zone.text(format_args!("{label}"));
    CALLS.lock().unwrap_or_else(|e| e.into_inner()).push((
        thread,
        format!("{name} {label}"),
        since,
    ));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.2) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations running at that
/// moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}creation of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

/// A pipeline's name: the hash of what its host description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root]
        .into_iter()
        .chain(code.iter().copied())
        .chain([state.as_bytes()])
    {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

thread_local! {
    /// This thread makes a pipeline only to warm the cache ([`unless_on_disk`]), and whether
    /// [`pipeline`] passed one over because the cache had it.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// `make`'s result and whether it was passed over: with `warming`, a graphics or mesh pipeline
/// [`pipeline`] is asked for on this thread meanwhile is not created if the saved cache holds
/// it; `make` then sees the creation fail, and says nothing of it ([`passed_over`]). For a
/// pipeline made at the menu only to warm the cache (`super::make`).
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    ASKED_NAME.take();
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

thread_local! {
    /// The name of the pipeline [`pipeline`] was last asked for on this thread.
    static ASKED_NAME: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// The name of the pipeline [`pipeline`] was last asked for on this thread, since the last
/// [`unless_on_disk`].
pub(crate) fn asked_name() -> Option<String> {
    ASKED_NAME.take()
}

/// Whether [`pipeline`] passed over the creation it was last asked for on this thread
/// ([`unless_on_disk`]): not a failure, and not to be tried another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Pipelines not created because the saved cache held them ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// A time measured many times: how many, the total and the longest, in microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!(
            "{} in {:.1} ms, longest {:.1} ms",
            self.0[0].load(Relaxed),
            ms(1),
            ms(2)
        )
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

/// Creation by kind ([`KINDS`]): of pipelines the saved cache held, and of the others.
static FROM_CACHE: [Timed; 3] = [const { Timed::new() }; 3];
static COMPILED: [Timed; 3] = [const { Timed::new() }; 3];
/// Saves of the cache: their times, and the bytes of the last.
static SAVES: Timed = Timed::new();
static SAVED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The pipeline named `name`, of `kind`, by `create`.
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl FnOnce() -> windows::core::Result<Pso>,
) -> windows::core::Result<Pso> {
    ASKED_NAME.set(Some(name.to_owned()));
    let binaries = super::binaries::on();
    let held = if binaries { super::binaries::has(name) } else { known().contains(name) };
    if held && WARMING.get().0 && kind != "compute" {
        WARMING.set((true, true));
        PASSED_OVER.fetch_add(1, Relaxed);
        return Err(windows::core::Error::from(
            windows::Win32::Foundation::E_ABORT,
        ));
    }
    let kind = KINDS
        .iter()
        .position(|&k| k == kind)
        .unwrap_or(KINDS.len() - 1);
    let _marked = crate::parwaits::marked(crate::parwaits::M_PIPES);
    let began = Instant::now();
    // A graphics or mesh pipeline made only to warm (`super::warmed`): not in the device's cache.
    let uncached = kind != 0 && WARMING.get().0 && super::warmed::on();
    let (pso, held) = {
        let _call = call(name);
        match crate::host::host().filter(|_| binaries) {
            Some(host) => {
                let from = held.then(|| super::binaries::get(name)).flatten();
                let (pso, made) = larp_vk::binaries(host.device.vk(), from, create);
                let pso = pso?;
                let loaded = match made {
                    larp_vk::Made::Captured(bins) => {
                        super::binaries::put(name, &bins);
                        false
                    }
                    larp_vk::Made::Internal if !held => {
                        super::binaries::put(name, &larp_vk::PipelineBinaries::default());
                        false
                    }
                    larp_vk::Made::Internal | larp_vk::Made::Loaded => true,
                    larp_vk::Made::Plain => held,
                };
                (pso, loaded)
            }
            None if uncached => (larp_vk::uncached(create)?, held),
            None => (create()?, held),
        }
    };
    let took = began.elapsed();
    // Its programs, by hash: the breadcrumbs name the draws and dispatches it runs.
    let label = label_now();
    if !label.is_empty() {
        pso.set_name(&label);
    }
    MADE.fetch_add(1, Relaxed);
    if held {
        LOADED.fetch_add(1, Relaxed);
        FROM_CACHE[kind].add(took);
    } else {
        COMPILED[kind].add(took);
        if DIR.get().is_some() && !binaries && !uncached {
            NEW_NAMES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(name.to_owned());
        }
    }
    crate::host::trail(|| {
        let from = if held { "from the cache" } else { "compiled" };
        format!(
            "pipeline cache: made {} in {:.1} ms ({from})",
            label_now(),
            took.as_secs_f64() * 1e3
        )
    });
    Ok(pso)
}

/// What the writer is given.
enum Job {
    /// The device's cache and the names made into it.
    Cache,
    /// The list of the title's creations, and the counts' line after it.
    Created,
}

/// Sends `job` to the writer, started on first use; whether it went.
fn send(job: Job) -> bool {
    static WRITER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (sender, jobs) = channel::<Job>();
        let spawned = std::thread::Builder::new().name("larp-pipeline-cache".into()).spawn(move || {
            // Below the title's threads and ours that it waits for.
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            for job in jobs {
                match job {
                    Job::Cache => save_cache(),
                    Job::Created => {
                        save_created();
                        say("a save of the list");
                    }
                }
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(sender)),
            Err(e) => {
                tracing::warn!(error = %e, "pipeline cache: no thread to write it, pipelines are not kept");
                None
            }
        }
    });
    writer.as_ref().is_some_and(|sender| {
        sender
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(job)
            .is_ok()
    })
}

/// One save at a time: the writer's, or the end's.
static SAVING: Mutex<()> = Mutex::new(());

/// Writes the device's cache, then the names made into it.
fn save_cache() {
    let (Some(dir), Some(host)) = (DIR.get(), crate::host::host()) else {
        return;
    };
    let _one = SAVING.lock().unwrap_or_else(|e| e.into_inner());
    let _zone = larp_tracy::zone!("pipeline cache: save");
    let began = Instant::now();
    // The names made before the data is taken are in it.
    let names: Vec<String> = NEW_NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let saved = NAMES_SAVED.load(Relaxed) as usize;
    let data = match host.device.vk().pipeline_cache_data() {
        Ok(data) => data,
        Err(e) => {
            tracing::warn!(error = %e, "pipeline cache: the device gave none; it is not saved");
            return;
        }
    };
    let write = |file: &str, bytes: &[u8]| {
        let (path, tmp) = (dir.join(file), dir.join(format!("{file}.tmp")));
        std::fs::write(&tmp, bytes)
            .and_then(|()| std::fs::rename(&tmp, &path))
            .inspect_err(|_| {
                let _ = std::fs::remove_file(&tmp);
            })
    };
    // The saved names and the new ones; the new alone where the saved were another cache's.
    let old = SAVED
        .get()
        .filter(|_| STALE.load(Relaxed) == 0)
        .map(|(_, old)| old);
    let mut listed = String::new();
    for n in old.into_iter().flatten().chain(&names) {
        listed.push_str(n);
        listed.push('\n');
    }
    match write(CACHE_FILE, &data).and_then(|()| write(NAMES_FILE, listed.as_bytes())) {
        Ok(()) => {
            NAMES_SAVED.store(names.len() as u64, Relaxed);
            SAVED_BYTES.store(data.len() as u64, Relaxed);
            SAVES.add(began.elapsed());
            tracing::debug!(
                mb = format_args!("{:.1}", data.len() as f64 / 1e6),
                new = names.len() - saved,
                ms = began.elapsed().as_millis() as u64,
                "pipeline cache: saved"
            );
        }
        Err(e) => tracing::warn!(error = %e, dir = %dir.display(), "pipeline cache: not saved"),
    }
}

/// Called once a second by the host's sweep: at most every 20 s, when the title created
/// pipelines the list lacks, the writer appends to the list. When pipelines were compiled
/// since the last save, it saves the cache: at most every 30 s while the title is held at its
/// menu for them (a first start compiles thousands at some 2 s each; a run closed before the
/// end kept none of them), once when the hold ends, and at most every 2 minutes in play.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static LAST_CACHE: AtomicU64 = AtomicU64::new(0);
    static HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let now = crate::host::now_ms();
    let held = super::make::holding_input();
    let released = HELD.swap(held, Relaxed) && !held;
    if now < LAST.load(Relaxed) + 20_000 && !released {
        return;
    }
    LAST.store(now, Relaxed);
    if super::created::waiting() {
        send(Job::Created);
    }
    let new = NEW_NAMES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64;
    let every = if held { 30_000 } else { 120_000 };
    if new > NAMES_SAVED.load(Relaxed) && (released || now >= LAST_CACHE.load(Relaxed) + every) {
        LAST_CACHE.store(now, Relaxed);
        send(Job::Cache);
    }
}

/// With the frame line (every 5 s), while pipelines were made since the last: how many, how
/// many the saved cache held, and the compiles' mean and longest time.
pub(crate) fn rate() {
    static LAST: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
    let sum = |t: &[Timed; 3], i: usize| t.iter().map(|t| t.0[i].load(Relaxed)).sum::<u64>();
    let (hits, misses) = crate::shader_cache::counts();
    let [busy_ns, warmed] = super::make::worker_counts();
    let now = [
        MADE.load(Relaxed),
        LOADED.load(Relaxed),
        sum(&COMPILED, 0),
        sum(&COMPILED, 1),
        hits,
        misses,
        warmed,
        busy_ns / 1000,
        super::TRANSLATION_NS[0].load(Relaxed) / 1000,
        super::TRANSLATION_NS[1].load(Relaxed) / 1000,
        sum(&COMPILED, 1) + sum(&FROM_CACHE, 1),
    ];
    let [made, loaded, compiled, us, hits, misses, warmed, busy, translating, waiting, creating] =
        std::array::from_fn(|i| now[i] - LAST[i].swap(now[i], Relaxed));
    if made == 0 && warmed == 0 && hits + misses == 0 {
        return;
    }
    let s = |us: u64| format!("{:.1}", us as f64 / 1e6);
    tracing::info!(
        made,
        from_the_cache = loaded,
        compiled,
        compile_ms_mean = format_args!("{:.0}", us as f64 / 1e3 / compiled.max(1) as f64),
        longest_so_far_ms = format_args!("{:.0}", COMPILED.iter().map(|t| t.0[2].load(Relaxed)).max().unwrap_or(0) as f64 / 1e3),
        waiting = super::making(),
        binaries_kept = super::binaries::WRITTEN.load(Relaxed),
        binaries_kept_mb = format_args!("{:.0}", super::binaries::WRITTEN_BYTES.load(Relaxed) as f64 / 1e6),
        shaders_mb = format_args!("{:.0}", super::kept()[1] as f64 / 1e6),
        translations = super::kept()[2],
        translations_mb = format_args!("{:.0}", super::kept()[3] as f64 / 1e6),
        passed_over_warmed = warmed,
        shaders_from_disk = hits,
        shaders_translated = misses,
        workers_busy_s = %s(busy),
        translating_s = %s(translating),
        waiting_for_translations_s = %s(waiting),
        creating_s = %s(creating),
        "pipelines the last 5 s (binaries kept on disk this run; the title's shaders and their translations in memory; \
         the workers' seconds: busy, of it translating, waiting for another thread's translation, creating)"
    );
}

/// At the end (`end_title`): the cache saved with what this run compiled, then the counts.
pub(crate) fn end() {
    if NEW_NAMES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64 > NAMES_SAVED.load(Relaxed)
    {
        save_cache();
    }
    say("the end");
}

/// The counts' line, said `at` a save of the list, the end, or the diagnostics report.
fn say(at: &str) {
    let by_kind = |timed: &[Timed; 3]| {
        KINDS
            .iter()
            .zip(timed)
            .map(|(kind, t)| format!("{kind} {}", t.text()))
            .collect::<Vec<_>>()
            .join("; ")
    };
    tracing::debug!(
        at,
        made = MADE.load(Relaxed),
        held_by_the_saved_cache = LOADED.load(Relaxed),
        passed_over = PASSED_OVER.load(Relaxed),
        from_cache = %by_kind(&FROM_CACHE),
        compiled = %by_kind(&COMPILED),
        saves = %SAVES.text(),
        saved_mb = format_args!("{:.1}", SAVED_BYTES.load(Relaxed) as f64 / 1e6),
        binaries_read = super::binaries::READ.load(Relaxed),
        binaries_written = super::binaries::WRITTEN.load(Relaxed),
        binaries_written_mb = format_args!("{:.1}", super::binaries::WRITTEN_BYTES.load(Relaxed) as f64 / 1e6),
        "pipeline cache since the start: pipelines made, those the saved cache held, those not made at the warming \
         because it held them, creation times by kind, the cache's saves, and binaries read back and kept"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}
