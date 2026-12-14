//! bandaid: where in the title's frame the card works and stands, and
//! where the title's threads stand waiting for the card inside the layer
//! (`LARP_PAR_WAITS=1`, with `LARP_CARD_TIMES=1`; off by default: one load
//! at each place).
//!
//! The question it answers: the title begins recording some 7 ms after
//! its present and the card's first new batch comes 17-20 ms after it. Is
//! the card then standing empty, and is a thread of the title's held at a
//! wait of the layer's for the card's last work of the frame before?
//!
//! - Each wait for flights to land (`crate::host`'s `relay_wait`), by why,
//!   by whether the waiting thread records lists, with the millisecond
//!   after the present it began at and the host lists in the air then.
//! - The graphics queue by the millisecond after the present before: time
//!   a list ran, time with no submission sent, time a sent one had not
//!   begun (from the landed lists' timestamps, `crate::cardzones`, placed
//!   by the queue's clock read at each present).
//! - Which threads reset lists, execute and present.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[inline]
pub(crate) fn on() -> bool {
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("LARP_PAR_WAITS").is_ok_and(|v| v.trim() == "1");
            ON.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
    }
}

fn now() -> u64 {
    static FIRST: OnceLock<Instant> = OnceLock::new();
    FIRST.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// When the title's last present began ([`now`]).
static PRESENT_NS: AtomicU64 = AtomicU64::new(0);
/// 0 until the first list reset after a present.
static FIRST_RESET: AtomicU8 = AtomicU8::new(1);
/// Sum of nanoseconds from a present's beginning to the first list reset after it, and their count.
static TO_RESET: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frames since the last report, each from its present's beginning to the next one's, in
/// microseconds: written to the file `LARP_PAR_FRAMES` names, a line a report ("<seconds since
/// the start> <frame> <frame> ..."), for percentiles over minutes.
static FRAMES_US: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// What a frame's marks say ([`mark`]): microseconds of the pass over the heap's buffer views, pipelines made on
/// the host and their microseconds, views made in the host's heap at a draw (the slot's first use), notes
/// translated, lists closed, microseconds of the title inside its executes and of waits for flights.
pub(crate) const M_HEAP_US: usize = 0;
pub(crate) const M_PIPES: usize = 1;
pub(crate) const M_VIEWS: usize = 3;
pub(crate) const M_NOTES: usize = 4;
pub(crate) const M_LISTS: usize = 5;
pub(crate) const M_EXEC_US: usize = 6;
pub(crate) const M_WAIT_US: usize = 7;
/// `larp_tracy::vq` (`LARP_PAR_VQ=1`): the frame's VirtualQuery calls, their microseconds, the thread with the
/// most of that time (its id) and its microseconds, the place with the most (its number) and its microseconds.
const M_VQ: usize = 8;
/// Host objects made ([`Made`]).
const M_MADE: usize = 14;
/// Draws and dispatches run on the host (`crate::draw::drawn`), for moving runs: how alike two runs' scenes are.
const M_DRAWS: usize = 15;
/// What streaming did in the frame: storage requests finished and their destination KiB ([`storage`]), the
/// texture events' uploads, the mip handles' copies and the uploads into texture objects sent ahead of a submission.
const M_STORAGE: usize = 16;
pub(crate) const M_TEX_UPLOADS: usize = 18;
pub(crate) const M_MIP_COPIES: usize = 19;
pub(crate) const M_OBJECT_UPLOADS: usize = 20;
/// The input script's steps done in the frame, and 1000 more in the frame the script took for the world's first
/// ([`input`]): where a moving run's path begins, so two runs' frames can be laid side by side from there.
const M_INPUT: usize = 21;
const MARKS: usize = 22;
const MARK_NAMES: [&str; MARKS] = [
    "heap pass us",
    "pipelines made",
    "their us",
    "views made at a draw",
    "notes translated",
    "lists closed",
    "us inside the title's executes",
    "us waiting for flights",
    "VirtualQuery calls",
    "their us",
    "the thread with the most of it",
    "its us",
    "the place with the most of it",
    "its us",
    "host objects made",
    "draws and dispatches run",
    "storage requests finished",
    "their KiB",
    "texture events' uploads",
    "mip handles' copies",
    "uploads into texture objects",
    "input script steps (1000: the world reached)",
];

/// The input script did `n` steps (1000: it took the world for reached) in the frame under way.
pub(crate) fn input(n: u64) {
    mark(M_INPUT, n);
}

/// A storage request of `bytes` destination bytes finished (`larp-hle`'s dstorage worker).
pub(crate) fn storage(bytes: u64) {
    if on() {
        MARK[M_STORAGE].fetch_add(1, Relaxed);
        MARK[M_STORAGE + 1].fetch_add(bytes >> 10, Relaxed);
    }
}

/// The kinds of host objects whose making is counted ([`Made::par_made`]).
pub(crate) const MADE_KINDS: [&str; 10] = [
    "command lists",
    "command allocators",
    "committed resources",
    "placed resources",
    "reserved resources",
    "heaps",
    "descriptor heaps",
    "pipelines made or loaded",
    "fences",
    "signatures and query heaps",
];
static MADE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Counts the making of a host object where it is made: `device.par_made(kind).CreateX(..)`. Why: with deferral on the
/// driver's own background threads take 30 to 150 ms of processor a frame in bursts (census, runs O, P, Q), and the
/// runtime frees and compiles on those threads; what larp makes (and so frees) per frame, by kind, off against on,
/// is the first thing to know. Every object counted here is released once, so the counts are the releases' too
/// wherever nothing is kept.
pub(crate) trait Made {
    #[inline]
    fn par_made(&self, kind: usize) -> &Self {
        if on() {
            MADE[kind].fetch_add(1, Relaxed);
            MARK[M_MADE].fetch_add(1, Relaxed);
        }
        self
    }
}

impl<T: ?Sized> Made for T {}
/// The frame under way: what larp did in it.
static MARK: [AtomicU64; MARKS] = [const { AtomicU64::new(0) }; MARKS];
/// Per frame of [`FRAMES_US`]: its microseconds and its marks.
static MARKED: Mutex<Vec<[u32; MARKS + 1]>> = Mutex::new(Vec::new());

/// In the frame under way larp did `n` of `what` (`M_`).
#[inline]
pub(crate) fn mark(what: usize, n: u64) {
    if on() {
        MARK[what].fetch_add(n, Relaxed);
    }
}

/// Counts one of `what` and, when dropped, its microseconds in the mark after it.
pub(crate) struct Marked(Option<(Instant, usize)>);

pub(crate) fn marked(what: usize) -> Marked {
    Marked(on().then(|| (Instant::now(), what)))
}

impl Drop for Marked {
    fn drop(&mut self) {
        if let Some((since, what)) = self.0 {
            MARK[what].fetch_add(1, Relaxed);
            MARK[what + 1].fetch_add(since.elapsed().as_micros() as u64, Relaxed);
        }
    }
}

/// A frame of `us` microseconds ended: it goes to the frame file's list with its marks.
fn frame(us: u64) {
    let us = us.min(u64::from(u32::MAX)) as u32;
    FRAMES_ENDED.fetch_add(1, Relaxed);
    FRAMES_US.lock().unwrap_or_else(|e| e.into_inner()).push(us);
    if larp_tracy::vq::on() {
        let q = larp_tracy::vq::frame();
        for (k, n) in [q.calls, q.us, u64::from(q.thread), q.thread_us, q.site as u64, q.site_us].into_iter().enumerate() {
            MARK[M_VQ + k].store(n, Relaxed);
        }
    }
    {
        static DRAWN: AtomicU64 = AtomicU64::new(0);
        let drawn = crate::draw::drawn();
        MARK[M_DRAWS].store(drawn.saturating_sub(DRAWN.swap(drawn, Relaxed)), Relaxed);
    }
    let mut row = [us; MARKS + 1];
    for (to, from) in row[1..].iter_mut().zip(&MARK) {
        *to = from.swap(0, Relaxed).min(u64::from(u32::MAX)) as u32;
    }
    MARKED.lock().unwrap_or_else(|e| e.into_inner()).push(row);
}

/// The graphics queue's clock at the last presents' beginnings, and its ticks a second.
static PRESENTS: Mutex<(VecDeque<u64>, u64)> = Mutex::new((VecDeque::new(), 0));

thread_local! {
    /// This thread has reset a list.
    static RECORDS: Cell<bool> = const { Cell::new(false) };
    static ME: Cell<u32> = const { Cell::new(0) };
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn OpenThread(access: u32, inherit: i32, id: u32) -> isize;
    fn GetThreadTimes(thread: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
    fn GetCurrentProcess() -> isize;
    fn GetProcessTimes(process: isize, created: *mut u64, exited: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
}

/// Processor time by thread, for the "bandaid processor" line: per thread id its handle (0: could not be
/// opened) and the 100 ns of kernel plus user time it had at the last report. Under the lock: the report only.
static CPU: Mutex<Option<HashMap<u32, (isize, u64)>>> = Mutex::new(None);
/// The translating threads of `crate::defer` (their ids), which name themselves once.
static WORKERS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
/// The process's 100 ns of processor time at the last report.
static PROCESS_100NS: AtomicU64 = AtomicU64::new(0);

/// Frames ended since the start ([`frame`]), for the census.
static FRAMES_ENDED: AtomicU64 = AtomicU64::new(0);
/// Threads that have reset a list (1) or executed or presented (2), by id, for the census.
static ROLES: Mutex<Vec<(u32, u8)>> = Mutex::new(Vec::new());

#[repr(C)]
struct ThreadEntry {
    size: u32,
    usage: u32,
    thread: u32,
    process: u32,
    base_priority: i32,
    delta_priority: i32,
    flags: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateToolhelp32Snapshot(flags: u32, process: u32) -> isize;
    fn Thread32First(snapshot: isize, entry: *mut ThreadEntry) -> i32;
    fn Thread32Next(snapshot: isize, entry: *mut ThreadEntry) -> i32;
    fn CloseHandle(handle: isize) -> i32;
    fn GetCurrentProcessId() -> u32;
    fn GetThreadDescription(thread: isize, text: *mut *mut u16) -> i32;
    fn LocalFree(memory: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
}

/// The census (a thread of its own, so that no frame pays for the system's list of threads): every five
/// seconds, the processor time of every thread of the process since the last, as ms a frame, by the threads'
/// names (a number at a name's end left out, so that the threads of one kind are one entry), the unnamed ones
/// (the title's) by what they did here (reset lists, executed or presented) and the most on single ones.
fn census() {
    // Per thread id: its handle (0: not opened), its 100 ns at the last look, its name.
    let mut known: HashMap<u32, (isize, u64, String)> = HashMap::new();
    let mut frames_before = FRAMES_ENDED.load(Relaxed);
    // SAFETY: no arguments.
    let process = unsafe { GetCurrentProcessId() };
    loop {
        std::thread::sleep(std::time::Duration::from_secs(5));
        let frames_now = FRAMES_ENDED.load(Relaxed);
        let frames = (frames_now - frames_before) as f64;
        frames_before = frames_now;
        // TH32CS_SNAPTHREAD. SAFETY: plain calls on a snapshot handle closed below, the entry sized as told.
        let snapshot = unsafe { CreateToolhelp32Snapshot(4, 0) };
        if snapshot == -1 || snapshot == 0 {
            continue;
        }
        let mut entry = ThreadEntry { size: 28, usage: 0, thread: 0, process: 0, base_priority: 0, delta_priority: 0, flags: 0 };
        let mut ids = Vec::new();
        // SAFETY: as above.
        let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
        while more {
            if entry.process == process {
                ids.push(entry.thread);
            }
            // SAFETY: as above.
            more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
        }
        // SAFETY: the handle opened above.
        unsafe { CloseHandle(snapshot) };
        let roles: Vec<(u32, u8)> = ROLES.lock().unwrap_or_else(|e| e.into_inner()).clone();
        // By kind: threads, 100 ns summed, the most on one.
        let mut kinds: HashMap<String, (u32, u64, u64)> = HashMap::new();
        let mut single: Vec<(u64, u32, String)> = Vec::new();
        for id in &ids {
            let k = known.entry(*id).or_insert_with(|| {
                // THREAD_QUERY_LIMITED_INFORMATION. SAFETY: plain calls; the description is the system's string,
                // freed with LocalFree.
                let handle = unsafe { OpenThread(0x0800, 0, *id) };
                let mut name = String::new();
                if handle != 0 {
                    let mut text: *mut u16 = std::ptr::null_mut();
                    // SAFETY: a handle we opened and a valid out pointer.
                    if unsafe { GetThreadDescription(handle, &mut text) } >= 0 && !text.is_null() {
                        let mut n = 0;
                        // SAFETY: the system's string ends in a zero.
                        while unsafe { *text.add(n) } != 0 && n < 128 {
                            n += 1;
                        }
                        // SAFETY: `n` units read above; freed as documented.
                        name = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, n) });
                        unsafe { LocalFree(text.cast()) };
                    }
                }
                (handle, u64::MAX, name)
            });
            if k.0 == 0 {
                continue;
            }
            let (mut c, mut e, mut kernel, mut user) = (0u64, 0u64, 0u64, 0u64);
            // SAFETY: a handle we opened and four valid out pointers.
            if unsafe { GetThreadTimes(k.0, &mut c, &mut e, &mut kernel, &mut user) } == 0 {
                continue;
            }
            let all = kernel + user;
            let before = std::mem::replace(&mut k.1, all);
            let took = if before == u64::MAX { 0 } else { all.saturating_sub(before) };
            let role = roles.iter().filter(|r| r.0 == *id).map(|r| r.1).max().unwrap_or(0);
            let kind = if k.2.is_empty() {
                match role {
                    2 => "unnamed, executes or presents".to_owned(),
                    1 => "unnamed, resets lists".to_owned(),
                    _ => "unnamed, other".to_owned(),
                }
            } else {
                k.2.trim_end_matches(|ch: char| ch.is_ascii_digit() || ch == '-' || ch == ' ' || ch == '#').to_owned()
            };
            let kind_entry = kinds.entry(kind.clone()).or_default();
            *kind_entry = (kind_entry.0 + 1, kind_entry.1 + took, kind_entry.2.max(took));
            single.push((took, *id, if k.2.is_empty() { kind } else { k.2.clone() }));
        }
        // Threads that are gone: their handles closed.
        known.retain(|id, k| {
            let there = ids.contains(id);
            if !there && k.0 != 0 {
                // SAFETY: a handle we opened.
                unsafe { CloseHandle(k.0) };
            }
            there
        });
        if frames < 1.0 {
            continue;
        }
        let ms = |n: u64| n as f64 / 1e4 / frames;
        let mut kinds: Vec<(String, (u32, u64, u64))> = kinds.into_iter().collect();
        kinds.sort_by_key(|k| std::cmp::Reverse(k.1.1));
        let all: u64 = kinds.iter().map(|k| k.1.1).sum();
        let by_kind: Vec<String> = kinds
            .iter()
            .filter(|k| ms(k.1.1) >= 0.05)
            .take(28)
            .map(|(name, (n, sum, most))| format!("{name} x{n} {:.1} (most {:.1})", ms(*sum), ms(*most)))
            .collect();
        single.sort_by_key(|s| std::cmp::Reverse(s.0));
        let by_thread: Vec<String> = single.iter().take(24).map(|(took, id, name)| format!("{id} {name} {:.1}", ms(*took))).collect();
        tracing::info!(
            "bandaid census (LARP_PAR_WAITS), ms of processor time a frame over {frames:.0} frames, {} threads, {:.1} in all; by \
             kind: {}; the most on single threads: {}",
            ids.len(),
            ms(all),
            by_kind.join("; "),
            by_thread.join("; "),
        );
    }
}

thread_local! {
    /// This thread's roles so far (bits: 1 reset a list, 2 executed or presented).
    static SAID: Cell<u8> = const { Cell::new(0) };
}

/// bandaid (`LARP_PAR_WAITS`): title threads' waits by the waiting thread: kind 0 the title's waits at a
/// storage status entry (`larp-hle` dstorage), 1 the title's executes standing for translations (`crate::defer`). Per
/// (kind, thread id): count and ns. Reported with the frame line, by the thread's roles (records lists / executes or
/// presents / neither: job pools, main and others) and the heaviest threads.
pub const WAIT_STORAGE: usize = 0;
pub const WAIT_EXEC_XLATE: usize = 1;
static WAITS_BY_THREAD: Mutex<Option<HashMap<(usize, u32), (u64, u64, u8)>>> = Mutex::new(None);

/// bandaid: the extra counters (waits by thread, the executes stood, the translators'
/// line by the millisecond) run only with `LARP_PAR_EXTRA=1` beside `LARP_PAR_WAITS=1`; `LARP_PAR_WAITS`
/// alone keeps to the basic counters.
#[inline]
pub fn extra() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var("LARP_PAR_EXTRA").is_ok_and(|v| v.trim() == "1"))
}

/// A title thread's wait of kind `kind` (see [`WAIT_STORAGE`]) ended after `ns`.
pub fn wait_by_thread(kind: usize, ns: u64) {
    if !extra() {
        return;
    }
    let (tid, role) = (me(), SAID.get());
    let mut m = WAITS_BY_THREAD.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.get_or_insert_with(HashMap::new).entry((kind, tid)).or_insert((0, 0, 0));
    e.0 += 1;
    e.1 += ns;
    e.2 |= role;
}

fn waits_by_thread_report(frames: f64) {
    let taken = std::mem::take(&mut *WAITS_BY_THREAD.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(m) = taken else { return };
    for (kind, name) in [(WAIT_STORAGE, "title waits at storage status entries"), (WAIT_EXEC_XLATE, "title executes stood for translations")] {
        let mut by_role = [(0u64, 0u64); 4];
        let mut threads: Vec<(u64, u64, u32, u8)> = Vec::new();
        for (&(k, tid), &(n, ns, role)) in &m {
            if k != kind {
                continue;
            }
            let r = usize::from(role & 3);
            by_role[r].0 += n;
            by_role[r].1 += ns;
            threads.push((ns, n, tid, role));
        }
        threads.sort_unstable_by(|a, b| b.cmp(a));
        let role_name = |r: u8| match r & 3 {
            0 => "neither (job pools, main, others)",
            1 => "records lists",
            2 => "executes or presents",
            _ => "records and executes",
        };
        let roles: Vec<String> = (0..4u8)
            .filter(|&r| by_role[usize::from(r)].0 > 0)
            .map(|r| format!("{} {:.2} waits {:.2} ms", role_name(r), by_role[usize::from(r)].0 as f64 / frames, by_role[usize::from(r)].1 as f64 / 1e6 / frames))
            .collect();
        let top: Vec<String> = threads
            .iter()
            .take(5)
            .map(|&(ns, n, tid, role)| format!("thread {tid} ({}) {:.2} waits {:.2} ms", role_name(role), n as f64 / frames, ns as f64 / 1e6 / frames))
            .collect();
        tracing::info!(
            "bandaid waits by thread (LARP_PAR_WAITS), {name}, a frame: by the thread's roles: {}; the heaviest threads: {}",
            if roles.is_empty() { "none".to_string() } else { roles.join("; ") },
            if top.is_empty() { "none".to_string() } else { top.join("; ") },
        );
    }
}

/// bandaid (the title's synchronisation counts, `larp-hle` chainwaits): this thread's roles so far (bits: 1 reset
/// a list, 2 executed or presented; 0 neither).
#[inline]
pub fn thread_role() -> u8 {
    SAID.get()
}

/// This thread reset a list (1) or executed or presented (2): for the census, once per thread and role.
fn role(what: u8) {
    if SAID.get() & what == 0 {
        SAID.set(SAID.get() | what);
        ROLES.lock().unwrap_or_else(|e| e.into_inner()).push((me(), what));
        static CENSUS: std::sync::Once = std::sync::Once::new();
        CENSUS.call_once(|| {
            let _ = std::thread::Builder::new().name("larp-census".into()).spawn(census);
            if std::env::var("LARP_PAR_SPAN").is_ok_and(|v| v.trim() == "1") {
                let _ = std::thread::Builder::new().name("larp-span".into()).spawn(span);
            }
        });
    }
}

/// A translating thread of `crate::defer` begins.
pub(crate) fn worker() {
    larp_tracy::locks::group(larp_tracy::locks::TRANSLATING);
    if on() {
        WORKERS.lock().unwrap_or_else(|e| e.into_inner()).push(me());
    }
}

/// The 100 ns of processor time thread `id` took since this was last asked about it (0 the first time).
fn took(cpu: &mut HashMap<u32, (isize, u64)>, id: u32) -> u64 {
    let entry = cpu.entry(id).or_insert_with(|| {
        // THREAD_QUERY_LIMITED_INFORMATION. SAFETY: plain call; a thread that is gone gives 0.
        (unsafe { OpenThread(0x0800, 0, id) }, u64::MAX)
    });
    if entry.0 == 0 {
        return 0;
    }
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: a handle we opened and four valid out pointers (FILETIME is 8 bytes, read as one u64).
    if unsafe { GetThreadTimes(entry.0, &mut c, &mut e, &mut k, &mut u) } == 0 {
        return 0;
    }
    let all = k + u;
    let before = std::mem::replace(&mut entry.1, all);
    if before == u64::MAX { 0 } else { all.saturating_sub(before) }
}

fn me() -> u32 {
    let id = ME.get();
    if id != 0 {
        return id;
    }
    // SAFETY: no arguments.
    let id = unsafe { GetCurrentThreadId() };
    ME.set(id);
    id
}

/// Per thread since the last report: list resets, executes, presents, waits for flights.
static THREADS: Mutex<Option<HashMap<u32, [u64; 4]>>> = Mutex::new(None);

fn thread(what: usize) {
    let mut threads = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    threads.get_or_insert_with(Default::default).entry(me()).or_default()[what] += 1;
}

/// The milliseconds after the present counted each on its own in the lists' line; later ones in the last.
const LIST_MS: usize = 48;
/// List resets and closes by the millisecond after the present they came at.
static RESETS_MS: [AtomicU64; LIST_MS] = [const { AtomicU64::new(0) }; LIST_MS];
static CLOSES_MS: [AtomicU64; LIST_MS] = [const { AtomicU64::new(0) }; LIST_MS];
/// Sum of nanoseconds from a list's reset to its close on the same thread, and their count.
static LIST_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

thread_local! {
    /// When this thread last reset a list ([`now`]; 0: none open).
    static OPEN_NS: Cell<u64> = const { Cell::new(0) };
    /// The stage of a submission this thread is in inside an execute of the title's, and since when.
    static STAGE: Cell<(usize, u64)> = const { Cell::new((usize::MAX, 0)) };
    /// This thread is inside an execute of the title's.
    static IN_EXECUTE: Cell<bool> = const { Cell::new(false) };
    /// Which execute of the frame this thread is in or was last in, as a group ([`GROUP_NAMES`]).
    static EXECUTE_GROUP: Cell<usize> = const { Cell::new(2) };
}

/// The executes of a frame in groups, for the stages and the sends' parts: the frame's first execute, its second,
/// those after; and (the parts only) work outside the title's executes (the line's thread, any other).
const GROUPS: usize = 4;
const GROUP_NAMES: [&str; GROUPS] = ["execute 1", "execute 2", "later executes", "outside the title's executes"];
/// [`STAGE_NS`] by group.
static STAGE_BY: [[AtomicU64; STAGES]; GROUPS] = [const { [const { AtomicU64::new(0) }; STAGES] }; GROUPS];

/// The stages of `crate::submitzones` (`Place`, in its order).
const STAGES: usize = 26;
const STAGE_NAMES: [&str; STAGES] = [
    "the submission lock",
    "plan_card_order",
    "late_blocked",
    "sweep",
    "make_waiting",
    "the write-watch asking",
    "steps (copies, refreshes, fills)",
    "preludes",
    "flushes",
    "snapshots",
    "pieces_send",
    "texture_send",
    "small_send",
    "card_before",
    "execute and signal",
    "after the send",
    "waited-for submission",
    "queue",
    "join the line",
    "the wait under the most lists",
    "land",
    "release_held",
    "present",
    "signal",
    "wait",
    "frame event wait",
];
/// Nanoseconds the title's executing thread spent in each stage of its submissions.
static STAGE_NS: [AtomicU64; STAGES] = [const { AtomicU64::new(0) }; STAGES];

/// A submission on this thread goes to stage `next` (`None`: it ends). Counted inside the title's executes only.
#[inline]
pub(crate) fn stage(next: Option<usize>) {
    if !on() || !IN_EXECUTE.get() {
        return;
    }
    let t = now();
    let (was, since) = STAGE.replace((next.unwrap_or(usize::MAX), t));
    if was < STAGES {
        STAGE_BY[EXECUTE_GROUP.get().min(GROUPS - 1)][was].fetch_add(t.saturating_sub(since), Relaxed);
        STAGE_NS[was].fetch_add(t.saturating_sub(since), Relaxed);
    }
}

/// The parts of the sends ahead of a submission (`Host::small_send`, `crate::heapfeed::send`, `Host::copy_send`,
/// `Host::texture_send`), on whatever thread submits: the stage "small_send" of the submit line holds the first
/// three, and the line says neither how many things they handle nor which part takes the time.
pub(crate) const P_SMALL_TAKE: usize = 0;
pub(crate) const P_SMALL_RETIRE: usize = 1;
pub(crate) const P_SMALL_READBACK: usize = 2;
pub(crate) const P_FEED_TAKE: usize = 3;
pub(crate) const P_FEED_LIE: usize = 4;
pub(crate) const P_FEED_RETIRE: usize = 5;
pub(crate) const P_COPY_RUNS: usize = 6;
pub(crate) const P_COPY_OPEN: usize = 7;
pub(crate) const P_COPY_RECORD: usize = 8;
pub(crate) const P_COPY_EXEC: usize = 9;
pub(crate) const P_TEX_MIPS: usize = 10;
pub(crate) const P_TEX_DRAIN: usize = 11;
pub(crate) const P_TEX_DUE: usize = 12;
pub(crate) const P_TEX_LINGER: usize = 13;
pub(crate) const P_FEED_DRAIN: usize = 14;
const PARTS: usize = 15;
const PART_NAMES: [&str; PARTS] = [
    "small_send: the waiting uploads taken (their lock)",
    "small_send: uploads and copies retired",
    "small_send: readback objects' list",
    "the fed heap's send: its lock and the queued copies taken",
    "the fed heap's send: the copies' layout line (LARP_CARD_TIMES only)",
    "the fed heap's send: upload buffers retired",
    "copy_send (all callers): the runs worked out, copies in",
    "copy_send: lists opened",
    "copy_send: copies recorded",
    "copy_send: lists closed and executed",
    "texture_send: the mip handles' copies (calls)",
    "texture_send: the events' drain, uploads",
    "texture_send: slots due made again",
    "texture_send: lingering slots made null",
    "the fed heap's send: stood for the drain's lock (LARP_FEED_SEND=ahead; takes)",
];
/// Per group of executes and part: nanoseconds, the things handled, and their bytes where the part says them.
static PART: [[[AtomicU64; 3]; PARTS]; GROUPS] = [const { [const { [const { AtomicU64::new(0) }; 3] }; PARTS] }; GROUPS];

/// The group this thread's sends count under now.
#[inline]
fn group() -> usize {
    if IN_EXECUTE.get() { EXECUTE_GROUP.get().min(2) } else { GROUPS - 1 }
}

/// The time now for [`part`] (`None`: not counted).
#[inline]
pub(crate) fn part_begin() -> Option<Instant> {
    on().then(Instant::now)
}

/// Part `which` of a send, begun at `since` ([`part_begin`]), handled `n` things.
#[inline]
pub(crate) fn part(which: usize, since: Option<Instant>, n: u64) {
    if let Some(since) = since {
        let part = &PART[group()][which];
        part[0].fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
        part[1].fetch_add(n, Relaxed);
    }
}

/// Part `which` handled `bytes` bytes (said beside [`part`], where a part knows them).
#[inline]
pub(crate) fn part_bytes(which: usize, bytes: u64) {
    if on() {
        PART[group()][which][2].fetch_add(bytes, Relaxed);
    }
}

/// The once-a-frame pass over the heap's buffer views (`crate::draw`'s `heap_buffers`): how many, the sums of
/// the microseconds after the present at which it began and of the microseconds it took, the slots it looked at
/// and the spans of memory it had refreshed.
static HEAP_PASS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Of the passes' microseconds, those of the looks at the slots (the rest: the asks for the spans' memory).
static HEAP_LOOKS_US: AtomicU64 = AtomicU64::new(0);
/// Records of view slots written, by the millisecond after the present.
static SLOTS_MS: [AtomicU64; LIST_MS] = [const { AtomicU64::new(0) }; LIST_MS];

/// H0, the heap pass's looks at the slots (`crate::draw` `heap_pass`), what one pass found: `why`, the looks by
/// what named the slot (written, a release, host copies changed, a pass over all, the sweep); `same`, looks that
/// found the kept pick as it was; `kinds`, the looks by what the slot holds ([`LOOK_KINDS`]); `ns`, the
/// nanoseconds of the look's parts ([`LOOK_PARTS`]).
#[derive(Default)]
pub(crate) struct HeapLooks {
    pub(crate) why: [u64; 5],
    pub(crate) same: u64,
    pub(crate) kinds: [u64; 8],
    pub(crate) ns: [u64; 4],
    /// Looks whose making found the slot made from its record already and whose pick all the same differs from
    /// the kept one: the looks an echo of the pass's own making would be needed for.
    pub(crate) made_changed: u64,
}
const LOOK_WHY: [&str; 5] = ["written", "a release ended its view", "host copies of its memory changed", "a pass over all", "the sweep"];
const LOOK_KINDS: [&str; 8] = [
    "no view",
    "a view with nothing to watch",
    "a view whose memory has no copy",
    "of the fed heap",
    "of a buffer object",
    "of a readback object",
    "of memory not write-watched",
    "of another copy",
];
const LOOK_PARTS: [&str; 4] = ["the kept pick taken", "the slot made (mirror)", "its copy looked up", "the pick put"];
/// The sums of [`HeapLooks`] since the last report, in its order (5, 1, 8, 4), then: slots the pass's own making
/// put back among the written (`HostHeap::note_buffer`), and looks whose making found the slot made from this
/// record already.
static LOOKS: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];
/// After the looks: nanoseconds gathering the copies' spans, and asking the copies to refresh over them.
const LOOKS_SPANS: usize = 21;

/// The heap pass after its looks: the spans gathered in `gathered`, the copies asked in `asked`.
pub(crate) fn heap_spans(gathered: std::time::Duration, asked: std::time::Duration) {
    if on() {
        LOOKS[LOOKS_SPANS].fetch_add(gathered.as_nanos() as u64, Relaxed);
        LOOKS[LOOKS_SPANS + 1].fetch_add(asked.as_nanos() as u64, Relaxed);
    }
}
const LOOKS_ECHO: usize = 18;
const LOOKS_MADE: usize = 19;
const LOOKS_MADE_CHANGED: usize = 20;

thread_local! {
    /// This thread is inside the heap pass's looks, counted.
    static IN_LOOKS: Cell<bool> = const { Cell::new(false) };
    /// The look this thread is in found its slot made from its record already ([`heap_made_already`]).
    static LOOK_MADE: Cell<bool> = const { Cell::new(false) };
}

/// Whether the look just made on this thread found its slot made already (asked once a look; cleared).
#[inline]
pub(crate) fn heap_look_made() -> bool {
    LOOK_MADE.replace(false)
}

/// The heap pass's looks begin (`true`) or end on this thread.
pub(crate) fn heap_looking(inside: bool) {
    if on() {
        IN_LOOKS.set(inside);
    }
}

/// `HostHeap::note_buffer` put a slot among the written: counted if the heap pass's own making did it (the next
/// pass then looks at the slot again).
#[inline]
pub(crate) fn heap_echo() {
    if IN_LOOKS.get() {
        LOOKS[LOOKS_ECHO].fetch_add(1, Relaxed);
    }
}

/// A making found its slot made from this record already: counted for the heap pass's looks.
#[inline]
pub(crate) fn heap_made_already() {
    if IN_LOOKS.get() {
        LOOKS[LOOKS_MADE].fetch_add(1, Relaxed);
        LOOK_MADE.set(true);
    }
}

/// One pass's looks ([`HeapLooks`]).
pub(crate) fn heap_looks(l: &HeapLooks) {
    if !on() {
        return;
    }
    let all = l.why.iter().chain([&l.same]).chain(&l.kinds).chain(&l.ns);
    for (sum, &n) in LOOKS.iter().zip(all) {
        sum.fetch_add(n, Relaxed);
    }
    LOOKS[LOOKS_MADE_CHANGED].fetch_add(l.made_changed, Relaxed);
}

/// The pass over the heap's buffer views ended on this thread; it took `took`.
pub(crate) fn heap_pass(took: std::time::Duration, looked: std::time::Duration, slots: usize, spans: usize) {
    if !on() {
        return;
    }
    HEAP_LOOKS_US.fetch_add(looked.as_micros() as u64, Relaxed);
    let took = took.as_micros() as u64;
    MARK[M_HEAP_US].fetch_add(took, Relaxed);
    let began = (now().saturating_sub(PRESENT_NS.load(Relaxed)) / 1000).saturating_sub(took);
    for (sum, n) in HEAP_PASS.iter().zip([1, began, took, slots as u64, spans as u64]) {
        sum.fetch_add(n, Relaxed);
    }
}

/// A view slot's record is written (`crate::descriptor`).
#[inline]
pub(crate) fn slot_written() {
    if !on() {
        return;
    }
    let ms = (now().saturating_sub(PRESENT_NS.load(Relaxed)) / 1_000_000) as usize;
    SLOTS_MS[ms.min(LIST_MS - 1)].fetch_add(1, Relaxed);
}

/// bandaid: the translators' line by the millisecond after the present, sampled at each list put in
/// the line and each job taken off it: the lists waiting, the translating threads idle (waiting for a job), samples.
static LINE_MS: [[AtomicU64; LIST_MS]; 3] = [const { [const { AtomicU64::new(0) }; LIST_MS] }; 3];

/// A sample of the translators' line ([`LINE_MS`]): `waiting` lists in it, `idle` translating threads waiting.
#[inline]
pub(crate) fn line_sample(waiting: usize, idle: usize) {
    if !extra() {
        return;
    }
    let ms = ((now().saturating_sub(PRESENT_NS.load(Relaxed)) / 1_000_000) as usize).min(LIST_MS - 1);
    LINE_MS[0][ms].fetch_add(waiting as u64, Relaxed);
    LINE_MS[1][ms].fetch_add(idle as u64, Relaxed);
    LINE_MS[2][ms].fetch_add(1, Relaxed);
}

fn line_ms_report() {
    let take = |a: &[AtomicU64; LIST_MS]| -> Vec<u64> { a.iter().map(|x| x.swap(0, Relaxed)).collect() };
    let (w, i, n) = (take(&LINE_MS[0]), take(&LINE_MS[1]), take(&LINE_MS[2]));
    let mean = |v: &[u64]| -> String {
        v.iter().zip(&n).map(|(&a, &c)| if c == 0 { "-".to_string() } else { format!("{:.1}", a as f64 / c as f64) }).collect::<Vec<_>>().join(" ")
    };
    tracing::info!(
        "bandaid translators' line (LARP_PAR_WAITS), by the millisecond after the present (the 48th has all later), the \
         mean at a list put in or a job taken: lists waiting: {}; translating threads idle: {}",
        mean(&w),
        mean(&i)
    );
}

/// The title closes a list on this thread.
pub(crate) fn closed() {
    if !on() {
        return;
    }
    let t = now();
    let since = OPEN_NS.replace(0);
    if since != 0 {
        LIST_NS[0].fetch_add(t.saturating_sub(since), Relaxed);
        LIST_NS[1].fetch_add(1, Relaxed);
    }
    let ms = (t.saturating_sub(PRESENT_NS.load(Relaxed)) / 1_000_000) as usize;
    CLOSES_MS[ms.min(LIST_MS - 1)].fetch_add(1, Relaxed);
    MARK[M_LISTS].fetch_add(1, Relaxed);
}

/// The title resets a list on this thread.
pub(crate) fn reset() {
    if !on() {
        return;
    }
    {
        let t = now();
        OPEN_NS.set(t);
        let ms = (t.saturating_sub(PRESENT_NS.load(Relaxed)) / 1_000_000) as usize;
        RESETS_MS[ms.min(LIST_MS - 1)].fetch_add(1, Relaxed);
    }
    RECORDS.set(true);
    larp_tracy::locks::group(larp_tracy::locks::RECORDING);
    role(1);
    thread(0);
    if FIRST_RESET.swap(1, Relaxed) == 0 {
        TO_RESET[0].fetch_add(now().saturating_sub(PRESENT_NS.load(Relaxed)), Relaxed);
        TO_RESET[1].fetch_add(1, Relaxed);
    }
}

/// The most executes of a frame counted each on its own; later ones in the last.
const EXECUTES: usize = 16;
/// The executes since the last present.
static EXECUTE_NUMBER: AtomicU64 = AtomicU64::new(0);
/// Per execute of the frame, by its number in the frame: how many, their lists, the sums of the microseconds
/// after the present at which the title called, at which its lists were translated, and at which the call
/// returned (its submission prepared and sent, or given to a queue that waits).
static EXECUTE: [[AtomicU64; 5]; EXECUTES] = [const { [const { AtomicU64::new(0) }; 5] }; EXECUTES];

/// An execute of the title's under way ([`executing`]).
pub(crate) struct Executing(Option<(usize, u64)>);

/// The title's ExecuteCommandLists begins on this thread, with `lists` lists.
pub(crate) fn executing(lists: usize) -> Executing {
    if !on() {
        return Executing(None);
    }
    thread(1);
    role(2);
    let k = (EXECUTE_NUMBER.fetch_add(1, Relaxed) as usize).min(EXECUTES - 1);
    EXECUTE[k][0].fetch_add(1, Relaxed);
    EXECUTE[k][1].fetch_add(lists as u64, Relaxed);
    EXECUTE[k][2].fetch_add(now().saturating_sub(PRESENT_NS.load(Relaxed)) / 1000, Relaxed);
    IN_EXECUTE.set(true);
    EXECUTE_GROUP.set(k.min(2));
    Executing(Some((k, now())))
}

impl Executing {
    /// The execute's lists are translated (`crate::defer`; at once without it).
    pub(crate) fn translated(&self) {
        if let Some((k, _)) = self.0 {
            EXECUTE[k][3].fetch_add(now().saturating_sub(PRESENT_NS.load(Relaxed)) / 1000, Relaxed);
        }
    }
}

impl Drop for Executing {
    fn drop(&mut self) {
        if let Some((k, since)) = self.0 {
            stage(None);
            IN_EXECUTE.set(false);
            MARK[M_EXEC_US].fetch_add(now().saturating_sub(since) / 1000, Relaxed);
            EXECUTE[k][4].fetch_add(now().saturating_sub(PRESENT_NS.load(Relaxed)) / 1000, Relaxed);
        }
    }
}

/// The line's thread (`crate::behind`) begins or ends a submission of the title's: its stages count as those
/// inside the title's executes do.
pub(crate) fn line(inside: bool) {
    if on() {
        if !inside {
            stage(None);
        }
        IN_EXECUTE.set(inside);
    }
}

/// When the line's thread last showed a present ([`now`]).
static SHOWN_NS: AtomicU64 = AtomicU64::new(0);

/// The line's thread (`crate::behind`) has shown a present: the frame file's and the frames line's times.
pub(crate) fn shown() {
    if !on() {
        return;
    }
    let at = now();
    let before = SHOWN_NS.swap(at, Relaxed);
    if before != 0 {
        frame((at - before) / 1000);
    }
}

/// The title's present begins on this thread.
pub(crate) fn present() {
    if !on() {
        return;
    }
    thread(2);
    let at = now();
    let before = PRESENT_NS.swap(at, Relaxed);
    // (With `crate::behind` the frame file has the frames as they are shown, [`shown`].)
    if before != 0 && !crate::behind::on() {
        frame((at - before) / 1000);
    }
    FIRST_RESET.store(0, Relaxed);
    EXECUTE_NUMBER.store(0, Relaxed);
    if let Some((clock, hz)) = crate::host::host().and_then(|h| h.gpu_clock()) {
        let mut p = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        p.0.push_back(clock);
        if p.0.len() > 512 {
            p.0.pop_front();
        }
        p.1 = hz;
    }
}

/// Reasons of a wait for flights (`crate::host`'s `WHY_` places).
const WHYS: usize = 20;
/// Per reason, per role (0: a thread that records lists, 1: another): waits, their nanoseconds, the sum of
/// the milliseconds after the present they began at, the sum of host lists in the air when they began, and
/// of those begun in the first [`EARLY_MS`] after the present: waits, nanoseconds.
static WAITS: [[[AtomicU64; 6]; 2]; WHYS] = [const { [const { [const { AtomicU64::new(0) }; 6] }; 2] }; WHYS];
const EARLY_MS: u64 = 12;
/// Nanoseconds waited for flights by the millisecond after the present the wait began at.
static WAIT_AT: [AtomicU64; SLICES] = [const { AtomicU64::new(0) }; SLICES];

/// A wait for flights begun ([`waiting`]).
pub(crate) struct Waiting(Option<(usize, u64, u64)>);

/// This thread begins to wait for flights to land, for reason `why`, with `lists` host lists in the air.
pub(crate) fn waiting(why: usize, lists: usize) -> Waiting {
    if !on() {
        return Waiting(None);
    }
    let at = now();
    let ms = at.saturating_sub(PRESENT_NS.load(Relaxed)) / 1_000_000;
    let w = &WAITS[why.min(WHYS - 1)][usize::from(!RECORDS.get())];
    w[0].fetch_add(1, Relaxed);
    w[2].fetch_add(ms, Relaxed);
    w[3].fetch_add(lists as u64, Relaxed);
    thread(3);
    Waiting(Some((why.min(WHYS - 1), at, ms)))
}

impl Drop for Waiting {
    fn drop(&mut self) {
        let Some((why, at, ms)) = self.0 else { return };
        let ns = now().saturating_sub(at);
        let w = &WAITS[why][usize::from(!RECORDS.get())];
        w[1].fetch_add(ns, Relaxed);
        if ms < EARLY_MS {
            w[4].fetch_add(1, Relaxed);
            w[5].fetch_add(ns, Relaxed);
        }
        WAIT_AT[(ms as usize).min(SLICES - 1)].fetch_add(ns, Relaxed);
        MARK[M_WAIT_US].fetch_add(ns / 1000, Relaxed);
    }
}

/// Milliseconds after a present with a count of their own; later ones in the last.
const SLICES: usize = 48;
/// The graphics queue's ticks by the millisecond after the present before: 0 a list ran, 1 no submission
/// sent, 2 a sent submission not begun.
static CARD: [[AtomicU64; SLICES]; 3] = [const { [const { AtomicU64::new(0) }; SLICES] }; 3];
/// Ticks of [`card`] that no present was known for.
static UNPLACED: AtomicU64 = AtomicU64::new(0);

/// The graphics queue did `what` (0 ran a list, 1 stood with no submission sent, 2 stood with a sent one
/// not begun) from `from` to `to` of its clock.
pub(crate) fn card(queue: usize, what: usize, from: u64, to: u64) {
    if !on() || queue != crate::queues::GRAPHICS || to <= from {
        return;
    }
    slices(&CARD[what], from, to, true);
}

/// The causes of [`card_stood`], in its order.
const STOOD_CAUSES: [&str; 7] = [
    "between the lists of one submission",
    "no wait put on the queue ahead of it",
    "behind the wait for the copy queue",
    "behind the wait for the other queue's fence",
    "behind both of those waits",
    "behind a tile mapping sent to the queue (with or without those waits)",
    "behind another wait",
];
/// [`CARD`]'s third row (a sent submission not begun) again, by what was put on the queue ahead of the submission.
static STOOD: [[AtomicU64; SLICES]; 7] = [const { [const { AtomicU64::new(0) }; SLICES] }; 7];

/// The graphics queue stood with a sent submission not begun from `from` to `to` of its clock (each such stretch is
/// also given to [`card`] as its third kind), `cause` ([`STOOD_CAUSES`]) being what was put on the queue ahead of
/// that submission. A wait named here was on the queue ahead of the submission; that the queue stood for it and
/// not for the card itself to take the list is not shown by this.
pub(crate) fn card_stood(queue: usize, cause: usize, from: u64, to: u64) {
    if !on() || queue != crate::queues::GRAPHICS || to <= from {
        return;
    }
    slices(&STOOD[cause.min(STOOD.len() - 1)], from, to, false);
}

/// Adds the ticks from `from` to `to` of the graphics queue's clock to `row`, by the millisecond after the present
/// before; `unplaced`: ticks no present is known for are counted ([`UNPLACED`]).
fn slices(row: &[AtomicU64; SLICES], from: u64, to: u64, unplaced: bool) {
    let p = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
    let hz = p.1;
    if hz == 0 {
        return;
    }
    let mut t = from;
    while t < to {
        // The last present at or before `t`, and the one after.
        let after = p.0.partition_point(|&c| c <= t);
        if after == 0 {
            let end = p.0.front().copied().unwrap_or(to).min(to);
            if unplaced {
                UNPLACED.fetch_add(end.saturating_sub(t), Relaxed);
            }
            t = end.max(t + 1);
            continue;
        }
        let present = p.0[after - 1];
        let end = p.0.get(after).copied().unwrap_or(to).min(to);
        // Slice by slice.
        let mut a = t;
        while a < end {
            let slice = ((a - present) * 1000 / hz) as usize;
            let slice_end = present + (slice as u64 + 1) * hz / 1000;
            let b = slice_end.min(end).max(a + 1);
            row[slice.min(SLICES - 1)].fetch_add(b - a, Relaxed);
            a = b;
        }
        t = end.max(t + 1);
    }
}

fn why_name(why: usize) -> &'static str {
    match why {
        2 => "a synchronous submission or present",
        4 => "a wait for a memory value",
        5 => "title memory changed under shader writes",
        6 => "title memory read",
        7 => "a step of ours",
        8 => "lists in the air",
        10 => "a blocking fence wait",
        _ => "another reason",
    }
}

/// With the frame line: over `frames` frames since the last.
pub(crate) fn report(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    if extra() {
        waits_by_thread_report(frames);
    }
    if let Some(said) = larp_tracy::locks::report(frames) {
        tracing::info!("bandaid older locks (LARP_PAR_WAITS), a frame over {frames:.0} frames, by the kind of thread that took them: {said}");
    }
    {
        let mut us = std::mem::take(&mut *FRAMES_US.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(path) = std::env::var_os("LARP_PAR_FRAMES") {
            use std::io::Write;
            let line: Vec<String> = us.iter().map(|u| u.to_string()).collect();
            if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(file, "{:.1} {}", now() as f64 / 1e9, line.join(" "));
            }
        }
        let rows = std::mem::take(&mut *MARKED.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(path) = std::env::var_os("LARP_PAR_FRAMES") {
            use std::io::Write;
            let mut path = path;
            path.push(".marks");
            if let Ok(file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let mut file = std::io::BufWriter::new(file);
                for row in &rows {
                    let line: Vec<String> = row.iter().map(|u| u.to_string()).collect();
                    let _ = writeln!(file, "{}", line.join(" "));
                }
            }
        }
        if rows.len() >= 8 {
            let mut by: Vec<u32> = rows.iter().map(|r| r[0]).collect();
            by.sort_unstable();
            let median = by[by.len() / 2];
            let slow: Vec<&[u32; MARKS + 1]> = rows.iter().filter(|r| u64::from(r[0]) * 2 > u64::from(median) * 3).collect();
            let rest = rows.len() - slow.len();
            let mean = |slow_ones: bool, k: usize| {
                let (sum, n) = rows
                    .iter()
                    .filter(|r| (u64::from(r[0]) * 2 > u64::from(median) * 3) == slow_ones)
                    .fold((0u64, 0u64), |a, r| (a.0 + u64::from(r[k]), a.1 + 1));
                if n == 0 { 0.0 } else { sum as f64 / n as f64 }
            };
            let common = |slow_ones: bool, k: usize| {
                let mut seen: HashMap<u32, u32> = HashMap::new();
                for r in rows.iter().filter(|r| (u64::from(r[0]) * 2 > u64::from(median) * 3) == slow_ones && r[k + 1] != 0) {
                    *seen.entry(r[k]).or_default() += 1;
                }
                seen.into_iter().max_by_key(|s| s.1).map_or("none".to_owned(), |(v, n)| format!("{v} ({n} frames)"))
            };
            let said: Vec<String> = (0..MARKS)
                .map(|k| {
                    if k == M_VQ + 2 || k == M_VQ + 4 {
                        format!("{} {} / {}", MARK_NAMES[k], common(true, k + 1), common(false, k + 1))
                    } else {
                        format!("{} {:.0} / {:.0}", MARK_NAMES[k], mean(true, k + 1), mean(false, k + 1))
                    }
                })
                .collect();
            tracing::info!(
                "bandaid slow frames (LARP_PAR_WAITS): {} of {} frames over 1.5 times the median ({:.2} ms), their mean {:.2} \
                 ms against {:.2} of the other {}; what larp did in a slow frame / in another: {}",
                slow.len(),
                rows.len(),
                f64::from(median) / 1000.0,
                mean(true, 0) / 1000.0,
                mean(false, 0) / 1000.0,
                rest,
                said.join("; "),
            );
        }
        crate::heapahead::report(frames);
        crate::pieces::par_report(frames);
        crate::pager::par_report(frames);
        crate::texevents::par_report(frames);
        crate::pipeline::skip_report(frames);
        crate::descriptor::host::pass_split_report(frames);
        if let Some(text) = larp_tracy::locks::boost_report(frames) {
            tracing::info!("bandaid lock boosts (LARP_LOCK_BOOST=1), a frame: {text}");
        }
        {
            let made: Vec<String> =
                MADE.iter().zip(MADE_KINDS).map(|(n, kind)| format!("{kind} {:.2}", n.swap(0, Relaxed) as f64 / frames)).collect();
            tracing::info!("bandaid host objects made (LARP_PAR_WAITS), a frame: {}", made.join("; "));
        }
        if let Some(text) = larp_tracy::insn::report(frames) {
            tracing::info!("bandaid console instructions (LARP_PAR_INSN=1), over {frames:.0} frames: {text}");
        }
        if let Some(text) = null_views_report() {
            tracing::info!("bandaid buffer views left null (LARP_PAR_WAITS), since the start: {text}");
        }
        if let Some(text) = larp_tracy::insn::loops_report() {
            tracing::info!("bandaid zeroing loops (LARP_PATCH_CLZERO=1): {text}");
        }
        if let Some(text) = larp_tracy::writable::report(frames) {
            tracing::info!("bandaid writable record (LARP_INSN_RECORD=1), over {frames:.0} frames: {text}");
        }
        if let Some(text) = larp_tracy::vq::report(frames) {
            tracing::info!("bandaid VirtualQuery (LARP_PAR_VQ=1), over {frames:.0} frames: {text}");
        }
        if !us.is_empty() {
            us.sort_unstable();
            let at = |p: f64| us[((us.len() as f64 * p) as usize).min(us.len() - 1)] as f64 / 1000.0;
            let median = at(0.5);
            tracing::info!(
                "bandaid frames (LARP_PAR_WAITS), present to present over {} frames: median {:.2} ms, 90th {:.2}, 99th {:.2},                  longest {:.2}; over twice the median: {}",
                us.len(),
                median,
                at(0.9),
                at(0.99),
                us[us.len() - 1] as f64 / 1000.0,
                us.iter().filter(|&&u| f64::from(u) / 1000.0 > 2.0 * median).count(),
            );
        }
    }
    let mut waits: Vec<String> = Vec::new();
    for (why, by_role) in WAITS.iter().enumerate() {
        for (role, w) in by_role.iter().enumerate() {
            let v: Vec<f64> = w.iter().map(|a| a.swap(0, Relaxed) as f64).collect();
            if v[0] > 0.0 {
                waits.push(format!(
                    "{} ({why}) on {}: {:.2} a frame, {:.2} ms a frame, begun at ms {:.1} after the present on average with {:.0} \
                     host lists in the air; of them begun in the first {EARLY_MS} ms: {:.2} a frame, {:.2} ms a frame",
                    why_name(why),
                    ["threads that record lists", "other threads"][role],
                    v[0] / frames,
                    v[1] / 1e6 / frames,
                    v[2] / v[0],
                    v[3] / v[0],
                    v[4] / frames,
                    v[5] / 1e6 / frames,
                ));
            }
        }
    }
    let at: Vec<String> = WAIT_AT.iter().map(|a| format!("{:.1}", a.swap(0, Relaxed) as f64 / 1e6 / frames)).collect();
    let to_reset = (TO_RESET[0].swap(0, Relaxed) as f64, TO_RESET[1].swap(0, Relaxed) as f64);
    tracing::info!(
        "bandaid waits (LARP_PAR_WAITS), per frame over {frames:.0} frames: waits for submissions sent ahead to land: {}; their \
         ms by the millisecond after the present they began at: {}; from a present's beginning to the first list reset after it \
         {:.2} ms on average",
        if waits.is_empty() { "none".to_owned() } else { waits.join("; ") },
        at.join(" "),
        if to_reset.1 > 0.0 { to_reset.0 / to_reset.1 / 1e6 } else { 0.0 },
    );
    {
        let rows: Vec<String> = EXECUTE
            .iter()
            .enumerate()
            .filter_map(|(k, e)| {
                let v: Vec<f64> = e.iter().map(|a| a.swap(0, Relaxed) as f64).collect();
                (v[0] > 0.0).then(|| {
                    format!(
                        "{}{}: {:.2} a frame, {:.1} lists, called at ms {:.1}, translated at {:.1}, returned at {:.1}",
                        k + 1,
                        if k + 1 == EXECUTES { " and later" } else { "" },
                        v[0] / frames,
                        v[1] / v[0],
                        v[2] / v[0] / 1000.0,
                        v[3] / v[0] / 1000.0,
                        v[4] / v[0] / 1000.0
                    )
                })
            })
            .collect();
        tracing::info!(
            "bandaid executes (LARP_PAR_WAITS), the title's ExecuteCommandLists by their number in the frame, times as ms after              the present before on average: {}",
            if rows.is_empty() { "none".to_owned() } else { rows.join("; ") },
        );
    }
    let hz = PRESENTS.lock().unwrap_or_else(|e| e.into_inner()).1;
    if hz != 0 {
        let row = |what: usize| -> (f64, String) {
            let v: Vec<f64> = CARD[what].iter().map(|a| a.swap(0, Relaxed) as f64 * 1e3 / hz as f64 / frames).collect();
            (v.iter().sum(), v.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" "))
        };
        let (ran, unsent, sent) = (row(0), row(1), row(2));
        tracing::info!(
            "bandaid card (LARP_PAR_WAITS), the graphics queue by the millisecond after the present before, ms a frame in each \
             (the 48th has all later): a list ran ({:.2} in all): {}; no submission sent ({:.2}): {}; a sent submission not begun \
             ({:.2}): {}; not placed {:.2} ms a frame",
            ran.0,
            ran.1,
            unsent.0,
            unsent.1,
            sent.0,
            sent.1,
            UNPLACED.swap(0, Relaxed) as f64 * 1e3 / hz as f64 / frames,
        );
        // The third row again by what was put on the queue ahead of the submission ([`card_stood`]).
        let stood: Vec<String> = STOOD
            .iter()
            .zip(STOOD_CAUSES)
            .filter_map(|(row, cause)| {
                let v: Vec<f64> = row.iter().map(|a| a.swap(0, Relaxed) as f64 * 1e3 / hz as f64 / frames).collect();
                let sum: f64 = v.iter().sum();
                (sum >= 0.0005).then(|| format!("{cause} ({sum:.3}): {}", v.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ")))
            })
            .collect();
        tracing::info!(
            "bandaid card stood (LARP_PAR_WAITS), the graphics queue's \"a sent submission not begun\" by what was put on the \
             queue ahead of that submission, ms a frame in all and by the millisecond after the present before (the 48th has all \
             later): {}",
            if stood.is_empty() { "none".to_owned() } else { stood.join("; ") },
        );
    }
    {
        let stages: Vec<String> = STAGE_NS
            .iter()
            .enumerate()
            .map(|(i, a)| (i, a.swap(0, Relaxed) as f64 / 1e6 / frames))
            .filter(|s| s.1 >= 0.005)
            .map(|(i, ms)| format!("{} {ms:.2}", STAGE_NAMES[i]))
            .collect();
        let line = |a: &[AtomicU64; LIST_MS]| {
            a.iter().map(|v| format!("{:.1}", v.swap(0, Relaxed) as f64 / frames)).collect::<Vec<_>>().join(" ")
        };
        let spans = (LIST_NS[0].swap(0, Relaxed) as f64 / 1e6 / frames, LIST_NS[1].swap(0, Relaxed) as f64 / frames);
        let pass: Vec<f64> = HEAP_PASS.iter().map(|a| a.swap(0, Relaxed) as f64).collect();
        let passes = pass[0].max(1.0);
        tracing::info!(
            "bandaid heap pass (LARP_PAR_WAITS), the pass over the heap's buffer views: {:.2} a frame, begun at ms {:.1} after              the present on average, {:.2} ms each ({:.2} of them the looks at the slots), {:.0} slots looked at and {:.0} spans refreshed each; records of view slots              written by the millisecond after the present (the 48th has all later): {}",
            pass[0] / frames,
            pass[1] / 1000.0 / passes,
            pass[2] / 1000.0 / passes,
            HEAP_LOOKS_US.swap(0, Relaxed) as f64 / 1000.0 / passes,
            pass[3] / passes,
            pass[4] / passes,
            SLOTS_MS.iter().map(|v| format!("{:.0}", v.swap(0, Relaxed) as f64 / frames)).collect::<Vec<_>>().join(" "),
        );
        {
            let l: Vec<f64> = LOOKS.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
            let list = |names: &[&str], at: usize, scale: f64, digits: usize| {
                names.iter().enumerate().map(|(i, name)| format!("{name} {:.digits$}", l[at + i] / scale)).collect::<Vec<_>>().join(", ")
            };
            if l[6..14].iter().sum::<f64>() > 0.0 {
                tracing::info!(
                    "bandaid heap looks (LARP_PAR_WAITS), the heap pass's looks at the slots, a frame: {:.0} looks; named by: {}; {:.0} \
                     found the kept pick as it was (same copy, range, watched memory and entry), {:.0} found the slot made from its \
                     record already ({:.2} of those with another pick than the kept one); the pass's own making put {:.0} slots back among the written (the next pass looks at them again); \
                     by what the slot holds: {}; ms a frame: {}; after the looks, ms a frame: the copies' spans gathered {:.3}, the copies asked to refresh over them {:.3}",
                    l[6..14].iter().sum::<f64>(),
                    list(&LOOK_WHY, 0, 1.0, 0),
                    l[5],
                    l[LOOKS_MADE],
                    l[LOOKS_MADE_CHANGED],
                    l[LOOKS_ECHO],
                    list(&LOOK_KINDS, 6, 1.0, 0),
                    list(&LOOK_PARTS, 14, 1e6, 3),
                    l[LOOKS_SPANS] / 1e6,
                    l[LOOKS_SPANS + 1] / 1e6,
                );
            }
        }
        tracing::info!(
            "bandaid submit (LARP_PAR_WAITS), the submissions inside the title's executes by stage, ms a frame: {}",
            if stages.is_empty() { "none".to_owned() } else { stages.join("; ") },
        );
        let by: Vec<String> = STAGE_BY
            .iter()
            .zip(GROUP_NAMES)
            .filter_map(|(group, name)| {
                let stages: Vec<String> = group
                    .iter()
                    .zip(STAGE_NAMES)
                    .map(|(ns, stage)| (stage, ns.swap(0, Relaxed) as f64 / 1e6 / frames))
                    .filter(|&(_, ms)| ms >= 0.005)
                    .map(|(stage, ms)| format!("{stage} {ms:.2}"))
                    .collect();
                (!stages.is_empty()).then(|| format!("{name}: {}", stages.join(", ")))
            })
            .collect();
        if !by.is_empty() {
            tracing::info!(
                "bandaid submit by execute (LARP_PAR_WAITS), the stages of the submit line by the execute of the frame they were in, ms a frame: {}",
                by.join("; ")
            );
        }
        let sends: Vec<String> = PART
            .iter()
            .zip(GROUP_NAMES)
            .filter_map(|(group, name)| {
                let parts: Vec<String> = group
                    .iter()
                    .zip(PART_NAMES)
                    .map(|(p, part)| {
                        (
                            part,
                            p[0].swap(0, Relaxed) as f64 / 1e6 / frames,
                            p[1].swap(0, Relaxed) as f64 / frames,
                            p[2].swap(0, Relaxed) as f64 / 1024.0 / frames,
                        )
                    })
                    .filter(|&(_, ms, n, _)| ms >= 0.0005 || n >= 0.05)
                    .map(|(part, ms, n, kib)| {
                        if kib > 0.0 { format!("{part} {ms:.3} ms ({n:.1}, {kib:.0} KiB)") } else { format!("{part} {ms:.3} ms ({n:.1})") }
                    })
                    .collect();
                (!parts.is_empty()).then(|| format!("{name}: {}", parts.join(", ")))
            })
            .collect();
        if !sends.is_empty() {
            tracing::info!(
                "bandaid sends (LARP_PAR_WAITS), the parts of the sends ahead of the submissions by the execute they were in, ms a frame \
                 (things handled a frame, their KiB a frame): {}",
                sends.join("; ")
            );
        }
        crate::heapfeed::takes_line(frames);
        crate::heapfeed::tickets_line(frames);
        crate::host::presend_line(frames);
        crate::tparts::line(frames);
        crate::queue::batch_line(frames);
        span_line();
        tracing::info!(
            "bandaid lists (LARP_PAR_WAITS), a frame: {:.1} lists from their reset to their close on the same thread {:.2} ms \
             summed; by the millisecond after the present (the 48th has all later): resets: {}; closes: {}",
            spans.1,
            spans.0,
            line(&RESETS_MS),
            line(&CLOSES_MS),
        );
        if extra() {
            line_ms_report();
        }
    }
    let threads = THREADS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut rows: Vec<(u32, [u64; 4])> = threads.into_iter().collect();
    rows.sort_by(|a, b| (b.1[1] + b.1[2], b.1[0]).cmp(&(a.1[1] + a.1[2], a.1[0])));
    let recording = rows.iter().filter(|r| r.1[0] > 0).count();
    let executing: Vec<String> = rows
        .iter()
        .filter(|r| r.1[1] + r.1[2] + r.1[3] > 0)
        .take(12)
        .map(|(id, c)| {
            format!(
                "thread {id}: {:.1} resets, {:.1} executes, {:.1} presents, {:.2} waits for flights",
                c[0] as f64 / frames,
                c[1] as f64 / frames,
                c[2] as f64 / frames,
                c[3] as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "bandaid threads (LARP_PAR_WAITS), a frame: {recording} threads reset lists; those that execute, present or wait for \
         flights: {}",
        if executing.is_empty() { "none".to_owned() } else { executing.join("; ") },
    );
    // Processor time a frame: the threads that reset lists (the title's recording threads), those that execute
    // or present, the translating threads, and the whole process.
    let mut cpu = CPU.lock().unwrap_or_else(|e| e.into_inner());
    let cpu = cpu.get_or_insert_with(Default::default);
    let ms = |n: u64| n as f64 / 1e4 / frames;
    let mut recorders = (0u32, 0u64, 0u64);
    let mut submitters = (0u32, 0u64);
    for (id, c) in &rows {
        let t = took(cpu, *id);
        if c[1] + c[2] > 0 {
            submitters = (submitters.0 + 1, submitters.1 + t);
        } else if c[0] > 0 {
            recorders = (recorders.0 + 1, recorders.1 + t, recorders.2.max(t));
        }
    }
    let workers: Vec<u32> = WORKERS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let (mut ours, mut ours_most) = (0u64, 0u64);
    for id in &workers {
        let t = took(cpu, *id);
        ours += t;
        ours_most = ours_most.max(t);
    }
    let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: our own process and four valid out pointers.
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } != 0;
    let before = PROCESS_100NS.swap(k + u, Relaxed);
    let process = if ok && before != 0 { (k + u).saturating_sub(before) } else { 0 };
    tracing::info!(
        "bandaid processor (LARP_PAR_WAITS), ms of processor time a frame: the process {:.1}; {} threads that reset          lists {:.1} (the most on one {:.1}); {} that execute or present {:.1}; {} translating threads {:.1} (the most          on one {:.1}); all else {:.1}",
        ms(process),
        recorders.0,
        ms(recorders.1),
        ms(recorders.2),
        submitters.0,
        ms(submitters.1),
        workers.len(),
        ms(ours),
        ms(ours_most),
        ms(process.saturating_sub(recorders.1 + submitters.1 + ours)),
    );
}

// ---- Buffer views left null (why a shader may read nothing where the title put data) ----
//
// `descriptor::host` leaves a buffer view's host slot null when it cannot make the view on the host copy of the
// title's memory, and says the first of each kind once. Which views those are differs from run to run (a typed view
// lies on an element of its copy or not by where the copy begins), so they are counted here by kind for every run:
// the question is whether a run with a wrong picture (the character's hair lit flat) has kinds a right one lacks.

/// By reason (`descriptor::host::buffer_null`'s numbers from 10), since the start.
static NULL_WHY: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// Kinds: the key (reason, unordered, element bytes, view bytes), times, an address of one.
static NULL_KIND: [[AtomicU64; 3]; 64] = [const { [const { AtomicU64::new(0) }; 3] }; 64];
/// Views of kinds past the table.
static NULL_CROWDED: AtomicU64 = AtomicU64::new(0);
/// The total the last report said.
static NULL_SAID: AtomicU64 = AtomicU64::new(0);
const NULL_NAMES: [&str; 12] = [
    "no host copy of its memory",
    "typed view not on an element of its copy",
    "typed view not on an element of its copy, which has grids but none that fits",
    "typeless typed view",
    "no elements",
    "past its copy's end",
    "raw view the host would refuse",
    "view the host would refuse",
    "its copy cannot be written by shaders",
    "structured view off 16 bytes",
    "root view off 16 bytes",
    "another reason",
];

/// A buffer view was left null for the reason of this number.
pub(crate) fn null_view_why(why: u8) {
    if on() {
        let i = usize::from(why.saturating_sub(10)).min(NULL_WHY.len() - 1);
        if let Some(n) = NULL_WHY.get(i) {
            n.fetch_add(1, Relaxed);
        }
    }
}

/// A buffer view of `len` bytes at the title's `address`, of `element` bytes an element, was left null.
pub(crate) fn null_view(why: u8, unordered: bool, element: u64, len: u64, address: u64) {
    if !on() {
        return;
    }
    let key = u64::from(why) | u64::from(unordered) << 8 | element.min(0xffff) << 16 | len.min(0xffff_ffff) << 32;
    for slot in &NULL_KIND {
        let now = slot[0].load(Relaxed);
        if now == key || (now == 0 && slot[0].compare_exchange(0, key, Relaxed, Relaxed).map_or_else(|n| n == key, |_| true)) {
            if slot[1].fetch_add(1, Relaxed) == 0 {
                slot[2].store(address, Relaxed);
            }
            return;
        }
    }
    NULL_CROWDED.fetch_add(1, Relaxed);
}

/// The line's text when views were left null since the last report said so (`None`: nothing new).
fn null_views_report() -> Option<String> {
    let by_why: Vec<u64> = NULL_WHY.iter().map(|n| n.load(Relaxed)).collect();
    let total: u64 = by_why.iter().sum();
    if total == 0 || NULL_SAID.swap(total, Relaxed) == total {
        return None;
    }
    let why: Vec<String> = by_why.iter().zip(NULL_NAMES).filter(|(n, _)| **n > 0).map(|(n, name)| format!("{name} {n}")).collect();
    let mut kinds: Vec<[u64; 3]> =
        NULL_KIND.iter().map(|k| [k[0].load(Relaxed), k[1].load(Relaxed), k[2].load(Relaxed)]).filter(|k| k[1] > 0).collect();
    kinds.sort_by_key(|k| std::cmp::Reverse(k[1]));
    let listed: Vec<String> = kinds
        .iter()
        .take(24)
        .map(|k| {
            let name = NULL_NAMES.get(((k[0] & 0xff) as usize).saturating_sub(10)).copied().unwrap_or("?");
            format!(
                "{}{} element {} B, view {} B: {} times (one at {:#x})",
                if k[0] >> 8 & 1 == 1 { "unordered, " } else { "" },
                name,
                k[0] >> 16 & 0xffff,
                k[0] >> 32,
                k[1],
                k[2]
            )
        })
        .collect();
    Some(format!(
        "{total} views; by reason: {}; {} kinds with their sizes ({} views of kinds past the table): {}",
        why.join(", "),
        kinds.len(),
        NULL_CROWDED.load(Relaxed),
        listed.join("; ")
    ))
}

// ---------------------------------------------------------------- bandaid: LARP_PAR_SPAN
//
// `LARP_PAR_SPAN=1` (measuring only, with LARP_PAR_WAITS=1): a thread `larp-span` looks at the state of every
// thread of the process about once a millisecond (`NtQuerySystemInformation`, the system's process list: per thread
// its scheduling state and wait reason) and counts, by kind of thread and by the millisecond after the present,
// how many were running, ready to run with no processor (ready, standby, deferred ready), or waiting (and of those,
// by the common wait reasons). Kinds: the title's recording threads (they reset lists), its submitting thread, its
// other threads (unnamed, no role: the job pools), larp's translating threads, larp's other threads. One line a
// 5 s, with the frame line. What it costs: one system call over all the system's threads a sample (some 0.2-0.5 ms
// of one processor), on this thread, wherever the scheduler puts it.

const SPAN_KINDS: usize = 5;
const SPAN_NAMES: [&str; SPAN_KINDS] = ["recording", "submitting", "title's other (job pools)", "larp-xlate", "larp's other"];
/// By kind, by state (running, ready, waiting on a user request or a lock-like wait, other waits), by ms bucket.
static SPAN: Mutex<Option<Vec<[[u64; 48]; 4]>>> = Mutex::new(None);
static SPAN_SAMPLES: [AtomicU64; 48] = [const { AtomicU64::new(0) }; 48];

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQuerySystemInformation(class: u32, info: *mut u8, len: u32, returned: *mut u32) -> i32;
}

fn span() {
    // SAFETY: no arguments.
    let process = unsafe { GetCurrentProcessId() } as u64;
    let mut buf: Vec<u64> = vec![0; 1 << 20];
    let mut names: HashMap<u32, u8> = HashMap::new();
    loop {
        std::thread::sleep(std::time::Duration::from_micros(900));
        let present = PRESENT_NS.load(Relaxed);
        if present == 0 {
            continue;
        }
        let bucket = ((now().saturating_sub(present)) / 1_000_000).min(47) as usize;
        let mut len = 0u32;
        // SAFETY: a buffer of its size; the call fills it with entries that point inside it.
        let status = unsafe { NtQuerySystemInformation(5, buf.as_mut_ptr().cast(), (buf.len() * 8) as u32, &mut len) };
        if status != 0 {
            if (len as usize) > buf.len() * 8 {
                buf.resize((len as usize).div_ceil(8) + 4096, 0);
            }
            continue;
        }
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast(), len as usize) };
        let word = |at: usize, n: usize| -> u64 { bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b)) };
        let roles: Vec<(u32, u8)> = ROLES.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let workers: Vec<u32> = WORKERS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut at = 0usize;
        loop {
            if at + 0x100 > bytes.len() {
                break;
            }
            let next = word(at, 4) as usize;
            let threads = word(at + 4, 4) as usize;
            let pid = word(at + 0x50, 8);
            if pid == process {
                let mut counts = [[0u64; 4]; SPAN_KINDS];
                for t in 0..threads {
                    let e = at + 0x100 + t * 0x50;
                    if e + 0x50 > bytes.len() {
                        break;
                    }
                    let tid = word(e + 0x30, 8) as u32;
                    let state = word(e + 0x44, 4);
                    let reason = word(e + 0x48, 4);
                    let role = roles.iter().filter(|r| r.0 == tid).map(|r| r.1).max().unwrap_or(0);
                    let kind = match role {
                        1 => 0,
                        2 => 1,
                        _ if workers.contains(&tid) => 3,
                        _ => {
                            let named = *names.entry(tid).or_insert_with(|| {
                                // SAFETY: plain calls; the description is the system's string, freed with LocalFree.
                                let handle = unsafe { OpenThread(0x0800, 0, tid) };
                                let mut named = 0u8;
                                if handle != 0 {
                                    let mut text: *mut u16 = std::ptr::null_mut();
                                    if unsafe { GetThreadDescription(handle, &mut text) } >= 0 && !text.is_null() {
                                        named = u8::from(unsafe { *text } != 0);
                                        unsafe { LocalFree(text.cast()) };
                                    }
                                    unsafe { CloseHandle(handle) };
                                }
                                named
                            });
                            if named == 1 { 4 } else { 2 }
                        }
                    };
                    // States: 2 running; 1 ready, 3 standby, 7 deferred ready; 5 waiting (reasons 6 user request,
                    // 37 alerted by thread id: the user-mode locks and WaitOnAddress, 13 user-mode queue).
                    let s = match state {
                        2 => 0,
                        1 | 3 | 7 => 1,
                        5 if reason == 6 || reason == 37 => 2,
                        _ => 3,
                    };
                    counts[kind][s] += 1;
                }
                let mut g = SPAN.lock().unwrap_or_else(|e| e.into_inner());
                let all = g.get_or_insert_with(|| vec![[[0; 48]; 4]; SPAN_KINDS]);
                for (k, c) in counts.iter().enumerate() {
                    for (s, n) in c.iter().enumerate() {
                        all[k][s][bucket] += n;
                    }
                }
                SPAN_SAMPLES[bucket].fetch_add(1, Relaxed);
                break;
            }
            if next == 0 {
                break;
            }
            at += next;
        }
    }
}

/// The line: by kind, threads running / ready with no processor / waiting (lock-like) / waiting (other), on average
/// over the samples, in all and by ms bucket of 4 ms for the first 36 ms after the present.
pub(crate) fn span_line() {
    let Some(all) = SPAN.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    let samples: Vec<u64> = SPAN_SAMPLES.iter().map(|a| a.swap(0, Relaxed)).collect();
    let total: u64 = samples.iter().sum();
    if total == 0 {
        return;
    }
    let mut parts = Vec::new();
    for (k, name) in SPAN_NAMES.iter().enumerate() {
        let avg = |s: usize| all[k][s].iter().sum::<u64>() as f64 / total as f64;
        let by: Vec<String> = (0..9)
            .map(|b| {
                let n: u64 = samples[b * 4..b * 4 + 4].iter().sum();
                let v = |s: usize| all[k][s][b * 4..b * 4 + 4].iter().sum::<u64>() as f64 / n.max(1) as f64;
                format!("{:.1}/{:.1}/{:.1}", v(0), v(1), v(2) + v(3))
            })
            .collect();
        parts.push(format!(
            "{name}: running {:.2}, ready with no processor {:.2}, waiting lock-like {:.2}, waiting other {:.2}; by 4 ms from the present (running/ready/waiting): {}",
            avg(0),
            avg(1),
            avg(2),
            avg(3),
            by.join(" ")
        ));
    }
    tracing::info!("bandaid span (LARP_PAR_SPAN), threads on average over {total} samples: {}", parts.join("; "));
}
