//! bandaid: where translation's time goes, counted only with
//! `LARP_PAR_WAITS=1`. Each part is a guard that reads the processor's time-stamp counter at its start and its
//! drop (inclusive: a part inside another is in both), summed per thread and moved into shared counters at the
//! end of each translated list (`flush`, from `crate::defer`) and every 4,096 parts on threads that never end a
//! deferred list. The forecast of B1: per host list, the set of (record, class) the table walk looked up by
//! `list_entry`; a lookup whose key is in the set already would have been a hit of B1's cache. No behaviour
//! changes. Line "bandaid translation parts" with the frame line. On only with `LARP_PAR_PARTS=1` and
//! `LARP_PAR_WAITS=1` (its own cost, some 2-3 ms of translators' processor a frame, stays out of other runs).

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

pub(crate) const BIND: usize = 0;
pub(crate) const TABLE_LISTS: usize = 1;
pub(crate) const BUILD: usize = 2;
pub(crate) const LIST_ENTRY: usize = 3;
pub(crate) const BYTES_WORD: usize = 4;
pub(crate) const READ_ENTRY: usize = 5;
pub(crate) const READABLE: usize = 6;
pub(crate) const PUT: usize = 7;
pub(crate) const ROOT_VIEW: usize = 8;
pub(crate) const ROOT_SRV: usize = 9;
pub(crate) const ROOT_UAV: usize = 10;
pub(crate) const UPLOAD_VIEW: usize = 11;
pub(crate) const DRAWS: usize = 12;
pub(crate) const DISPATCH: usize = 13;
pub(crate) const HEAP_BUFFERS: usize = 14;
pub(crate) const DRIVER_DRAW: usize = 15;
pub(crate) const WHOLE: usize = 16;
pub(crate) const LE_HIT: usize = 17;
pub(crate) const LE_MISS: usize = 18;
pub(crate) const PIPE_HERE: usize = 19;
pub(crate) const BIND_GRAPHICS: usize = 20;
pub(crate) const BIND_COMPUTE: usize = 21;
/// The translating thread's own processor time over a deferred list (`QueryThreadCycleTime`, in the counter's
/// ticks), set at the list's end ([`list_begin`], [`flush`]).
pub(crate) const WHOLE_CPU: usize = 22;
pub(crate) const BIND_CLEAN: usize = 23;
/// larp's hooks called from title threads (any thread; on title threads in practice).
pub(crate) const HOOK_FEED: usize = 24;
pub(crate) const HOOK_OWNED: usize = 25;
pub(crate) const HOOK_MIRROR: usize = 26;
pub(crate) const HOOK_ALLOC: usize = 27;
pub(crate) const HOOK_COPYDESC: usize = 28;
pub(crate) const HOOK_VIEW: usize = 29;
const PARTS: usize = 30;
const NAMES: [&str; PARTS] = [
    "State::bind",
    "table walk (table_lists)",
    "of it the build branch of stand",
    "list_entry",
    "bytes_word",
    "read_entry",
    "readable",
    "put",
    "root_view",
    "root_srv",
    "root_uav",
    "upload_view",
    "draw, draw_indexed, execute_indirect (with their bind)",
    "dispatch (with its bind)",
    "heap_buffers (with the pass where made inside)",
    "larp-vk recording: queued binds, root flush and each draw/dispatch/indirect (Sent::run)",
    "whole translation of deferred lists",
    "list_entry where the forecast hit",
    "list_entry where it missed",
    "pipelines made (loaded) on this thread at their first use",
    "of State::bind graphics",
    "of State::bind compute",
    "whole translation of deferred lists, the thread's processor time",
    "of State::bind the binds with nothing changed since the last at their bind point",
    "hook: the fed heap's announcements (heapfeed::written, with their copies)",
    "hook: whole-object uploads (owned_upload: texture unlocks, object closes, taken buffers)",
    "hook: view slots made from records (HostHeap::make_from)",
    "hook: allocate_upload",
    "hook: descriptor copies (CopyDescriptorsSimple)",
    "hook: views created (CreateConstantBufferView/ShaderResourceView/UnorderedAccessView)",
];

/// Entries built by stand's build branch; `list_entry` lookups; of them keys seen before in the same host list.
const ENTRIES: usize = 0;
const LOOKUPS: usize = 1;
const HITS: usize = 2;
/// `list_entry` answered from the list's bits at once (its first branch: the staged slot named already).
pub(crate) const FAST: usize = 3;
/// `list_entry` took a staged view (`stage::take`).
pub(crate) const TAKEN: usize = 4;
/// Builds of stand; of them, builds whose table (shape bits and records) the same host list built before, and their
/// builds whose table any list built before in the same frame (on this thread).
const BUILDS: usize = 5;
const REPEAT_LIST: usize = 6;
const REPEAT_FRAME: usize = 7;
pub(crate) const BINDS_CLEAN: usize = 8;
pub(crate) const BINDS_DIRTY: usize = 9;
/// Of the builds that repeat a table of their host list (REPEAT_LIST): entries not carried (walked), all their
/// entries, the ticks of their build branch, the ticks of their `put`, and how many were put.
const REPEAT_WALKED: usize = 10;
const REPEAT_ENTRIES: usize = 11;
const REPEAT_TICKS: usize = 12;
const REPEAT_PUT_TICKS: usize = 13;
const REPEAT_PUTS: usize = 14;
/// All builds' build-branch ticks (from the hash's begin to its end), for the share.
const BUILD_TICKS: usize = 15;
/// Host `SetPipelineState` calls (bind): the first of that pipeline in its host list, and again; their ticks; those
/// where the title's pipeline is the one it had at the host list's last set (a switch of larp's own: a variant).
const PSO_FIRST: usize = 16;
const PSO_AGAIN: usize = 17;
const PSO_FIRST_TICKS: usize = 18;
const PSO_AGAIN_TICKS: usize = 19;
const PSO_VARIANT: usize = 20;
const PSO_VARIANT_TICKS: usize = 21;
const NCOUNTS: usize = 22;

static ON: OnceLock<bool> = OnceLock::new();
static SUMS: [[AtomicU64; 2]; PARTS] = [const { [const { AtomicU64::new(0) }; 2] }; PARTS];
static COUNTS: [AtomicU64; NCOUNTS] = [const { AtomicU64::new(0) }; NCOUNTS];
/// The longest deferred list's whole translation since the last line (ticks), and its parts.
static LONGEST: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static LONGEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static TICKS_PER_US: OnceLock<f64> = OnceLock::new();
static SAID: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LOCAL: RefCell<[[u64; 2]; PARTS]> = const { RefCell::new([[0; 2]; PARTS]) };
    static LOCAL_COUNTS: RefCell<[u64; NCOUNTS]> = const { RefCell::new([0; NCOUNTS]) };
    static PENDING: Cell<u32> = const { Cell::new(0) };
    /// The forecast's set: the host list it is for, and its keys.
    static SEEN: RefCell<(u64, crate::host::FastSet<([u64; 4], u8)>)> = RefCell::new((u64::MAX, Default::default()));
    /// This deferred list's parts so far (not emptied by the periodic flush), and the thread's cycle time at its start.
    static LIST: RefCell<[u64; PARTS]> = const { RefCell::new([0; PARTS]) };
    static LIST_CYCLES: Cell<u64> = const { Cell::new(0) };
    /// Pipelines set in the host list so far, and the title pipeline at the last set ([`pso_set`]).
    static PSOS: RefCell<(u64, crate::host::FastSet<usize>, usize)> = RefCell::new((u64::MAX, Default::default(), 0));
    /// The whole-table repeat count's sets: per host list, and per frame.
    static TABLES: RefCell<(u64, crate::host::FastSet<u64>, u64, crate::host::FastSet<u64>)> =
        RefCell::new((u64::MAX, Default::default(), u64::MAX, Default::default()));
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryThreadCycleTime(thread: isize, cycles: *mut u64) -> i32;
    fn GetCurrentThread() -> isize;
}

fn cycles() -> u64 {
    let mut c = 0u64;
    // SAFETY: this thread's pseudo handle and a place for the answer.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c
}

/// A deferred list's translation begins on this thread.
pub(crate) fn list_begin() {
    if on() {
        LIST_CYCLES.set(cycles());
        LIST.with(|l| *l.borrow_mut() = [0; PARTS]);
    }
}

/// The hash of one table build (its entries' shape bits and records), for the repeat count.
pub(crate) struct TableHash(u64, bool, u64);

impl TableHash {
    #[inline]
    pub(crate) fn begin(heap: u64) -> TableHash {
        let on = on();
        TableHash(heap ^ 0x51_7cc1_b727_220a, on, if on { ticks() } else { 0 })
    }
    #[inline]
    pub(crate) fn add(&mut self, shape: u32, record: Option<[u64; 4]>) {
        if !self.1 {
            return;
        }
        let mut mix = |x: u64| {
            let h = (self.0 ^ x ^ (x >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            self.0 = h ^ (h >> 29);
        };
        mix(u64::from(shape));
        match record {
            Some(r) => r.iter().for_each(|&w| mix(w)),
            None => mix(u64::MAX),
        }
    }
    /// The build in host list `list` ended with `entries` entries, `carried` of them carried; whether its table
    /// repeats one the same host list built before.
    pub(crate) fn end(self, list: u64, carried: u64, entries: usize) -> bool {
        if !self.1 {
            return false;
        }
        let took = ticks().saturating_sub(self.2);
        let frame = crate::frame::current();
        let (in_list, in_frame) = TABLES.with(|t| {
            let mut t = t.borrow_mut();
            if t.0 != list {
                t.0 = list;
                t.1.clear();
            }
            if t.2 != frame {
                t.2 = frame;
                t.3.clear();
            }
            (!t.1.insert(self.0), !t.3.insert(self.0))
        });
        LOCAL_COUNTS.with(|c| {
            let mut c = c.borrow_mut();
            c[BUILDS] += 1;
            c[REPEAT_LIST] += u64::from(in_list);
            c[REPEAT_FRAME] += u64::from(in_frame);
            c[BUILD_TICKS] += took;
            if in_list {
                c[REPEAT_WALKED] += entries as u64 - carried.min(entries as u64);
                c[REPEAT_ENTRIES] += entries as u64;
                c[REPEAT_TICKS] += took;
            }
        });
        in_list
    }
}

#[inline]
pub(crate) fn on() -> bool {
    *ON.get_or_init(|| {
        let on = crate::parwaits::on() && std::env::var("LARP_PAR_PARTS").is_ok_and(|v| v.trim() == "1");
        if on {
            // The counter's rate, from 20 ms against the clock.
            let t = std::time::Instant::now();
            let a = ticks();
            std::thread::sleep(std::time::Duration::from_millis(20));
            let b = ticks();
            let _ = TICKS_PER_US.set((b - a) as f64 / t.elapsed().as_secs_f64() / 1e6);
        }
        on
    })
}

#[inline]
fn ticks() -> u64 {
    // SAFETY: the time-stamp counter, on every x86-64 processor.
    unsafe { core::arch::x86_64::_rdtsc() }
}

pub(crate) struct Part {
    which: usize,
    began: u64,
}

impl Drop for Part {
    #[inline]
    fn drop(&mut self) {
        if self.began == 0 {
            return;
        }
        let d = ticks().saturating_sub(self.began);
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            l[self.which][0] += d;
            l[self.which][1] += 1;
        });
        LIST.with(|l| l.borrow_mut()[self.which] += d);
        let n = PENDING.get() + 1;
        PENDING.set(n);
        if n >= 4096 {
            flush(false);
        }
    }
}

/// A part from here to the guard's drop (nothing without `LARP_PAR_WAITS=1`).
#[inline]
pub(crate) fn part(which: usize) -> Part {
    Part { which, began: if on() { ticks() } else { 0 } }
}

/// Stand's build branch built `n` entries.
#[inline]
pub(crate) fn entries(n: usize) {
    if on() {
        LOCAL_COUNTS.with(|c| c.borrow_mut()[ENTRIES] += n as u64);
    }
}

/// The forecast: `list_entry` is about to look up `record` of class `class` for host list `list`.
#[inline]
pub(crate) fn lookup(list: u64, record: Option<[u64; 4]>, class: u8) -> bool {
    if !on() {
        return false;
    }
    let hit = record.is_some_and(|record| {
        SEEN.with(|s| {
            let mut s = s.borrow_mut();
            if s.0 != list {
                s.0 = list;
                s.1.clear();
            }
            !s.1.insert((record, class))
        })
    });
    LOCAL_COUNTS.with(|c| {
        let mut c = c.borrow_mut();
        c[LOOKUPS] += 1;
        c[HITS] += u64::from(hit);
    });
    hit
}

/// bandaid (`LARP_PAR_PARTS=1`): a host `SetPipelineState` of `pso` in host list `list` took `took` ticks; `title`
/// is the title's pipeline then.
#[inline]
pub(crate) fn pso_set(list: u64, pso: usize, title: usize, took: u64) {
    if !on() {
        return;
    }
    let (first, variant) = PSOS.with(|s| {
        let mut s = s.borrow_mut();
        if s.0 != list {
            s.0 = list;
            s.1.clear();
            s.2 = usize::MAX;
        }
        let variant = s.2 == title;
        s.2 = title;
        (s.1.insert(pso), variant)
    });
    LOCAL_COUNTS.with(|c| {
        let mut c = c.borrow_mut();
        if first {
            c[PSO_FIRST] += 1;
            c[PSO_FIRST_TICKS] += took;
        } else {
            c[PSO_AGAIN] += 1;
            c[PSO_AGAIN_TICKS] += took;
        }
        if variant {
            c[PSO_VARIANT] += 1;
            c[PSO_VARIANT_TICKS] += took;
        }
    });
}

/// A `put` of a build that repeated a table of its host list took `took` ticks.
#[inline]
pub(crate) fn repeat_put(took: u64) {
    if on() {
        LOCAL_COUNTS.with(|c| {
            let mut c = c.borrow_mut();
            c[REPEAT_PUT_TICKS] += took;
            c[REPEAT_PUTS] += 1;
        });
    }
}

/// The time-stamp counter now, or 0 when the parts are off.
#[inline]
pub(crate) fn now() -> u64 {
    if on() { ticks() } else { 0 }
}

/// Counts one of [`FAST`], [`TAKEN`].
#[inline]
pub(crate) fn count(which: usize) {
    if on() {
        LOCAL_COUNTS.with(|c| c.borrow_mut()[which] += 1);
    }
}

/// Moves this thread's sums into the shared ones; `list_done`: a deferred list's translation ended (its whole
/// part is the last added), considered for the longest.
pub(crate) fn flush(list_done: bool) {
    if !on() {
        return;
    }
    PENDING.set(0);
    if list_done {
        let c = cycles().saturating_sub(LIST_CYCLES.get());
        LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            l[WHOLE_CPU][0] += c;
            l[WHOLE_CPU][1] += 1;
        });
        LIST.with(|l| l.borrow_mut()[WHOLE_CPU] = c);
    }
    let local = LOCAL.with(|l| std::mem::replace(&mut *l.borrow_mut(), [[0; 2]; PARTS]));
    for (s, l) in SUMS.iter().zip(local.iter()) {
        if l[1] != 0 {
            s[0].fetch_add(l[0], Relaxed);
            s[1].fetch_add(l[1], Relaxed);
        }
    }
    let counts = LOCAL_COUNTS.with(|c| std::mem::replace(&mut *c.borrow_mut(), [0; NCOUNTS]));
    for (s, c) in COUNTS.iter().zip(counts) {
        if c != 0 {
            s.fetch_add(c, Relaxed);
        }
    }
    if list_done {
        let list = LIST.with(|l| std::mem::replace(&mut *l.borrow_mut(), [0; PARTS]));
        if list[WHOLE] > LONGEST[WHOLE].load(Relaxed) {
            let _g = LONGEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            if list[WHOLE] > LONGEST[WHOLE].load(Relaxed) {
                for (s, l) in LONGEST.iter().zip(list.iter()) {
                    s.store(*l, Relaxed);
                }
            }
        }
    }
}

/// The line, over `frames` frames.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let per_us = TICKS_PER_US.get().copied().unwrap_or(1.0).max(1e-3);
    let parts: Vec<String> = (0..PARTS)
        .map(|i| {
            let (t, n) = (SUMS[i][0].swap(0, Relaxed), SUMS[i][1].swap(0, Relaxed));
            format!("{} {:.2} ms ({:.0} calls)", NAMES[i], t as f64 / per_us / 1000.0 / frames, n as f64 / frames)
        })
        .collect();
    let longest: Vec<String> = (0..PARTS)
        .filter_map(|i| {
            let t = LONGEST[i].swap(0, Relaxed);
            (t != 0).then(|| format!("{} {:.2}", NAMES[i], t as f64 / per_us / 1000.0))
        })
        .collect();
    let c: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    if !SAID.swap(true, Relaxed) {
        tracing::info!("bandaid translation parts: the time-stamp counter runs {per_us:.1} ticks a microsecond");
    }
    tracing::info!(
        "bandaid translation parts (LARP_PAR_WAITS), ms of processor and calls a frame, each part inclusive of those \
         inside it: {}; entries built by stand {:.0}, list_entry lookups {:.0}, of them a (record, class) seen before in \
         the same host list {:.0} ({:.0}%); list_entry answered from the list's bits at once {:.0}, took a staged view {:.0}; table builds {:.0}, of them a table (shape and records) the same host list built before {:.0} ({:.0}%), one built before in the frame on the same thread {:.0} ({:.0}%); binds with nothing changed since the last at their bind point {:.0} of {:.0}; the repeating builds (same host list): {:.0} entries of which {:.0} walked (not carried), build branch {:.2} ms of {:.2} ms for all builds, put {:.0} times {:.2} ms; host pipeline sets: first in their host list {:.0} ({:.2} ms), again {:.0} ({:.2} ms), with the title's pipeline unchanged since the list's last set (larp's variants) {:.0} ({:.2} ms); the longest deferred list since the last line, ms: {}",
        parts.join("; "),
        c[ENTRIES] as f64 / frames,
        c[LOOKUPS] as f64 / frames,
        c[HITS] as f64 / frames,
        if c[LOOKUPS] == 0 { 0.0 } else { c[HITS] as f64 * 100.0 / c[LOOKUPS] as f64 },
        c[FAST] as f64 / frames,
        c[TAKEN] as f64 / frames,
        c[BUILDS] as f64 / frames,
        c[REPEAT_LIST] as f64 / frames,
        if c[BUILDS] == 0 { 0.0 } else { c[REPEAT_LIST] as f64 * 100.0 / c[BUILDS] as f64 },
        c[REPEAT_FRAME] as f64 / frames,
        if c[BUILDS] == 0 { 0.0 } else { c[REPEAT_FRAME] as f64 * 100.0 / c[BUILDS] as f64 },
        c[BINDS_CLEAN] as f64 / frames,
        (c[BINDS_CLEAN] + c[BINDS_DIRTY]) as f64 / frames,
        c[REPEAT_ENTRIES] as f64 / frames,
        c[REPEAT_WALKED] as f64 / frames,
        c[REPEAT_TICKS] as f64 / per_us / 1000.0 / frames,
        c[BUILD_TICKS] as f64 / per_us / 1000.0 / frames,
        c[REPEAT_PUTS] as f64 / frames,
        c[REPEAT_PUT_TICKS] as f64 / per_us / 1000.0 / frames,
        c[PSO_FIRST] as f64 / frames,
        c[PSO_FIRST_TICKS] as f64 / per_us / 1000.0 / frames,
        c[PSO_AGAIN] as f64 / frames,
        c[PSO_AGAIN_TICKS] as f64 / per_us / 1000.0 / frames,
        c[PSO_VARIANT] as f64 / frames,
        c[PSO_VARIANT_TICKS] as f64 / per_us / 1000.0 / frames,
        longest.join(", ")
    );
}
