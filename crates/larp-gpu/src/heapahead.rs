//! bandaid: the once-a-frame pass over the view heap's buffer views made ahead of the frame,
//! by a thread of ours, into a host list of its own (`LARP_HEAP_AHEAD=1`, off by default;
//! needs submissions sent ahead, `crate::host::late`).
//!
//! Why: the pass (`crate::draw::State::heap_pass`: 750 slots looked at, 6,700 spans of memory
//! asked to be brought up to date, 8 to 11 ms) ran inside the first list of a frame that drew
//! with a shader picking buffers by index: on a recording thread of the title's (in one trace:
//! begun 7.1 ms after the present, 10.7 ms long) or, with `crate::defer`, on a translating
//! thread (begun at 7.9 ms, 8.4 ms long), and the title's second
//! ExecuteCommandLists, the first with real work, waited for that list (called 20.9 ms after
//! the present with deferral off; with it, called at 12.5 and stood 3.7 ms more). And what the
//! pass asks hangs on the list it ran in, to be done when that list is submitted: with
//! deferral that is the list translated first, which need not be the one submitted first, so
//! a list submitted before it could draw from buffers not yet brought up to date.
//!
//! The arrangement is the sibling forks' "list ahead of the frame" (`jaxe-gpu`'s
//! `queue.rs`, `ahead_of_frame`), in larp's form; nothing of their code is taken. At the
//! title's present the pass for the next frame begins on the thread here, with a host list
//! that holds nothing but the pass's asks. The first submission of the title's that holds a
//! list which asked for the heap's table of strides (`crate::draw::State::heap_buffers`) sends
//! that list first, in the title's order (through `crate::behind`'s line when that is on), so
//! the asks are done before any list that reads the buffers runs, whichever list was
//! translated first. If the pass is not finished then, the submitting thread stands for it
//! (counted); a frame that asks nothing drops the list unsent at the next present.
//!
//! What changes for the picture: the pass looks at the slots the title wrote up to the
//! present before the frame, not up to the moment its first such draw was translated (about a
//! fifth of a frame's 13,500 slot records were written by then; the rest were seen a frame
//! late already). The memory itself is read when the pass's list is submitted, as before.
//!
//! A heap first seen, or a frame the thread here did not begin a pass for, takes the pass
//! inside the list as before.
//!
//! Locks: [`STATE`] guards what the pass's thread and the title's threads tell each other. It
//! is not held while the pass runs or while a list is sent; the pass itself takes the locks
//! it took before (`crate::draw`'s kept picks), which serialize it against a pass made inside
//! a list.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::list::Detached;
use crate::object::This;

/// The key under which a host list notes that it asked for the heap's strides
/// (`crate::host::HostList::first_use`): no title resource is there.
pub(crate) const ASKED: usize = usize::MAX - 0x5e;

struct State {
    /// `LARP_HEAP_AHEAD=order`: the frame (`crate::frame::current`) the last pass was begun for.
    frame: u64,
    /// The title's view heap the passes are made for (held with a reference), 0: none yet.
    heap: usize,
    /// A pass is asked for and not begun.
    asked: bool,
    /// A pass is being made.
    running: bool,
    /// The frame under way has a pass of the thread here: asked, being made, ready or sent.
    covered: bool,
    /// The pass made and not sent: its host list.
    ready: Option<Detached>,
}

// SAFETY: D3D12 objects are free-threaded; the host list in `ready` is touched by the thread
// that takes it out, alone.
unsafe impl Send for State {}

static STATE: Mutex<State> = Mutex::new(State { frame: u64::MAX, heap: 0, asked: false, running: false, covered: false, ready: None });
/// A pass is asked for.
static WORK: Condvar = Condvar::new();
/// A pass was made.
static MADE: Condvar = Condvar::new();

/// Since the last report: passes made, their microseconds, lists sent, lists dropped unsent,
/// times a submitting thread stood for a pass and their microseconds (and the longest), asks
/// served by a pass of ours, asks that took the pass inside their list.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const PASSES: usize = 0;
const PASS_US: usize = 1;
const SENT: usize = 2;
const DROPPED: usize = 3;
const STOOD: usize = 4;
const STOOD_US: usize = 5;
const STOOD_MOST: usize = 6;
const SERVED: usize = 7;
const INSIDE: usize = 8;

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the pass is made ahead of the frame (`LARP_HEAP_AHEAD=1`).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_HEAP_AHEAD").is_ok_and(|v| v.trim() == "1") && started())
}

/// `LARP_HEAP_AHEAD=order`: the order alone is put right, with no thread of ours. The pass stays where it is made
/// (inside the first list of the frame that asks, on that list's thread), but what it asks to be brought up to date
/// hangs on a list of its own, which the first submission holding a list that asked sends first ([`before`]; the
/// submitting thread stands while the pass is still being made). After darner's `heap_order.rs`
/// (`DARNER_THIN_HEAP_ORDER`: there the refreshes are queued and claimed as steps in front of a submission's first
/// list; here they ride a host list of their own, which larp's submissions already order). Nothing of its code is
/// taken.
#[inline]
pub(crate) fn order() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_HEAP_AHEAD").is_ok_and(|v| v.trim() == "order");
        if on && !crate::host::late() {
            tracing::warn!("LARP_HEAP_AHEAD=order needs submissions sent ahead: the pass's asks stay on the list that makes it");
            return false;
        }
        if on {
            tracing::info!(
                "the pass over the heap's buffer views hangs what it asks on a list of its own, sent before the first list \
                 that asked (LARP_HEAP_AHEAD=order)"
            );
        }
        on
    })
}

/// `LARP_HEAP_AHEAD=order`, in a list that asked for the strides of `heap` in frame `frame`: makes the frame's pass
/// here if no list has begun it, into a list of its own. False: not this mode (the caller makes the pass as before).
pub(crate) fn made_in_order(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> bool {
    if !order() {
        return false;
    }
    let unsent = {
        let mut st = state();
        if st.frame == frame {
            STATS[SERVED].fetch_add(1, Relaxed);
            return true;
        }
        st.frame = frame;
        st.running = true;
        st.ready.take()
    };
    if let Some(list) = unsent {
        // (The frame before had no submission with a list that asked.)
        STATS[DROPPED].fetch_add(1, Relaxed);
        crate::list::recycle(vec![list], &[]);
    }
    let began = Instant::now();
    let made = crate::list::spare_list().map(|list| {
        list.reset();
        if let Some(buffer) = host.strides_buffer() {
            list.keep_res(buffer);
        }
        crate::draw::State::heap_pass(heap, host, &list);
        list.close();
        Detached::own(list)
    });
    STATS[PASSES].fetch_add(1, Relaxed);
    STATS[PASS_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[INSIDE].fetch_add(1, Relaxed);
    {
        let mut st = state();
        st.running = false;
        st.ready = made;
    }
    MADE.notify_all();
    true
}

fn started() -> bool {
    if !crate::host::late() {
        tracing::warn!("LARP_HEAP_AHEAD=1 needs submissions sent ahead: the pass over the heap's buffer views stays inside a list");
        return false;
    }
    let worker = || {
        crate::host::frame_thread();
        crate::front::critical();
        let ended = std::panic::catch_unwind(serve);
        if ended.is_err() {
            // A submitting thread would stand for the pass for good.
            crate::host::fail(format_args!("the thread that makes the pass over the heap's buffer views ahead of the frame panicked"));
        }
    };
    if let Err(e) = std::thread::Builder::new().name("larp-heap-ahead".into()).spawn(worker) {
        tracing::warn!(error = %e, "LARP_HEAP_AHEAD=1: no thread for the pass: it stays inside a list");
        return false;
    }
    tracing::info!(
        "the pass over the heap's buffer views is made ahead of the frame by a thread of ours, into a list of its own sent \
         before the first list that reads them (LARP_HEAP_AHEAD=1)"
    );
    true
}

/// The pass's thread.
fn serve() {
    loop {
        let heap = {
            let mut st = state();
            while !st.asked {
                st = WORK.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.asked = false;
            st.running = true;
            st.heap
        };
        // bandaid (`LARP_CHAIN_PRIO`): at the level found now.
        crate::front::chain_thread();
        crate::front::refresh_levels();
        let began = Instant::now();
        let made = make(heap as This);
        STATS[PASSES].fetch_add(1, Relaxed);
        STATS[PASS_US].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        {
            let mut st = state();
            st.running = false;
            st.ready = made;
            if st.ready.is_none() {
                st.covered = false;
            }
        }
        MADE.notify_all();
    }
}

/// One pass for `heap`, into a host list of its own: the list, closed.
fn make(heap: This) -> Option<Detached> {
    if heap.is_null() {
        return None;
    }
    // (Alive: a reference is held, [`serves`].)
    let heap = crate::descriptor::heap(heap);
    let host = heap.host()?;
    let list = crate::list::spare_list()?;
    list.reset();
    list.first_use(ASKED);
    if let Some(buffer) = host.strides_buffer() {
        list.keep_res(buffer);
    }
    crate::draw::State::heap_pass(heap, host, &list);
    list.close();
    Some(Detached::own(list))
}

/// A list asked for the strides of `heap` (the title's heap object): whether a pass of the
/// thread here covers the frame, so that the list makes none itself.
pub(crate) fn serves(heap: usize) -> bool {
    if !on() {
        return false;
    }
    let mut st = state();
    if st.heap != heap {
        // Another heap than the passes were made for (or the first): held from here on; this
        // frame's pass is made inside the list.
        crate::object::add_ref(heap as This);
        let before = std::mem::replace(&mut st.heap, heap);
        st.covered = false;
        drop(st);
        if before != 0 {
            // SAFETY: an object of the layer's the reference above was taken on: its function
            // table begins as IUnknown's, Release third.
            unsafe {
                let table = *(before as *const *const [usize; 3]);
                let release: extern "system" fn(This) -> u32 = std::mem::transmute((*table)[2]);
                release(before as This);
            }
        }
        STATS[INSIDE].fetch_add(1, Relaxed);
        return false;
    }
    let covered = st.covered;
    drop(st);
    STATS[if covered { SERVED } else { INSIDE }].fetch_add(1, Relaxed);
    covered
}

/// The title's present begins: the pass for the frame after it begins. One made for the frame
/// that ends and never asked for is dropped.
pub(crate) fn kick() {
    if !on() {
        return;
    }
    let unsent = {
        let mut st = state();
        let unsent = st.ready.take();
        if st.heap == 0 {
            st.covered = false;
        } else if st.running || st.asked {
            // (A pass longer than a frame: it is this frame's.)
            st.covered = true;
        } else {
            st.asked = true;
            st.covered = true;
        }
        unsent
    };
    WORK.notify_one();
    if let Some(list) = unsent {
        STATS[DROPPED].fetch_add(1, Relaxed);
        crate::list::recycle(vec![list], &[]);
    }
}

/// On the thread that submits the title's `lists` (translated, closed), before they are
/// taken: if one of them asked for the heap's strides and the frame's pass is not sent yet,
/// its list, to be sent first (the thread stands for a pass still being made).
/// bandaid (`LARP_EXEC_BATCH`): whether [`before`] would put a pass's list ahead of `lists` (nothing waited for or
/// taken).
pub(crate) fn wants(lists: &[This]) -> bool {
    if !on() && !order() {
        return false;
    }
    {
        let st = state();
        if (!st.covered && !order()) || (st.ready.is_none() && !st.running && !st.asked) {
            return false;
        }
    }
    lists.iter().flat_map(|&l| crate::list::host_lists_of(l)).any(|h| h.used(ASKED))
}

pub(crate) fn before(lists: &[This]) -> Option<Detached> {
    if !on() && !order() {
        return None;
    }
    {
        let st = state();
        if (!st.covered && !order()) || (st.ready.is_none() && !st.running && !st.asked) {
            return None;
        }
    }
    if !lists.iter().flat_map(|&l| crate::list::host_lists_of(l)).any(|h| h.used(ASKED)) {
        return None;
    }
    let mut st = state();
    if st.running || st.asked {
        let began = Instant::now();
        while st.running || st.asked {
            st = MADE.wait_timeout(st, std::time::Duration::from_millis(20)).unwrap_or_else(|e| e.into_inner()).0;
        }
        let us = began.elapsed().as_micros() as u64;
        STATS[STOOD].fetch_add(1, Relaxed);
        STATS[STOOD_US].fetch_add(us, Relaxed);
        STATS[STOOD_MOST].fetch_max(us, Relaxed);
    }
    let list = st.ready.take();
    if list.is_some() {
        STATS[SENT].fetch_add(1, Relaxed);
    }
    list
}

/// With the frame line: over `frames` frames since the last.
pub(crate) fn report(frames: f64) {
    if (!on() && !order()) || frames <= 0.0 {
        return;
    }
    let v: Vec<f64> = STATS.iter().map(|a| a.swap(0, Relaxed) as f64).collect();
    tracing::info!(
        "bandaid heap ahead (LARP_HEAP_AHEAD), a frame: {:.2} passes made into a list of their own, {:.2} ms each; {:.2} of their \
         lists sent ahead of the first list that asked, {:.2} dropped unsent; submitting threads stood for a pass {:.2} times, \
         {:.2} ms (longest {:.1}); lists that asked: {:.1} served by a pass made elsewhere, {:.1} made the pass themselves or \
         found it made inside a list",
        v[PASSES] / frames,
        if v[PASSES] > 0.0 { v[PASS_US] / 1000.0 / v[PASSES] } else { 0.0 },
        v[SENT] / frames,
        v[DROPPED] / frames,
        v[STOOD] / frames,
        v[STOOD_US] / 1000.0 / frames,
        v[STOOD_MOST] / 1000.0,
        v[SERVED] / frames,
        v[INSIDE] / frames,
    );
}
