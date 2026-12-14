//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};


use crate::host::{CopyClass, CopyUp};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
struct Queued {
    buffer: crate::res::Res,
    offset: u64,
    arena: Option<usize>,
    at: u64,
    len: u64,
    /// bandaid ([`probe`], `LARP_FEED_PROBE=1`): the title address the bytes were taken from, the
    /// announcement's [`Event`], and the bytes' hash as they were taken (0: not hashed).
    src: usize,
    event: u8,
    hash: u64,
    /// bandaid (`LARP_FEED_PATH=tickets`): its piece was cut from [`TSTAGING`], not the feed's own staging.
    ticketed: bool,
    /// bandaid (`LARP_INPLACE=1`): `buffer` is placed in a section of the title's ([`crate::inplace`]), read in
    /// place; kept by that module, and by the sends that name it until they finish ([`retire_copies`]).
    inplace: bool,
}

/// The upload buffers of their own of `queued` (no arena) let go once submission `sent` (`None`: the
/// submissions running now) has finished, one by one as before; the buffers placed in title memory
/// ([`Queued::inplace`]) named by them, each once, in one retirement.
fn retire_copies(queued: impl IntoIterator<Item = Queued>, sent: Option<u64>) {
    
    let mut in_place: Vec<crate::res::Res> = Vec::new();
    for q in queued {
        if q.inplace {
            if !in_place.iter().any(|b| std::sync::Arc::as_ptr(&b) == std::sync::Arc::as_ptr(&q.buffer)) {
                in_place.push(q.buffer);
            }
        } else if q.arena.is_none() {
            match sent {
                Some(number) => crate::host::retire_at(number, q.buffer),
                None => crate::host::retire(q.buffer),
            }
        }
    }
    if !in_place.is_empty() {
        match sent {
            Some(number) => crate::host::retire_at(number, in_place),
            None => crate::host::retire(in_place),
        }
    }
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    /// bandaid: how many copies were taken out of `queued` so far: copy `i` of `queued` is the
    /// `taken_out + i`-th ever queued ([`TAKER_FROM`]).
    taken_out: u64,
    staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    taken_out: 0,
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    // bandaid: counted (`larp_tracy::locks`, LARP_PAR_WAITS=1; off: the plain lock).
    larp_tracy::locks::Counted::lock_par(&FEED, larp_tracy::locks::FEED)
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// How many copies are queued: written under the feed's lock, read with none by the feed's own thread
/// ([`ahead`]).
static QUEUED_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A copy was queued, `len` now in the queue (under the feed's lock): the feed's own thread ([`ahead`]),
/// if there is one, is woken at the first and when a batch is there.
#[inline]
fn queued_now(len: usize) {
    QUEUED_LEN.store(len, Ordering::Relaxed);
    QUEUED.store(true, Ordering::Release);
    if (len == 1 || len == AHEAD_BATCH.load(Ordering::Relaxed))
        && let Some(Some(thread)) = AHEAD.get()
    {
        thread.unpark();
    }
}

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    // bandaid (LARP_PAR_WAITS=1): the copies by the announcement's event ([`takes_line`]).
    let since = crate::parwaits::part_begin();
    if since.is_some() && crate::parwaits::extra() {
        same_bytes_probe(src, len);
    }
    let done = crate::safecopy::copy_known(src as *const u8, dst, len);
    if let Some(since) = since {
        let t = if COPIER.get() { &APART_TAKES } else { &TAKES[TAKE_EVENT.get().min(EVENTS - 1)] };
        t[0].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
        t[1].fetch_add(1, Ordering::Relaxed);
        t[2].fetch_add(len as u64, Ordering::Relaxed);
    }
    if done {
        return;
    }
    count(FAULTED, 1);
    // SAFETY: `dst` is mapped upload memory of `len` bytes, written only
    // by this thread under the feed's lock.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// bandaid (LARP_PAR_WAITS=1): how often a take copies the same bytes again. One take in 16 hashes its
/// source range (64-bit words mixed) and compares the hash with the one kept for the same (address, length) from
/// its last sampled take: [0] sampled takes, [1] their bytes, [2] of them the same as last time, [3] their bytes.
static SAME: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SAME_KEPT: std::sync::Mutex<Option<crate::host::FastMap<(usize, usize), u64>>> = std::sync::Mutex::new(None);

fn same_bytes_probe(src: usize, len: usize) {
    thread_local!(static NTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });
    let n = NTH.get().wrapping_add(1);
    NTH.set(n);
    if n % 16 != 0 || len == 0 {
        return;
    }
    let mut buf = vec![0u8; len];
    if !crate::safecopy::copy_known(src as *const u8, buf.as_mut_ptr(), len) {
        return;
    }
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15 ^ len as u64;
    for c in buf.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0100_0000_01b3).rotate_left(29);
    }
    let same = {
        let mut k = SAME_KEPT.lock().unwrap_or_else(|e| e.into_inner());
        let map = k.get_or_insert_with(Default::default);
        if map.len() > 1 << 20 {
            map.clear();
        }
        map.insert((src, len), h) == Some(h)
    };
    SAME[0].fetch_add(1, Ordering::Relaxed);
    SAME[1].fetch_add(len as u64, Ordering::Relaxed);
    if same {
        SAME[2].fetch_add(1, Ordering::Relaxed);
        SAME[3].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// bandaid: per [`Event`], the copies of title bytes into upload memory since the last line: nanoseconds,
/// copies, bytes. Why: a kernel trace had the title's render thread in the copy instruction for a third of
/// its samples; this says which announcements carry the bytes and how long their copies take.
static TAKES: [[AtomicU64; 3]; EVENTS] = [const { [const { AtomicU64::new(0) }; 3] }; EVENTS];

thread_local! {
    /// The event of the announcement this thread is making ([`written_now`]).
    static TAKE_EVENT: std::cell::Cell<usize> = const { std::cell::Cell::new(EVENTS - 1) };
}

/// The line of [`TAKES`], per frame (called with the sends' line, LARP_PAR_WAITS=1).
pub(crate) fn takes_line(frames: f64) {
    const NAMES: [&str; EVENTS] = [
        "a cache write-back",
        "the frame heaps' flip",
        "a transient release",
        "a transient kick",
        "a retired transient page at an enqueue",
        "the material constants",
        "the record pool",
        "a view's instance lists",
        "a write of the layer's own",
    ];
    prepared_line(frames);
    probe_line(frames);
    crate::inplace::line(frames);
    let same: [f64; 4] = std::array::from_fn(|k| SAME[k].swap(0, Ordering::Relaxed) as f64);
    if same[0] > 0.0 {
        tracing::info!(
            "bandaid feed takes, the same bytes again (one take in 16 hashed against its last sampled take of the same              range), since the last line: {:.0} sampled, {:.0} KiB; of them the same as last time {:.0} ({:.0} %), {:.0} KiB              ({:.0} %)",
            same[0],
            same[1] / 1024.0,
            same[2],
            same[2] * 100.0 / same[0],
            same[3] / 1024.0,
            if same[1] > 0.0 { same[3] * 100.0 / same[1] } else { 0.0 },
        );
    }
    let t: Vec<[f64; 3]> = TAKES.iter().map(|t| std::array::from_fn(|k| t[k].swap(0, Ordering::Relaxed) as f64 / frames)).collect();
    if t.iter().all(|t| t[1] == 0.0) {
        return;
    }
    let each: Vec<String> = (0..EVENTS)
        .filter(|&i| t[i][1] > 0.0)
        .map(|i| format!("{} {:.1} copies, {:.0} KiB, {:.3} ms", NAMES[i], t[i][1], t[i][2] / 1024.0, t[i][0] / 1e6))
        .collect();
    tracing::info!(
        "bandaid feed takes (LARP_PAR_WAITS), the fed heap's announcements' copies of title bytes into upload memory by event, a frame: {}; in all {:.1} copies, {:.0} KiB, {:.3} ms",
        each.join("; "),
        t.iter().map(|t| t[1]).sum::<f64>(),
        t.iter().map(|t| t[2]).sum::<f64>() / 1024.0,
        t.iter().map(|t| t[0]).sum::<f64>() / 1e6
    );
}

/// bandaid, `LARP_FEED_COPY=unlocked` (off by default): an announcement takes its upload memory
/// and queues its copy under the feed's lock as before, but copies the title's bytes into that
/// memory with the lock let go. Why: the lock was found held at 40 to 50 % of 2,900 to 8,200 takes
/// a frame, the title's threads standing 14 to 30 ms a frame for it, and what it is held for is
/// the copy.
///
/// What keeps it right: (1) a send must not send a copy whose bytes are not there yet: an
/// announcement raises [`TAKING`] under the lock before it lets go and lowers it when its bytes
/// are in; [`send`] waits, under the lock, until it is zero. (2) Of two copies of the same bytes
/// the later queued must hold bytes at least as new: every copy's bytes are read after its own
/// place in the queue was taken, so after every announcement queued before it began, and an
/// announcement comes after its write. What a late read can see beyond that is a write not yet
/// announced, whose own copy is queued later still.
fn copy_unlocked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FEED_COPY").is_ok_and(|v| v.trim() == "unlocked" || v.trim() == "apart");
        if on {
            tracing::info!(
                "the fed graphics heap: announcements copy their bytes with the feed's lock let go; a send waits for those still \
                 copying (LARP_FEED_COPY=unlocked)"
            );
        }
        on
    })
}

/// Announcements that have queued copies whose bytes they are still taking
/// ([`copy_unlocked`]): raised under the feed's lock, lowered with no lock.
static TAKING: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// How many threads can take bytes with the lock let go at once; a thread past them copies under the
/// lock as without the switch.
const TAKERS: usize = 64;

/// Per announcing thread ([`taker`]): the number (as [`Feed::taken_out`] counts) of the first queued
/// copy whose bytes it is still taking, `u64::MAX` when it takes none. Written to a number under the
/// feed's lock, back to `u64::MAX` with no lock. A send that may leave copies queued (the feed's own
/// thread, [`drain`]) takes, under the lock, the copies before the lowest of these: all their bytes are
/// in. Why: that thread waiting for every announcement to finish, with the feed's lock held, kept the
/// announcers out for the length of the longest copy (1.7 ms a frame stood in the first run with both
/// switches).
static TAKER_FROM: [AtomicU64; TAKERS] = [const { AtomicU64::new(u64::MAX) }; TAKERS];

thread_local! {
    /// This thread's place in [`TAKER_FROM`]: `usize::MAX` not asked yet, [`TAKERS`] none left.
    static TAKER: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// This thread's place in [`TAKER_FROM`], given at its first announcement; `None` past [`TAKERS`]
/// threads.
/// bandaid: `LARP_FEED_HOLD=lean` (off by default), read once.
fn hold_lean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FEED_HOLD").is_ok_and(|v| v.trim() == "lean");
        if on {
            tracing::info!("fed heap: announcements do less inside the feed's lock (LARP_FEED_HOLD=lean)");
        }
        on
    })
}

fn taker() -> Option<usize> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut place = TAKER.get();
    if place == usize::MAX {
        place = NEXT.fetch_add(1, Ordering::Relaxed).min(TAKERS);
        TAKER.set(place);
    }
    (place < TAKERS).then_some(place)
}

/// bandaid, `LARP_TRIM=1` (off by default): costs of normal play that feed nothing the card or the
/// title needs. So far: the two clock reads of every announcement's section of the feed's lock
/// (8,500 a frame on the title's threads, for a debug line's "ms the lock was held").
fn trim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_TRIM").is_ok_and(|v| v.trim() == "1"))
}

/// bandaid, `LARP_FEED_COPY=apart` (off by default; implies `unlocked`): the bytes of a released
/// transient page (whole pages of 128 KiB, 12 MB a frame in a heavy scene, taken on the title's
/// render thread inside its enqueue of a batch) are taken by a thread of the feed's own,
/// `larp-feed-copy`. The announcement cuts the upload memory and queues the copy under the feed's
/// lock as `unlocked` does, hands the pieces over and returns.
///
/// The order rule it relies on: the page is not written again before the bytes are read. The
/// pages are those on the freed chains of the batch being enqueued (`apps/larp` `heap_events.rs`,
/// `enqueue_pages`): the batch's lists read them, the title gives them back to its pool no earlier
/// than its submit thread handles that batch, and every send waits for the copies in flight
/// ([`TAKING`]) inside the title's execute, so the bytes are read before that execute returns.
/// `LARP_FEED_PROBE=1` counts whether a page ever differs between its release and the send.
///
/// The copies in flight are told as an announcer's are: [`TAKING`] is raised by the announcement
/// and lowered by the thread when the bytes are in, and [`APART_FROM`] is the thread's place among
/// the takers. False, and the announcer copies itself, with fewer than four processors or if the
/// thread could not be started.
fn apart() -> Option<&'static Apart> {
    static ON: OnceLock<Option<Apart>> = OnceLock::new();
    ON.get_or_init(|| {
        if !std::env::var("LARP_FEED_COPY").is_ok_and(|v| v.trim() == "apart") {
            return None;
        }
        let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
        if processors < 4 {
            tracing::warn!(processors, "the fed graphics heap: no copying thread with fewer than four processors (LARP_FEED_COPY=apart copies as unlocked)");
            return None;
        }
        match std::thread::Builder::new().name("larp-feed-copy".into()).spawn(apart_thread) {
            Ok(_) => {
                tracing::info!("the fed graphics heap: released transient pages' bytes are taken by a thread of the feed's own (LARP_FEED_COPY=apart)");
                Some(Apart)
            }
            Err(e) => {
                tracing::warn!(error = %e, "the fed graphics heap: its copying thread could not be started (LARP_FEED_COPY=apart copies as unlocked)");
                None
            }
        }
    })
    .as_ref()
}

/// There is a copying thread ([`apart`]).
struct Apart;

/// One announcement's pieces for the copying thread: the number of its first queued copy, and up
/// to four pieces (title address, upload memory, bytes).
struct ApartJob {
    first: u64,
    pieces: [(usize, usize, usize); 4],
    n: usize,
}

/// The copying thread's line: the jobs waiting, in the order their copies were queued, and whether
/// the thread has one in hand. The lock protects these two; it is taken with the feed's lock held
/// (an announcement handing over) and with no lock held (the thread), never the other way round.
struct ApartLine {
    jobs: std::collections::VecDeque<ApartJob>,
    busy: bool,
}

static APART_LINE: Mutex<ApartLine> = Mutex::new(ApartLine { jobs: std::collections::VecDeque::new(), busy: false });
static APART_WORK: std::sync::Condvar = std::sync::Condvar::new();

/// The number (as [`Feed::taken_out`] counts) of the first queued copy the copying thread has not
/// finished, `u64::MAX` when it has none: written under [`APART_LINE`]. It may stand lower than the
/// truth for a moment (a job finished, the next not yet taken), never higher.
static APART_FROM: AtomicU64 = AtomicU64::new(u64::MAX);

/// The copying thread's takes since the last line: nanoseconds, copies, bytes ([`take`]).
static APART_TAKES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

thread_local! {
    /// This is the feed's copying thread ([`apart_thread`]).
    static COPIER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Hands an announcement's late pieces to the copying thread (under the feed's lock, [`TAKING`]
/// raised for them already): whether there is one.
fn apart_hand(first: u64, late: &[(usize, *mut u8, usize)]) -> bool {
    if apart().is_none() {
        return false;
    }
    let mut pieces = [(0usize, 0usize, 0usize); 4];
    for (to, from) in pieces.iter_mut().zip(late) {
        *to = (from.0, from.1 as usize, from.2);
    }
    let mut line = APART_LINE.lock().unwrap_or_else(|e| e.into_inner());
    if line.jobs.is_empty() && !line.busy {
        APART_FROM.store(first, Ordering::Release);
    }
    line.jobs.push_back(ApartJob { first, pieces, n: late.len().min(4) });
    drop(line);
    APART_WORK.notify_one();
    true
}

/// The feed's copying thread ([`apart`]).
fn apart_thread() {
    crate::front::critical();
    COPIER.set(true);
    loop {
        let job = {
            let mut line = APART_LINE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(job) = line.jobs.pop_front() {
                    line.busy = true;
                    APART_FROM.store(job.first, Ordering::Release);
                    break job;
                }
                line.busy = false;
                APART_FROM.store(u64::MAX, Ordering::Release);
                line = APART_WORK.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        for &(src, dst, len) in &job.pieces[..job.n] {
            take(src, dst as *mut u8, len);
        }
        TAKING.fetch_sub(1, Ordering::AcqRel);
    }
}

/// bandaid, `LARP_FEED_PROBE=1` (off by default; a measuring run, it costs a second read of every
/// byte): whether title memory an announcement named still holds, at the send, the bytes that
/// were taken at the announcement. Each copy taken under the feed's lock (not with
/// `LARP_FEED_COPY=unlocked` or `apart`, whose bytes are taken after the copy is queued) carries a
/// hash of its bytes; the send hashes the same title memory again ([`probe`]). Why: to move a copy
/// off the announcing thread, or to read a merged block once at the send, the bytes must not
/// change in between; this says per event how often they do.
fn probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FEED_PROBE").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("the fed graphics heap: every copy's title bytes are hashed at the announcement and again at the send (LARP_FEED_PROBE=1)");
        }
        on
    })
}

/// A hash of title memory `[src, src + len)`, never 0; read as [`take`] reads (a page that faults
/// counts as zeros).
fn hash_of(src: usize, len: usize) -> u64 {
    let mut block = [0u8; 4096];
    let (mut h, mut at) = (0x9E37_79B9_7F4A_7C15u64, 0usize);
    while at < len {
        let n = (len - at).min(block.len());
        if !crate::safecopy::copy_known((src + at) as *const u8, block.as_mut_ptr(), n) {
            block[..n].fill(0);
        }
        let mut words = block[..n].chunks_exact(8);
        for w in &mut words {
            h = (h ^ u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]])).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 29;
        }
        for &b in words.remainder() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3);
        }
        at += n;
    }
    h | 1
}

/// Per [`Event`] since the last line: copies probed, their bytes, copies whose title memory had
/// changed by the send, their bytes ([`probe`]).
static PROBED: [[AtomicU64; 4]; EVENTS] = [const { [const { AtomicU64::new(0) }; 4] }; EVENTS];

/// [`probe_on`], at a send: the copies about to go to the copy queue against title memory now.
fn probe(queued: &[Queued]) {
    if !probe_on() {
        return;
    }
    for q in queued.iter().filter(|q| q.hash != 0) {
        let c = &PROBED[usize::from(q.event).min(EVENTS - 1)];
        c[0].fetch_add(1, Ordering::Relaxed);
        c[1].fetch_add(q.len, Ordering::Relaxed);
        if hash_of(q.src, q.len as usize) != q.hash {
            c[2].fetch_add(1, Ordering::Relaxed);
            c[3].fetch_add(q.len, Ordering::Relaxed);
        }
    }
}

/// The lines of [`probe`] and of the copying thread ([`apart`]), a frame.
fn probe_line(frames: f64) {
    const NAMES: [&str; EVENTS] = [
        "a cache write-back",
        "the frame heaps' flip",
        "a transient release",
        "a transient kick",
        "a retired transient page at an enqueue",
        "the material constants",
        "the record pool",
        "a view's instance lists",
        "a write of the layer's own",
    ];
    let a = APART_TAKES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if a[1] > 0.0 {
        tracing::info!(
            "bandaid feed copying thread (LARP_FEED_COPY=apart), a frame: {:.1} copies, {:.0} KiB, {:.3} ms of its own time",
            a[1],
            a[2] / 1024.0,
            a[0] / 1e6
        );
    }
    let p: Vec<[f64; 4]> = PROBED.iter().map(|c| std::array::from_fn(|k| c[k].swap(0, Ordering::Relaxed) as f64 / frames)).collect();
    if p.iter().all(|c| c[0] == 0.0) {
        return;
    }
    let each: Vec<String> = (0..EVENTS)
        .filter(|&i| p[i][0] > 0.0)
        .map(|i| format!("{} {:.1} copies ({:.0} KiB), {:.2} changed ({:.1} KiB)", NAMES[i], p[i][0], p[i][1] / 1024.0, p[i][2], p[i][3] / 1024.0))
        .collect();
    tracing::info!(
        "bandaid feed probe (LARP_FEED_PROBE=1), a frame, copies whose title memory at the send was no longer what was taken at the announcement, by event: {}",
        each.join("; ")
    );
}

impl Feed {
    /// [`Feed::queue`] without the bytes ([`copy_unlocked`]): upload memory
    /// for `[from, to)` and its copy queued; the caller raises [`TAKING`]
    /// under the lock and takes the bytes into the memory returned with the
    /// lock let go.
    fn reserve(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<*mut u8, Want> {
        let len = (to - from) as u64;
        let Piece { buffer, offset, data, arena } = self.staging.cut_from(len, made)?;
        let event = TAKE_EVENT.get().min(EVENTS - 1) as u8;
        self.queued.push(Queued { buffer, offset, arena, at: (from - start) as u64, len, src: from, event, hash: 0, ticketed: false, inplace: false });
        queued_now(self.queued.len());
        Ok(data)
    }

    /// bandaid (`LARP_INPLACE=1`): the copies of `[from, to)` queued from title memory where it
    /// lies (`sources`, from [`crate::inplace::sources`], cover it), with no bytes taken and no upload memory:
    /// each reads a buffer placed in the section the view shows, at the copy's execution.
    fn queue_in_place(&mut self, start: usize, from: usize, to: usize, sources: &[crate::inplace::Source]) {
        // With the check: the model holds the bytes as they are now (the card reads them later, at least as new).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            take(from, model[from - start..to - start].as_mut_ptr(), to - from);
        }
        let event = TAKE_EVENT.get().min(EVENTS - 1) as u8;
        for s in sources.iter().filter(|s| s.at < to && s.at + s.len as usize > from) {
            let (lo, hi) = (from.max(s.at), to.min(s.at + s.len as usize));
            self.queued.push(Queued {
                buffer: s.buffer.clone(),
                offset: s.offset + (lo - s.at) as u64,
                arena: None,
                at: (lo - start) as u64,
                len: (hi - lo) as u64,
                src: lo,
                event,
                hash: 0,
                ticketed: false,
                inplace: true,
            });
            crate::inplace::counted_in_place((hi - lo) as u64);
        }
        queued_now(self.queued.len());
    }

    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this one section of the feed's lock. `made`: upload
    /// memory made for this range's [`Want`] with the lock let go, taken
    /// first; what of it is not used stays there for the caller to drop
    /// with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<(), Want> {
        let len = (to - from) as u64;
        let Piece { buffer, offset, data, arena } = self.staging.cut_from(len, made)?;
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `data` is mapped upload memory of `to - from` bytes,
            // apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from) };
            let event = TAKE_EVENT.get().min(EVENTS - 1) as u8;
            self.queued.push(Queued { buffer, offset, arena, at: (from - start) as u64, len, src: from, event, hash: 0, ticketed: false, inplace: false });
            queued_now(self.queued.len());
            return Ok(());
        }
        take(from, data, to - from);
        let event = TAKE_EVENT.get().min(EVENTS - 1) as u8;
        let hash = if probe_on() { hash_of(from, to - from) } else { 0 };
        self.queued.push(Queued { buffer, offset, arena, at: (from - start) as u64, len, src: from, event, hash, ticketed: false, inplace: false });
        queued_now(self.queued.len());
        Ok(())
    }
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        if let Err(want) = feed.queue(start, start, end, &mut made) {
            #[cfg(feature = "diagnostics")]
            {
                feed.model = None;
            }
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        // bandaid (`LARP_INPLACE=probe` or `1`): the sections behind the heap, opened once, with the host's answers.
        if crate::inplace::mode() != crate::inplace::Mode::Off
            && let Some(host) = crate::host::host()
        {
            crate::inplace::probe_heap(&host.device, start, end);
        }
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy.
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| feed().heap.as_ref().map(|h| h.shadow.clone())).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made.
pub(crate) fn card_buffer() -> Option<(crate::res::Res, u64, u64)> {
    let feed = feed();
    let heap = feed.heap.as_ref()?;
    Some((heap.shadow.buffer.clone(), heap.start as u64, (heap.end - heap.start) as u64))
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    let _part = crate::tparts::part(crate::tparts::HOOK_FEED);
    // bandaid: an announcement made inside a hold of the table-bind lock is timed (`larp_tracy::locks`,
    // LARP_PAR_WAITS=1; otherwise one thread-local read).
    let inside = larp_tracy::locks::in_table_hold();
    written_now(address, len, event);
    larp_tracy::locks::table_inside(inside);
}

/// [`written`], the announcement itself.
fn written_now(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    TAKE_EVENT.set(event as usize);
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let (start, stop) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    // bandaid (`LARP_FEED_PATH=tickets`): once the card buffer is made, no feed lock on the way.
    if stop != 0 && tickets_on() {
        written_ticketed(address.max(start), end.min(stop), start, event);
        return;
    }
    // bandaid (`LARP_HEAPFEED_SHARDS=<n>`): once the card buffer is made, the locks of the heap's stripes' shards,
    // not the feed's.
    if stop != 0 && shards() != 0 {
        written_sharded(address.max(start), end.min(stop), start, event);
        return;
    }
    // bandaid (`LARP_INPLACE=1`, off by default): a cache write-back's or a transient release's
    // range, if views of sections committed whole show all of it, is copied from where it lies; worked out
    // before the feed's lock (the views' lock and the host's calls), used under it.
    let mut in_place: Vec<crate::inplace::Source> = Vec::new();
    let in_place_ok = stop != 0
        && matches!(event, Event::WriteBack | Event::TransientRelease)
        && crate::inplace::on()
        && crate::inplace::sources(address.max(start), end.min(stop) - address.max(start), &mut in_place);
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<Made> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    loop {
        let mut feed = feed();
        // (`LARP_TRIM=1`: without the two clock reads that feed a debug line's figure.)
        let held = (!trim()).then(std::time::Instant::now);
        let Some(heap) = &feed.heap else {
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        // bandaid (`LARP_HEAPFEED_SHARDS`): the card buffer was made while this announcement came here: it goes to
        // the shards as every later one does (none of its copies is queued yet: the card buffer was there at its
        // first section, and this is that section).
        if shards() != 0 {
            let (start, stop) = (heap.start, heap.end);
            drop(feed);
            drop(made);
            if at < stop && end > start {
                written_sharded(at.max(start), end.min(stop), start, event);
            }
            return;
        }
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        // The range that wants upload memory, and where it begins.
        let mut wanted: Option<(Want, usize)> = None;
        // bandaid (`copy_unlocked`): the pieces queued in this section whose bytes are taken after it
        // (title address, upload memory, bytes); past four a piece is taken under the lock as before.
        let mut late = [(0usize, std::ptr::null_mut::<u8>(), 0usize); 4];
        let mut lates = 0;
        #[cfg(feature = "diagnostics")]
        let unlocked = copy_unlocked() && feed.model.is_none();
        #[cfg(not(feature = "diagnostics"))]
        let unlocked = copy_unlocked();
        // (The thread's place among the takers; with none it copies under the lock.)
        let place = if unlocked { taker() } else { None };
        let unlocked = place.is_some();
        // The number of the first copy this section queues: its first late piece is that or later.
        let first_here = feed.taken_out + feed.queued.len() as u64;
        // bandaid (`LARP_FEED_HOLD=lean`, off by default): less inside the section of the feed's lock, which
        // 70 title threads take 8,600 times a frame (in a heavy scene: 34 ms a frame inside announcements, 7 of it
        // the copies): the range taken whole with no list made where the card's own ranges do not meet it, and
        // the counts added after the lock is let go.
        let lean = hold_lean();
        let mut counted = [(usize::MAX, 0u64); 4];
        let mut add = |at: usize, n: u64| {
            if lean {
                if let Some(c) = counted.iter_mut().find(|c| c.0 == at || c.0 == usize::MAX) {
                    if c.0 == usize::MAX {
                        *c = (at, n);
                    } else {
                        c.1 += n;
                    }
                    return;
                }
            }
            count(at, n);
        };
        if from < to {
            let clear = lean && !feed.cards_own.iter().any(|&(a, b)| a < to && b > from);
            let listed = if clear { Vec::new() } else { outside(from, to, &feed.cards_own) };
            let whole = [(from, to)];
            let pieces: &[(usize, usize)] = if clear { &whole } else { &listed };
            let mut kept = 0;
            for &(a, b) in pieces {
                let did = if in_place_ok {
                    feed.queue_in_place(start, a, b, &in_place);
                    Ok(())
                } else if unlocked && lates < late.len() {
                    feed.reserve(start, a, b, &mut made).map(|data| {
                        late[lates] = (a, data, b - a);
                        lates += 1;
                    })
                } else {
                    feed.queue(start, a, b, &mut made)
                };
                match did {
                    Ok(()) => {
                        kept += b - a;
                        add(2 * event as usize, 1);
                        add(2 * event as usize + 1, (b - a) as u64);
                        // With the check: the differing runs this covers are stated.
                        #[cfg(feature = "diagnostics")]
                        if let Feed { follow, model: Some(model), .. } = &mut *feed {
                            follow.stated(a, b, event, model, start);
                        }
                    }
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused {
                    add(REFUSED, 1);
                    refused = true;
                }
                add(REFUSED + 1, (passed - kept) as u64);
            }
        }
        let mut handed = false;
        if lates != 0 {
            // Under the lock: a send that takes the lock after this waits for the bytes, or takes only
            // the copies queued before this section's ([`TAKER_FROM`], [`APART_FROM`]).
            TAKING.fetch_add(1, Ordering::AcqRel);
            // bandaid (`LARP_FEED_COPY=apart`): a released transient page's bytes are taken by the
            // feed's copying thread ([`apart_hand`]).
            handed = event == Event::TransientRelease && apart_hand(first_here, &late[..lates]);
            if !handed && let Some(place) = place {
                TAKER_FROM[place].store(first_here, Ordering::Release);
            }
        }
        drop(feed);
        for (at, n) in counted {
            if at != usize::MAX {
                count(at, n);
            }
        }
        if let Some(held) = held {
            count(HELD_US, held.elapsed().as_micros() as u64);
        }
        if lates != 0 && !handed {
            for &(src, dst, len) in &late[..lates] {
                take(src, dst, len);
            }
            if let Some(place) = place {
                TAKER_FROM[place].store(u64::MAX, Ordering::Release);
            }
            TAKING.fetch_sub(1, Ordering::AcqRel);
        }
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        let Some((want, a)) = wanted else { return };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return;
            }
        }
        at = a;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    *CARDS.write().unwrap_or_else(|e| e.into_inner()) = joined.clone();
    feed().cards_own = joined;
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static THREAD_SUBMISSION: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = THREAD_SUBMISSION.get();
        THREAD_SUBMISSION.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            THREAD_SUBMISSION.set((before, THREAD_SUBMISSION.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = THREAD_SUBMISSION.get();
        THREAD_SUBMISSION.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            THREAD_SUBMISSION.set((THREAD_SUBMISSION.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = THREAD_SUBMISSION.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    crate::overlay::feed::heap_second(
        (0..EVENTS).map(|e| c[2 * e]).sum::<u64>() as f64 / frames,
        (0..EVENTS).map(|e| c[2 * e + 1]).sum::<u64>() as f64 / 1e6 / frames,
        n(c[HELD_US]),
    );
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued], weight: u64) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(std::sync::Arc::ptr_eq(&q.buffer, &r.buffer) && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    // (`weight`: a send looked at stands for that many, `send_lean`.)
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n * weight, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// bandaid, `LARP_FEED_SEND=lean` (off by default): the send of the fed
/// heap's copies costs the submitting thread about 1 us a copy inside the title's execute, 6,800 copies
/// a frame in a heavy scene. Lean: the copies are borrowed from the queue (no `CopyUp` with its
/// references), the runs are worked out for the one destination without the map by destination, all
/// lists of a send go in one `ExecuteCommandLists` call (`Host::feed_copy_send`), and the layout
/// line's sort ([`lie`]) is made for one frame in 16. What goes to the card and in what order is the
/// same.
fn send_lean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FEED_SEND").is_ok_and(|v| v.trim() == "lean" || v.trim().starts_with("ahead") || v.trim().starts_with("prepared"));
        if on {
            tracing::info!(
                "the fed graphics heap: its sends borrow the queued copies, work the runs out for one destination and execute a \
                 send's lists in one call (LARP_FEED_SEND=lean)"
            );
        }
        on
    })
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    // (`LARP_FEED_PATH=tickets`: copies may wait in the threads' lanes; every submission looks.)
    tickets_on() || shards() != 0 || QUEUED.load(Ordering::Acquire)
}

/// The feed's own thread ([`ahead`]), to wake; `Some(None)`: asked and not there (today's path).
static AHEAD: OnceLock<Option<std::thread::Thread>> = OnceLock::new();

/// How many queued copies wake the feed's own thread before its millisecond is over ([`ahead`]).
static AHEAD_BATCH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Held from the taking of the queued copies to their lists' execution on the copy queue, by whichever
/// thread sends them ([`drain`]: the feed's own thread, and every submission): it protects the order of
/// the copies on the copy queue, which is the order they were queued in, and lets a submission know
/// that every copy taken before it is on the copy queue when it has the lock.
static DRAIN: Mutex<()> = Mutex::new(());

/// bandaid, `LARP_FEED_SEND=ahead` or `ahead:<copies>` (off by default):
/// the fed heap's copies go to the copy queue from a thread of the feed's own, `larp-feed-send`, as they
/// are queued, and not from the submitting thread inside the title's execute, which sends only what was
/// queued since that thread's last batch (the tail). The thread is woken by the first copy queued,
/// waits up to a millisecond for more or until `<copies>` (256) are there, and sends them as
/// [`send_lean`] does. Nothing orders the copy queue against lists sent earlier, so a copy may run as
/// soon as its bytes are in upload memory; what must hold is the order of the copies and that a
/// submission's queue is behind every copy queued before it: [`DRAIN`] and `Host::feed_copy_send`.
///
/// False, and today's path, where the thread could not be started or the process has fewer than four
/// processors (the thread would take time from the threads it is to relieve). The thread is not placed:
/// the system runs it where there is room.
pub(crate) fn ahead() -> bool {
    AHEAD
        .get_or_init(|| {
            let value = std::env::var("LARP_FEED_SEND").ok()?;
            let value = value.trim();
            let (rest, prepare) = match value.strip_prefix("ahead") {
                Some(rest) => (rest, false),
                None => (value.strip_prefix("prepared")?, true),
            };
            let batch = rest.strip_prefix(':').and_then(|n| n.parse::<usize>().ok()).unwrap_or(256).max(1);
            let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
            if processors < 4 {
                tracing::warn!(processors, "the fed graphics heap: no thread of its own for its sends with fewer than four processors (LARP_FEED_SEND=ahead is off)");
                return None;
            }
            AHEAD_BATCH.store(batch, Ordering::Relaxed);
            PREPARE.store(prepare, Ordering::Relaxed);
            match std::thread::Builder::new().name("larp-feed-send".into()).spawn(move || ahead_thread(batch, prepare)) {
                Ok(handle) => {
                    if prepare {
                        tracing::info!(batch, "the fed graphics heap: a thread of its own records its copies' lists ahead of the submissions, which execute them and send the tail (LARP_FEED_SEND=prepared)");
                    } else {
                        tracing::info!(batch, "the fed graphics heap: a thread of its own sends its copies ahead of the submissions, which send the tail (LARP_FEED_SEND=ahead)");
                    }
                    Some(handle.thread().clone())
                }
                Err(e) => {
                    tracing::warn!(error = %e, "the fed graphics heap: its thread could not be started (LARP_FEED_SEND=ahead is off)");
                    AHEAD_BATCH.store(usize::MAX, Ordering::Relaxed);
                    None
                }
            }
        })
        .is_some()
}

/// The feed's own thread ([`ahead`]).
fn ahead_thread(batch: usize, prepare_only: bool) {
    crate::front::critical();
    FEED_THREAD.set(true);
    let Some(host) = crate::host::host() else { return };
    loop {
        // Nothing queued: asleep until an announcement queues the first copy ([`queued_now`]; a wake
        // that came before the sleep ends it at once).
        let slept = std::time::Instant::now();
        while !QUEUED.load(Ordering::Acquire) {
            std::thread::park();
        }
        // Up to a millisecond for more, or until a batch is there.
        let since = std::time::Instant::now();
        // (`LARP_FEED_PATH=tickets`: the copies waiting are the tickets taken and not yet gathered.)
        let waiting = || {
            let queued = QUEUED_LEN.load(Ordering::Relaxed);
            if tickets_on() {
                queued + TICKET.load(Ordering::Relaxed).saturating_sub(GATHERED.load(Ordering::Relaxed)) as usize
            } else {
                queued + SHARDED.load(Ordering::Relaxed)
            }
        };
        let mut timer = false;
        while waiting() < batch {
            match std::time::Duration::from_millis(1).checked_sub(since.elapsed()) {
                Some(left) if !left.is_zero() => std::thread::park_timeout(left),
                _ => {
                    timer = true;
                    break;
                }
            }
        }
        FT[if timer { FT_TIMER } else { FT_COUNT }].fetch_add(1, Ordering::Relaxed);
        FT[FT_SLEPT_US].fetch_add(slept.elapsed().as_micros() as u64, Ordering::Relaxed);
        let held = std::time::Instant::now();
        // (Tickets: a gather moves every lane's copies onto the queue at once; the thread takes all it gathered,
        // not two batches of it, or the rest waits on the queue for the next submission's tail. In a heavy scene the
        // thread gathered 84 % of the copies and prepared about half.)
        let cap = if tickets_on() { usize::MAX } else { batch.saturating_mul(2) };
        let did = if prepare_only { prepare(host, cap) } else { drain(host, None) };
        FT[FT_WORK_US].fetch_add(held.elapsed().as_micros() as u64, Ordering::Relaxed);
        FT[if did { FT_DID } else { FT_DIDNT }].fetch_add(1, Ordering::Relaxed);
        // (Tickets: the queue's length after the take, for the wait above.)
        if !did && QUEUED.load(Ordering::Acquire) {
            // Copies are queued and the first is still being taken: aside for a moment, not asleep
            // (the copy takes microseconds to a millisecond).
            let since = std::time::Instant::now();
            while since.elapsed().as_micros() < 50 {
                std::thread::yield_now();
            }
        }
    }
}

/// [`ahead`]'s send, by the feed's own thread (`number` `None`) and by submission `number` for the
/// tail: every copy queued so far goes to the copy queue in the order queued, under [`DRAIN`]. The
/// staging pieces are taken, and upload buffers of their own retired, by the submission's number, or
/// for the feed's thread by the number `Host::feed_copy_send` gives (the first submission that begins
/// after the lists are on the copy queue); until a piece is taken its arena is not used again
/// (`Staging::taken`). False if it sent nothing.
fn drain(host: &crate::host::Host, number: Option<u64>) -> bool {
    let stood = crate::parwaits::part_begin();
    let _drain = DRAIN.lock().unwrap_or_else(|e| e.into_inner());
    crate::parwaits::part(crate::parwaits::P_FEED_DRAIN, stood, 1);
    let part = crate::parwaits::part_begin();
    let (queued, buffer) = {
        let mut feed = feed();
        gather(&mut feed, number.is_some());
        // `copy_unlocked`: a submission waits, as in [`send`], for the announcements still taking their
        // bytes (it is behind every copy queued before it). The feed's own thread does not wait with
        // the lock held: it takes the copies queued before the first whose bytes are still being
        // taken ([`TAKER_FROM`]; every place is set under this lock) and leaves the rest queued.
        let mut ready = feed.queued.len();
        if copy_unlocked() {
            larp_tracy::locks::called(larp_tracy::locks::FEED_TAKING);
            if TAKING.load(Ordering::Acquire) != 0 {
                if number.is_some() {
                    let since = std::time::Instant::now();
                    let mut turns = 0u32;
                    while TAKING.load(Ordering::Acquire) != 0 {
                        turns += 1;
                        if turns < 256 { std::hint::spin_loop() } else { std::thread::yield_now() }
                    }
                    larp_tracy::locks::stood(larp_tracy::locks::FEED_TAKING, since);
                } else {
                    let first = TAKER_FROM.iter().map(|from| from.load(Ordering::Acquire)).min().unwrap_or(u64::MAX).min(APART_FROM.load(Ordering::Acquire));
                    ready = ready.min(first.saturating_sub(feed.taken_out) as usize);
                }
            }
        }
        let queued: Vec<Queued> = if ready == feed.queued.len() {
            std::mem::take(&mut feed.queued)
        } else {
            feed.queued.drain(..ready).collect()
        };
        feed.taken_out += queued.len() as u64;
        QUEUED.store(!feed.queued.is_empty(), Ordering::Release);
        QUEUED_LEN.store(feed.queued.len(), Ordering::Relaxed);
        if let Some(number) = number {
            for q in &queued {
                taken_piece(&mut feed, q, number);
            }
        }
        (queued, feed.heap.as_ref().map(|heap| heap.shadow.buffer.clone()))
    };
    crate::parwaits::part(crate::parwaits::P_FEED_TAKE, part, queued.len() as u64);
    crate::parwaits::part_bytes(crate::parwaits::P_FEED_TAKE, queued.iter().map(|q| q.len).sum());
    if queued.is_empty() {
        return false;
    }
    probe(&queued);
    if crate::cardzones::times() && crate::frame::current() % 16 == 0 {
        let part = crate::parwaits::part_begin();
        lie(&queued, 16);
        crate::parwaits::part(crate::parwaits::P_FEED_LIE, part, 1);
    }
    // (No card buffer: nothing is queued without one; the pieces are let go all the same.)
    let sent = match &buffer {
        Some(buffer) => {
            let copies: Vec<crate::host::FeedCopy<'_>> =
                queued.iter().map(|q| crate::host::FeedCopy { from: &q.buffer, offset: q.offset, at: q.at, len: q.len }).collect();
            host.feed_copy_send(number, buffer, &copies)
        }
        None => host.feed_copy_send(number, &queued[0].buffer, &[]),
    };
    let part = crate::parwaits::part_begin();
    if number.is_none() {
        let mut feed = feed();
        for q in &queued {
            taken_piece(&mut feed, q, sent);
        }
    }
    let n = queued.len() as u64;
    retire_copies(queued, Some(sent));
    crate::parwaits::part(crate::parwaits::P_FEED_RETIRE, part, n);
    true
}

/// Whether the feed's own thread only prepares (`LARP_FEED_SEND=prepared`, [`prepare`]); set once
/// before the thread starts.
static PREPARE: AtomicBool = AtomicBool::new(false);

/// A submission is inside [`prepared_send`] and takes what is queued itself: set by it under the
/// feed's lock, read by the feed's own thread under that lock ([`prepare`]), cleared once the
/// submission has every prepared batch.
static SUBMITTING: AtomicBool = AtomicBool::new(false);

/// The feed's own thread has taken copies from the queue and not yet put their batch among the
/// prepared: set under the feed's lock ([`prepare`]), so a submission that had the lock afterwards
/// knows whether a batch ahead of its tail is still coming.
static PREPARING: AtomicBool = AtomicBool::new(false);

/// Copies taken from the queue with their lists recorded and closed ([`prepare`]).
struct Batch {
    queued: Vec<Queued>,
    lists: crate::host::FeedLists,
}

/// The batches prepared and not yet executed, in the order their copies were queued: put by the
/// feed's own thread ([`prepare`], the only one that puts), taken whole by a submission
/// ([`prepared_send`]). The lock protects that list alone; it is taken with the feed's lock held
/// (by a submission) and with no lock held (by the feed's thread), never the other way round.
static PREPARED: Mutex<Vec<Batch>> = Mutex::new(Vec::new());

/// Since the last line ([`prepared_line`]): batches prepared, their copies, their lists; sends that
/// executed prepared lists; copies of the tails; sends that waited for a batch still being
/// prepared, and the ns they waited.
static PREP: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// bandaid, `LARP_FEED_SEND=prepared` or `prepared:<copies>` (off by default): the feed's own
/// thread ([`ahead`]) does the processor work of the fed heap's sends as the copies are queued, and
/// sends nothing: it takes up to `cap` copies from the head of the queue (those whose bytes are
/// finished, as [`drain`] takes them), works out their runs, records and closes their lists
/// (`Host::feed_copy_prepare`) and puts the batch among the prepared. The submitting thread executes
/// the prepared lists where it sends today ([`prepared_send`]), so the copy queue gets the same
/// copies in the same order at the same point of the submission as with the switch off.
///
/// The cap bounds how long a submission can wait for the batch in hand. False if nothing was taken.
fn prepare(host: &crate::host::Host, cap: usize) -> bool {
    let part = crate::parwaits::part_begin();
    let (queued, buffer) = {
        let mut feed = feed();
        // (Tickets: the feed's own thread too waits for the few announcements still copying below the counter
        // (microseconds; they need no lock), so that it takes as much as a submission would.)
        gather(&mut feed, true);
        // A submission inside its send takes the queue itself (and whatever is queued behind what
        // it took is for the next send, to be prepared once it has let go).
        if SUBMITTING.load(Ordering::SeqCst) {
            FT[FT_SUBMITTING].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let Some(buffer) = feed.heap.as_ref().map(|heap| heap.shadow.buffer.clone()) else {
            return false;
        };
        let mut ready = feed.queued.len().min(cap);
        if copy_unlocked() && TAKING.load(Ordering::Acquire) != 0 {
            let first = TAKER_FROM.iter().map(|from| from.load(Ordering::Acquire)).min().unwrap_or(u64::MAX).min(APART_FROM.load(Ordering::Acquire));
            ready = ready.min(first.saturating_sub(feed.taken_out) as usize);
        }
        if ready == 0 {
            return false;
        }
        let queued: Vec<Queued> = if ready == feed.queued.len() {
            std::mem::take(&mut feed.queued)
        } else {
            feed.queued.drain(..ready).collect()
        };
        feed.taken_out += queued.len() as u64;
        QUEUED.store(!feed.queued.is_empty(), Ordering::Release);
        QUEUED_LEN.store(feed.queued.len(), Ordering::Relaxed);
        PREPARING.store(true, Ordering::SeqCst);
        (queued, buffer)
    };
    crate::parwaits::part(crate::parwaits::P_FEED_TAKE, part, queued.len() as u64);
    crate::parwaits::part_bytes(crate::parwaits::P_FEED_TAKE, queued.iter().map(|q| q.len).sum());
    if crate::cardzones::times() && crate::frame::current() % 16 == 0 {
        let part = crate::parwaits::part_begin();
        lie(&queued, 16);
        crate::parwaits::part(crate::parwaits::P_FEED_LIE, part, 1);
    }
    let lists = {
        let copies: Vec<crate::host::FeedCopy<'_>> =
            queued.iter().map(|q| crate::host::FeedCopy { from: &q.buffer, offset: q.offset, at: q.at, len: q.len }).collect();
        host.feed_copy_prepare(&buffer, &copies)
    };
    PREP[0].fetch_add(1, Ordering::Relaxed);
    PREP[1].fetch_add(lists.copies, Ordering::Relaxed);
    PREP[2].fetch_add(lists.lists(), Ordering::Relaxed);
    PREPARED.lock().unwrap_or_else(|e| e.into_inner()).push(Batch { queued, lists });
    PREPARING.store(false, Ordering::SeqCst);
    true
}

/// [`send`] under `LARP_FEED_SEND=prepared`, ahead of host submission `number`'s lists (under the
/// submission lock, one at a time): the lists the feed's own thread prepared go to the copy queue in
/// one call, in the order their copies were queued, and behind them the tail, the copies queued
/// since its last batch, as `LARP_FEED_SEND=lean` sends them.
///
/// The order: under the feed's lock this thread marks itself ([`SUBMITTING`]) and takes the queue,
/// so the feed's thread takes nothing more; a batch it took before that ([`PREPARING`]) is waited
/// for (at most one, of at most its cap of copies); then everything prepared is ahead of the tail
/// in the queue's order, and what is queued from here on waits for the next send.
fn prepared_send(host: &crate::host::Host, number: u64) {
    let part = crate::parwaits::part_begin();
    let (mut batches, tail, buffer) = {
        let mut feed = feed();
        SUBMITTING.store(true, Ordering::SeqCst);
        gather(&mut feed, true);
        if copy_unlocked() {
            larp_tracy::locks::called(larp_tracy::locks::FEED_TAKING);
            if TAKING.load(Ordering::Acquire) != 0 {
                let since = std::time::Instant::now();
                let mut turns = 0u32;
                while TAKING.load(Ordering::Acquire) != 0 {
                    turns += 1;
                    if turns < 256 { std::hint::spin_loop() } else { std::thread::yield_now() }
                }
                larp_tracy::locks::stood(larp_tracy::locks::FEED_TAKING, since);
            }
        }
        QUEUED.store(false, Ordering::Release);
        QUEUED_LEN.store(0, Ordering::Relaxed);
        let tail = std::mem::take(&mut feed.queued);
        feed.taken_out += tail.len() as u64;
        for q in &tail {
            taken_piece(&mut feed, q, number);
        }
        let batches = std::mem::take(&mut *PREPARED.lock().unwrap_or_else(|e| e.into_inner()));
        for q in batches.iter().flat_map(|batch| &batch.queued) {
            taken_piece(&mut feed, q, number);
        }
        (batches, tail, feed.heap.as_ref().map(|heap| heap.shadow.buffer.clone()))
    };
    crate::parwaits::part(crate::parwaits::P_FEED_TAKE, part, tail.len() as u64);
    crate::parwaits::part_bytes(crate::parwaits::P_FEED_TAKE, tail.iter().map(|q| q.len).sum());
    // A batch the feed's thread had in hand when this thread took the lock: ahead of the tail.
    if PREPARING.load(Ordering::SeqCst) {
        let since = std::time::Instant::now();
        let mut turns = 0u32;
        while PREPARING.load(Ordering::SeqCst) {
            turns += 1;
            if turns < 256 { std::hint::spin_loop() } else { std::thread::yield_now() }
        }
        PREP[5].fetch_add(1, Ordering::Relaxed);
        PREP[6].fetch_add(u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
    }
    let late = std::mem::take(&mut *PREPARED.lock().unwrap_or_else(|e| e.into_inner()));
    SUBMITTING.store(false, Ordering::SeqCst);
    if !late.is_empty() {
        let mut feed = feed();
        for q in late.iter().flat_map(|batch| &batch.queued) {
            taken_piece(&mut feed, q, number);
        }
        drop(feed);
        batches.extend(late);
    }
    if !batches.is_empty() {
        for batch in &batches {
            probe(&batch.queued);
        }
        PREP[3].fetch_add(1, Ordering::Relaxed);
        let (lists, queued): (Vec<crate::host::FeedLists>, Vec<Vec<Queued>>) =
            batches.into_iter().map(|batch| (batch.lists, batch.queued)).unzip();
        host.feed_copy_execute(number, lists);
        // A buffer of its own is kept until this submission has finished; an arena's piece by its
        // arena.
        let part = crate::parwaits::part_begin();
        let all: Vec<Queued> = queued.into_iter().flatten().collect();
        let n = all.len() as u64;
        retire_copies(all, None);
        crate::parwaits::part(crate::parwaits::P_FEED_RETIRE, part, n);
    }
    PREP[4].fetch_add(tail.len() as u64, Ordering::Relaxed);
    if tail.is_empty() {
        return;
    }
    probe(&tail);
    let Some(buffer) = buffer else { return };
    // bandaid (`LARP_FEED_PATH=tickets`): a long tail (with tickets the title's write-backs come right before
    // its execute, and the feed's own thread finds them gone) is recorded by several threads at once, a part each,
    // into lists executed in the parts' order: the copy queue sees the same copies in the same order.
    // (Only a really long tail: for shorter ones the threads' start and the spread cost what they save.)
    let parts = if tickets_on() && tail.len() > 2048 { (tail.len() / 1024).clamp(1, 4) } else { 1 };
    if parts > 1 {
        let chunk = tail.len().div_ceil(parts);
        /// The host and the card buffer, read by the recording threads (both are used from any thread).
        struct Shared<'a>(&'a crate::host::Host, &'a crate::res::Res);
        // SAFETY: as said above.
        unsafe impl Send for Shared<'_> {}
        unsafe impl Sync for Shared<'_> {}
        let shared = Shared(host, &buffer);
        let shared = &shared;
        let lists: Vec<crate::host::FeedLists> = std::thread::scope(|scope| {
            let handles: Vec<_> = tail
                .chunks(chunk)
                .map(|part| {
                    /// A part of the tail, for one recording thread.
                    struct Part<'a>(&'a [Queued]);
                    // SAFETY: the copies' upload buffers are free-threaded D3D12 objects, only read here.
                    unsafe impl Send for Part<'_> {}
                    let part = Part(part);
                    scope.spawn(move || {
                        let part = part;
                        let copies: Vec<crate::host::FeedCopy<'_>> = part
                            .0
                            .iter()
                            .map(|q| crate::host::FeedCopy { from: &q.buffer, offset: q.offset, at: q.at, len: q.len })
                            .collect();
                        let lists = shared.0.feed_copy_prepare(shared.1, &copies);
                        /// The recorded lists, back to the submitting thread.
                        struct Back(crate::host::FeedLists);
                        // SAFETY: closed host lists, free-threaded.
                        unsafe impl Send for Back {}
                        Back(lists)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)).0).collect()
        });
        TICKET_STATS[2].fetch_add(0, Ordering::Relaxed);
        host.feed_copy_execute(number, lists);
    } else {
        let copies: Vec<crate::host::FeedCopy<'_>> =
            tail.iter().map(|q| crate::host::FeedCopy { from: &q.buffer, offset: q.offset, at: q.at, len: q.len }).collect();
        host.feed_copy_send(Some(number), &buffer, &copies);
    }
    let part = crate::parwaits::part_begin();
    let n = tail.len() as u64;
    retire_copies(tail, None);
    crate::parwaits::part(crate::parwaits::P_FEED_RETIRE, part, n);
}

/// The line of [`prepare`] and [`prepared_send`] (LARP_PAR_WAITS=1), a frame.
fn prepared_line(frames: f64) {
    let c = PREP.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 && c[4] == 0.0 {
        return;
    }
    tracing::info!(
        "bandaid feed prepared (LARP_FEED_SEND=prepared), a frame: the feed's thread prepared {:.1} batches of {:.1} copies in {:.1} lists; {:.1} sends executed prepared lists; the sends' tails held {:.1} copies; {:.2} sends waited for a batch in the feed thread's hand, {:.3} ms",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6] / 1e6
    );
}

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send`), in the order queued, the staging
/// pieces taken by `number`. The submission's queue goes behind them where
/// its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &crate::host::Host, number: u64) {
    // bandaid (`LARP_FEED_SEND=ahead`): the tail, behind what the feed's own thread sent.
    if ahead() {
        if PREPARE.load(Ordering::Relaxed) {
            prepared_send(host, number);
        } else {
            let _ = drain(host, Some(number));
        }
        return;
    }
    // bandaid: the parts are timed (`crate::parwaits::part`, LARP_PAR_WAITS=1).
    let part = crate::parwaits::part_begin();
    let (queued, buffer) = {
        let mut feed = feed();
        gather(&mut feed, true);
        // bandaid (`copy_unlocked`): announcements still taking their bytes finish first. They hold
        // no lock and need none to finish; none can begin while this thread holds the feed's lock.
        if copy_unlocked() {
            larp_tracy::locks::called(larp_tracy::locks::FEED_TAKING);
            if TAKING.load(Ordering::Acquire) != 0 {
                let since = std::time::Instant::now();
                let mut turns = 0u32;
                while TAKING.load(Ordering::Acquire) != 0 {
                    turns += 1;
                    if turns < 256 { std::hint::spin_loop() } else { std::thread::yield_now() }
                }
                larp_tracy::locks::stood(larp_tracy::locks::FEED_TAKING, since);
            }
        }
        QUEUED.store(false, Ordering::Release);
        QUEUED_LEN.store(0, Ordering::Relaxed);
        let queued = std::mem::take(&mut feed.queued);
        feed.taken_out += queued.len() as u64;
        for q in &queued {
            taken_piece(&mut feed, q, number);
        }
        let Some(heap) = &feed.heap else { return };
        (queued, heap.shadow.buffer.clone())
    };
    crate::parwaits::part(crate::parwaits::P_FEED_TAKE, part, queued.len() as u64);
    crate::parwaits::part_bytes(crate::parwaits::P_FEED_TAKE, queued.iter().map(|q| q.len).sum());
    if queued.is_empty() {
        return;
    }
    probe(&queued);
    let lean = send_lean();
    if crate::cardzones::times() {
        let part = crate::parwaits::part_begin();
        if !lean {
            lie(&queued, 1);
        } else if crate::frame::current() % 16 == 0 {
            lie(&queued, 16);
        }
        crate::parwaits::part(crate::parwaits::P_FEED_LIE, part, 1);
    }
    if lean {
        let copies: Vec<crate::host::FeedCopy<'_>> =
            queued.iter().map(|q| crate::host::FeedCopy { from: &q.buffer, offset: q.offset, at: q.at, len: q.len }).collect();
        host.feed_copy_send(Some(number), &buffer, &copies);
        drop(copies);
        let part = crate::parwaits::part_begin();
        let n = queued.len() as u64;
        retire_copies(queued, None);
        crate::parwaits::part(crate::parwaits::P_FEED_RETIRE, part, n);
        return;
    }
    let copies: Vec<CopyUp> = queued
        .iter()
        .map(|q| CopyUp {
            class: CopyClass::Heap,
            to: buffer.clone(),
            from: q.buffer.clone(),
            offset: q.offset,
            at: q.at,
            len: q.len,
        })
        .collect();
    host.copy_send(number, &copies);
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    let part = crate::parwaits::part_begin();
    let n = queued.len() as u64;
    retire_copies(queued, None);
    drop(copies);
    crate::parwaits::part(crate::parwaits::P_FEED_RETIRE, part, n);
}

// ---------------------------------------------------------------- bandaid: LARP_FEED_PATH=tickets
//
// `LARP_FEED_PATH=tickets` (off by default; not with `LARP_FEED_COPY=apart` or `LARP_FEED_PROBE`): an announcement
// takes no feed lock once the card buffer is made. It cuts its upload memory from a staging of its own
// ([`TSTAGING`], a lock held for the cut alone, upload memory made with it let go, as today), then takes a ticket
// from one counter ([`TICKET`]), copies the title's bytes, and pushes (ticket, copy) to its thread's lane, a list
// only its thread adds to. Every reader of the feed's queue (the feed's own thread, a submission's send) first
// gathers, under the feed's lock: the entries of every lane below a cut ticket, merged in ticket order, onto the
// queue. A submission's cut is the counter as it gathers, and it waits for the announcements holding a lower ticket
// that are still copying (they hold no lock and need none: their memory was cut before their ticket); the feed's own
// thread takes only up to the lowest ticket still copying. So the copy queue sees the copies in the order their
// tickets were taken, and every submission is behind every copy announced before it, as with the lock. The card's
// own ranges are read from a copy of their list ([`CARDS`]). Pieces of `TSTAGING` are taken back by the same
// submission numbers as the feed's own ([`taken_piece`]).

static TICKET: AtomicU64 = AtomicU64::new(0);
/// The feed thread's account (`LARP_FEED_PATH=tickets`): wakes by count reached, by the timer; prepares that took
/// copies, that took none; prepares refused for a submission in its send; copies gathered by the feed thread, by a
/// submission; gathers cut below the counter; microseconds asleep, at work.
static FT: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const FT_COUNT: usize = 0;
const FT_TIMER: usize = 1;
const FT_DID: usize = 2;
const FT_DIDNT: usize = 3;
const FT_SUBMITTING: usize = 4;
const FT_BY_FEED: usize = 5;
const FT_BY_SUBMISSION: usize = 6;
const FT_CUT_SHORT: usize = 7;
const FT_SLEPT_US: usize = 8;
const FT_WORK_US: usize = 9;
thread_local! {
    static FEED_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Tickets gathered so far (for the feed's own thread: how many wait).
static GATHERED: AtomicU64 = AtomicU64::new(0);
static TSTAGING: Mutex<Staging> = Mutex::new(Staging::new("upload memory of the fed graphics heap (tickets)", uploads_made));
static CARDS: std::sync::RwLock<Vec<(usize, usize)>> = std::sync::RwLock::new(Vec::new());
/// A lane's ticket in hand: none, or about to take one.
const NO_TICKET: u64 = u64::MAX;
const TAKING_TICKET: u64 = u64::MAX - 1;

struct Lane {
    entries: Mutex<Vec<(u64, Queued)>>,
    inflight: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; an entry is moved to the feed's queue under the lane's lock.
unsafe impl Send for Lane {}
unsafe impl Sync for Lane {}

static LANES: Mutex<Vec<std::sync::Arc<Lane>>> = Mutex::new(Vec::new());
static TICKET_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

thread_local! {
    static LANE: std::cell::RefCell<Option<std::sync::Arc<Lane>>> = const { std::cell::RefCell::new(None) };
}

fn tickets_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_FEED_PATH").is_ok_and(|v| v.trim() == "tickets");
        let on = asked && apart().is_none() && !probe_on();
        if asked {
            tracing::info!(
                on,
                "fed heap: announcements take a ticket and queue in their thread's lane, no feed lock (LARP_FEED_PATH=tickets{})",
                if on { "" } else { "; not with LARP_FEED_COPY=apart or LARP_FEED_PROBE" }
            );
        }
        on
    })
}

fn tstaging() -> std::sync::MutexGuard<'static, Staging> {
    TSTAGING.lock().unwrap_or_else(|e| e.into_inner())
}

/// The piece of `q` is taken by submission `number` (from the staging it was cut from).
fn taken_piece(feed: &mut Feed, q: &Queued, number: u64) {
    if q.ticketed {
        tstaging().taken(q.arena, number);
    } else {
        feed.staging.taken(q.arena, number);
    }
}

/// [`written_now`] with tickets: `[from, to)` inside the heap that begins at `start`.
fn written_ticketed(from: usize, to: usize, start: usize, event: Event) {
    if from >= to {
        return;
    }
    let pieces: Vec<(usize, usize)> = {
        let cards = CARDS.read().unwrap_or_else(|e| e.into_inner());
        if cards.iter().any(|&(a, b)| a < to && b > from) { outside(from, to, &cards) } else { vec![(from, to)] }
    };
    if pieces.len() != 1 || pieces[0] != (from, to) {
        let kept: usize = pieces.iter().map(|p| p.1 - p.0).sum();
        if kept < to - from {
            count(REFUSED, 1);
            count(REFUSED + 1, (to - from - kept) as u64);
        }
    }
    if pieces.is_empty() {
        return;
    }
    // Upload memory first, for every piece (no ticket is held while it is made).
    let mut cut: Vec<(usize, usize, Piece)> = Vec::with_capacity(pieces.len());
    for &(a, b) in &pieces {
        let mut made: Option<Made> = None;
        loop {
            let r = tstaging().cut_from((b - a) as u64, &mut made);
            match r {
                Ok(piece) => {
                    drop(made.take());
                    cut.push((a, b, piece));
                    break;
                }
                Err(want) => {
                    drop(made.take());
                    match want.make() {
                        Some(m) => made = Some(m),
                        None => {
                            no_upload_memory();
                            // (The pieces cut so far are let go: taken by no submission, their arena's count
                            // is given back at once.)
                            let mut st = tstaging();
                            for (_, _, p) in &cut {
                                st.taken(p.arena, 0);
                            }
                            return;
                        }
                    }
                }
            }
        }
    }
    let lane = LANE.with(|l| {
        l.borrow_mut()
            .get_or_insert_with(|| {
                let lane = std::sync::Arc::new(Lane { entries: Mutex::new(Vec::new()), inflight: AtomicU64::new(NO_TICKET) });
                LANES.lock().unwrap_or_else(|e| e.into_inner()).push(lane.clone());
                lane
            })
            .clone()
    });
    lane.inflight.store(TAKING_TICKET, Ordering::SeqCst);
    let ticket = TICKET.fetch_add(1, Ordering::SeqCst);
    lane.inflight.store(ticket, Ordering::SeqCst);
    let ev = event as u8;
    let mut queued: Vec<(u64, Queued)> = Vec::with_capacity(cut.len());
    for (a, b, piece) in cut {
        let Piece { buffer, offset, data, arena } = piece;
        take(a, data, b - a);
        count(2 * event as usize, 1);
        count(2 * event as usize + 1, (b - a) as u64);
        queued.push((
            ticket,
            Queued { buffer, offset, arena, at: (a - start) as u64, len: (b - a) as u64, src: a, event: ev, hash: 0, ticketed: true, inplace: false },
        ));
    }
    lane.entries.lock().unwrap_or_else(|e| e.into_inner()).extend(queued);
    lane.inflight.store(NO_TICKET, Ordering::SeqCst);
    TICKET_STATS[0].fetch_add(1, Ordering::Relaxed);
    if !QUEUED.load(Ordering::Acquire) {
        QUEUED.store(true, Ordering::Release);
        if let Some(Some(thread)) = AHEAD.get() {
            thread.unpark();
        }
    } else if (ticket + 1) % AHEAD_BATCH.load(Ordering::Relaxed).max(1) as u64 == 0
        && let Some(Some(thread)) = AHEAD.get()
    {
        // (A batch's worth since: as the old path wakes it at the batch's length.)
        thread.unpark();
    }
}

/// Under the feed's lock, before its queue is read: the lanes' entries below the cut, in ticket order, onto the
/// queue. `wait`: the cut is every ticket taken so far, and the announcements still copying below it are waited
/// for (a submission); else the cut is the lowest ticket still copying (the feed's own thread).
fn gather(feed: &mut Feed, wait: bool) {
    let n = shards();
    if n != 0 {
        // (The feed's own thread never waits here: it takes what is finished.)
        gather_shards(feed, wait && !FEED_THREAD.get(), n);
        return;
    }
    if !tickets_on() {
        return;
    }
    let lanes: Vec<std::sync::Arc<Lane>> = LANES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let next = TICKET.load(Ordering::SeqCst);
    let mut cut = next;
    let since = std::time::Instant::now();
    let mut waited = false;
    for lane in &lanes {
        loop {
            let v = lane.inflight.load(Ordering::SeqCst);
            if v == TAKING_TICKET || (wait && v < next) {
                // About to hold a ticket (maybe below `next`), or copying under one below the cut: a moment.
                waited = true;
                std::hint::spin_loop();
                if since.elapsed().as_micros() > 50 {
                    std::thread::yield_now();
                }
                continue;
            }
            if v != NO_TICKET {
                cut = cut.min(v);
            }
            break;
        }
    }
    if waited {
        TICKET_STATS[2].fetch_add(1, Ordering::Relaxed);
        TICKET_STATS[3].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    let mut got: Vec<(u64, Queued)> = Vec::new();
    for lane in &lanes {
        let mut entries = lane.entries.lock().unwrap_or_else(|e| e.into_inner());
        // (A lane's entries are in its tickets' order.)
        let n = entries.partition_point(|e| e.0 < cut);
        if n != 0 {
            got.extend(entries.drain(..n));
        }
    }
    if got.is_empty() {
        return;
    }
    got.sort_by_key(|e| e.0);
    TICKET_STATS[1].fetch_add(got.len() as u64, Ordering::Relaxed);
    FT[if FEED_THREAD.get() { FT_BY_FEED } else { FT_BY_SUBMISSION }].fetch_add(got.len() as u64, Ordering::Relaxed);
    if cut < next {
        FT[FT_CUT_SHORT].fetch_add(1, Ordering::Relaxed);
    }
    // (Tickets gathered: one per announcement; an announcement's pieces share one.)
    let mut tickets = 0u64;
    let mut last = u64::MAX;
    for e in &got {
        if e.0 != last {
            tickets += 1;
            last = e.0;
        }
    }
    GATHERED.fetch_add(tickets, Ordering::Relaxed);
    feed.queued.extend(got.into_iter().map(|e| e.1));
    QUEUED_LEN.store(feed.queued.len(), Ordering::Relaxed);
}

/// The tickets' line (with the feed's), over `frames`.
pub(crate) fn tickets_line(frames: f64) {
    shards_line(frames);
    if !tickets_on() || frames <= 0.0 {
        return;
    }
    let s: Vec<f64> = TICKET_STATS.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64).collect();
    tracing::info!(
        "bandaid feed tickets (LARP_FEED_PATH=tickets), a frame: {:.0} announcements, {:.0} copies gathered; gathers that \
         waited for announcements still copying {:.2}, {:.3} ms",
        s[0] / frames,
        s[1] / frames,
        s[2] / frames,
        s[3] / 1000.0 / frames
    );
    let f: Vec<f64> = FT.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "bandaid feed thread (tickets), a frame: wakes by count {:.1}, by the 1 ms timer {:.1}; prepares that took copies          {:.1}, took none {:.1}, refused for a submission in its send {:.1}; copies gathered by the feed thread {:.0}, by          submissions {:.0}; gathers cut below the counter {:.1}; ms asleep {:.2}, at work {:.2}",
        f[FT_COUNT], f[FT_TIMER], f[FT_DID], f[FT_DIDNT], f[FT_SUBMITTING], f[FT_BY_FEED], f[FT_BY_SUBMISSION], f[FT_CUT_SHORT],
        f[FT_SLEPT_US] / 1000.0, f[FT_WORK_US] / 1000.0
    );
}

// ---------------------------------------------------------------- bandaid: LARP_HEAPFEED_SHARDS
//
// `LARP_HEAPFEED_SHARDS=<n>` (2 to 16; off by default; after larp-dilih 1.2.4's switch of the same name, written
// here): once the card buffer is made, an announcement takes no feed lock. The heap is cut into stripes of 64 KiB
// of its own offsets, and stripe `k` belongs to shard `k % n`, each a queue under a lock of its own ([`Shard`]). An
// announcement's ranges are cut at the stripes' edges; for each piece it cuts its upload memory from the tickets'
// staging ([`TSTAGING`], a lock held for the cut alone, memory made with it let go), then, under its shard's lock,
// takes the piece's place in the shard's queue and lets the lock go, and takes the title's bytes after (as
// `LARP_FEED_COPY=unlocked` does under the feed's lock). Ranges the views of `LARP_INPLACE=1` show whole are queued
// in place, as on the feed's own path. Why: the title's job threads stood 19 ms a frame (39 at most) on the feed's
// one lock in a heavy scene, 2,100 of its 6,900 takes a frame finding it held.
//
// What keeps it right. (1) Every copy of a byte is in the same shard, in the order its place was taken there, and
// its bytes are read after its place was taken: of two copies of the same bytes the later holds bytes at least as
// new, as on the feed's path. Copies in different shards touch different bytes, so their order between shards does
// not matter. (2) Every reader of the feed's queue gathers first ([`gather`], under the feed's lock): each shard's
// copies onto the queue, in the shard's order. A submission waits there, under the shard's lock, for that shard's
// announcements still taking their bytes (no new one can begin; they need no lock to finish): it is behind every
// copy announced before it, as with the feed's lock. The feed's own thread never waits there: of a shard it takes
// the copies before the first whose bytes are still being taken ([`Shard::from`]), which leaves the shards' other
// copies free to go (not the tickets' cut at the lowest ticket in hand of any thread). The card's own ranges are
// read from their copy ([`CARDS`]). Not with `LARP_FEED_PATH=tickets`, `LARP_FEED_COPY=apart`, `LARP_FEED_PROBE`
// or the check (`LARP_HEAP_CHECK=1`).

/// The most shards.
const MAX_SHARDS: usize = 16;
/// A stripe of the heap: 1 << this many bytes of its offsets.
const STRIPE_BITS: u32 = 16;

/// A shard's queue and the count of copies taken out of it ([`gather_shards`]): copy `i` of `queued` is the
/// `taken_out + i`-th the shard ever queued.
struct ShardQueue {
    queued: Vec<Queued>,
    taken_out: u64,
}

/// A shard, on lines of its own.
#[repr(align(128))]
struct Shard {
    queue: Mutex<ShardQueue>,
    /// Announcements that took places in this shard whose bytes they are still taking: raised under the shard's
    /// lock, lowered with none.
    taking: std::sync::atomic::AtomicU32,
    /// Per announcing thread ([`taker`]): the number (as [`ShardQueue::taken_out`] counts) of the copy in this
    /// shard whose bytes it is taking, `u64::MAX` when none. Set under the shard's lock, back with none.
    from: [AtomicU64; TAKERS],
}

// SAFETY: D3D12 objects are free-threaded; a queued copy is moved out under the shard's lock.
unsafe impl Send for Shard {}
unsafe impl Sync for Shard {}

static SHARDS: [Shard; MAX_SHARDS] = [const {
    Shard {
        queue: Mutex::new(ShardQueue { queued: Vec::new(), taken_out: 0 }),
        taking: std::sync::atomic::AtomicU32::new(0),
        from: [const { AtomicU64::new(u64::MAX) }; TAKERS],
    }
}; MAX_SHARDS];

/// Copies in the shards, not yet gathered (for the feed's own thread: how many wait).
static SHARDED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Since the last line: announcements, pieces queued, of them in place; copies gathered by the feed's own thread,
/// by submissions; gathers by a submission that waited for a shard's announcements still copying, and their
/// microseconds; shard locks found held, and their microseconds stood.
static SHARD_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// `LARP_HEAPFEED_SHARDS`: the number of shards, 0 when off; read once.
fn shards() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let Ok(v) = std::env::var("LARP_HEAPFEED_SHARDS") else { return 0 };
        let asked = v.trim().parse::<usize>().unwrap_or(0);
        if asked < 2 {
            return 0;
        }
        let n = asked.min(MAX_SHARDS);
        #[cfg(feature = "diagnostics")]
        let check = check_on();
        #[cfg(not(feature = "diagnostics"))]
        let check = false;
        let on = !tickets_on() && apart().is_none() && !probe_on() && !check;
        tracing::info!(
            on,
            shards = n,
            "fed heap: announcements queue under the locks of the heap's 64 KiB stripes' shards, no feed lock \
             (LARP_HEAPFEED_SHARDS{})",
            if on { "" } else { "; not with LARP_FEED_PATH=tickets, LARP_FEED_COPY=apart, LARP_FEED_PROBE or the check" }
        );
        if on { n } else { 0 }
    })
}

/// A shard's lock, counted when found held.
fn shard_lock(shard: &Shard) -> std::sync::MutexGuard<'_, ShardQueue> {
    if let Ok(q) = shard.queue.try_lock() {
        return q;
    }
    let since = std::time::Instant::now();
    let q = shard.queue.lock().unwrap_or_else(|e| e.into_inner());
    SHARD_STATS[7].fetch_add(1, Ordering::Relaxed);
    SHARD_STATS[8].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    q
}

/// Copies were queued in a shard, `waiting` in the shards now (counted under the shard's lock, so a gather never
/// takes more than were counted): the feed's own thread is woken at the first and when a batch is there.
fn sharded_now(waiting: usize) {
    if !QUEUED.load(Ordering::Acquire) {
        QUEUED.store(true, Ordering::Release);
        if let Some(Some(thread)) = AHEAD.get() {
            thread.unpark();
        }
    } else if waiting.is_multiple_of(AHEAD_BATCH.load(Ordering::Relaxed).max(1))
        && let Some(Some(thread)) = AHEAD.get()
    {
        thread.unpark();
    }
}

/// [`written_now`] with shards: `[from, to)` inside the heap that begins at `start`.
fn written_sharded(from: usize, to: usize, start: usize, event: Event) {
    if from >= to {
        return;
    }
    let n = shards();
    SHARD_STATS[0].fetch_add(1, Ordering::Relaxed);
    // `LARP_INPLACE=1`: worked out before any lock, as on the feed's path.
    let mut in_place: Vec<crate::inplace::Source> = Vec::new();
    let in_place_ok = matches!(event, Event::WriteBack | Event::TransientRelease)
        && crate::inplace::on()
        && crate::inplace::sources(from, to - from, &mut in_place);
    let pieces: Vec<(usize, usize)> = {
        let cards = CARDS.read().unwrap_or_else(|e| e.into_inner());
        if cards.iter().any(|&(a, b)| a < to && b > from) { outside(from, to, &cards) } else { vec![(from, to)] }
    };
    let kept: usize = pieces.iter().map(|p| p.1 - p.0).sum();
    if kept < to - from {
        count(REFUSED, 1);
        count(REFUSED + 1, (to - from - kept) as u64);
    }
    let place = taker();
    let ev = event as u8;
    for (a, b) in pieces {
        let mut x = a;
        while x < b {
            let offset = x - start;
            let y = b.min(start + (((offset >> STRIPE_BITS) + 1) << STRIPE_BITS));
            let shard = &SHARDS[(offset >> STRIPE_BITS) % n];
            if in_place_ok {
                let mut q = shard_lock(shard);
                let mut k = 0;
                for src in in_place.iter().filter(|src| src.at < y && src.at + src.len as usize > x) {
                    let (lo, hi) = (x.max(src.at), y.min(src.at + src.len as usize));
                    q.queued.push(Queued {
                        buffer: src.buffer.clone(),
                        offset: src.offset + (lo - src.at) as u64,
                        arena: None,
                        at: (lo - start) as u64,
                        len: (hi - lo) as u64,
                        src: lo,
                        event: ev,
                        hash: 0,
                        ticketed: false,
                        inplace: true,
                    });
                    crate::inplace::counted_in_place((hi - lo) as u64);
                    k += 1;
                }
                let waiting = SHARDED.fetch_add(k as usize, Ordering::AcqRel) + k as usize;
                drop(q);
                if k != 0 {
                    sharded_now(waiting);
                }
                SHARD_STATS[1].fetch_add(k, Ordering::Relaxed);
                SHARD_STATS[2].fetch_add(k, Ordering::Relaxed);
            } else if !sharded_copy(shard, place, x, y, start, ev) {
                return;
            }
            count(2 * event as usize, 1);
            count(2 * event as usize + 1, (y - x) as u64);
            x = y;
        }
    }
}

/// One piece `[a, b)` of the heap that begins at `start`, inside one stripe: upload memory cut for it, its place
/// taken in `shard`, and its bytes taken (after the shard's lock is let go, with a place among the takers). False
/// if no upload memory could be had (said once; the rest of the announcement does not go up).
fn sharded_copy(shard: &Shard, place: Option<usize>, a: usize, b: usize, start: usize, event: u8) -> bool {
    let mut made: Option<Made> = None;
    let piece = loop {
        let r = tstaging().cut_from((b - a) as u64, &mut made);
        match r {
            Ok(piece) => {
                drop(made.take());
                break piece;
            }
            Err(want) => {
                drop(made.take());
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        no_upload_memory();
                        return false;
                    }
                }
            }
        }
    };
    let Piece { buffer, offset, data, arena } = piece;
    let queued = Queued { buffer, offset, arena, at: (a - start) as u64, len: (b - a) as u64, src: a, event, hash: 0, ticketed: true, inplace: false };
    let mut q = shard_lock(shard);
    match place {
        Some(place) => {
            let number = q.taken_out + q.queued.len() as u64;
            shard.from[place].store(number, Ordering::Release);
            shard.taking.fetch_add(1, Ordering::AcqRel);
            q.queued.push(queued);
            let waiting = SHARDED.fetch_add(1, Ordering::AcqRel) + 1;
            drop(q);
            take(a, data, b - a);
            shard.from[place].store(u64::MAX, Ordering::Release);
            shard.taking.fetch_sub(1, Ordering::AcqRel);
            sharded_now(waiting);
        }
        None => {
            // (Past the takers' places: the bytes taken under the shard's lock.)
            take(a, data, b - a);
            q.queued.push(queued);
            let waiting = SHARDED.fetch_add(1, Ordering::AcqRel) + 1;
            drop(q);
            sharded_now(waiting);
        }
    }
    SHARD_STATS[1].fetch_add(1, Ordering::Relaxed);
    true
}

/// Under the feed's lock, before its queue is read: each shard's copies onto the queue, in the shard's order.
/// `wait` (a submission): all of them, after the shard's announcements still taking their bytes have them; else
/// (the feed's own thread) those before the first whose bytes are still being taken.
fn gather_shards(feed: &mut Feed, wait: bool, n: usize) {
    let mut got = 0usize;
    for shard in &SHARDS[..n] {
        let mut q = shard_lock(shard);
        if q.queued.is_empty() {
            continue;
        }
        let ready = if shard.taking.load(Ordering::Acquire) == 0 {
            q.queued.len()
        } else if wait {
            let since = std::time::Instant::now();
            let mut turns = 0u32;
            while shard.taking.load(Ordering::Acquire) != 0 {
                turns += 1;
                if turns < 256 { std::hint::spin_loop() } else { std::thread::yield_now() }
            }
            SHARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            SHARD_STATS[6].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            q.queued.len()
        } else {
            let first = shard.from.iter().map(|f| f.load(Ordering::Acquire)).min().unwrap_or(u64::MAX);
            q.queued.len().min(first.saturating_sub(q.taken_out) as usize)
        };
        if ready == 0 {
            continue;
        }
        q.taken_out += ready as u64;
        if ready == q.queued.len() {
            feed.queued.append(&mut q.queued);
        } else {
            feed.queued.extend(q.queued.drain(..ready));
        }
        got += ready;
    }
    if got == 0 {
        return;
    }
    SHARDED.fetch_sub(got, Ordering::AcqRel);
    SHARD_STATS[if FEED_THREAD.get() { 3 } else { 4 }].fetch_add(got as u64, Ordering::Relaxed);
    QUEUED_LEN.store(feed.queued.len(), Ordering::Relaxed);
}

/// The shards' line (with the feed's, LARP_PAR_WAITS=1), over `frames`.
fn shards_line(frames: f64) {
    if shards() == 0 || frames <= 0.0 {
        return;
    }
    let s: Vec<f64> = SHARD_STATS.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "bandaid feed shards (LARP_HEAPFEED_SHARDS={}), a frame: {:.0} announcements, {:.0} pieces queued ({:.0} in \
         place); copies gathered by the feed's thread {:.0}, by submissions {:.0}; submissions' gathers that waited \
         for copies still being taken {:.2}, {:.3} ms; shard locks found held {:.1}, {:.3} ms stood",
        shards(),
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        s[6] / 1000.0,
        s[7],
        s[8] / 1000.0
    );
}
