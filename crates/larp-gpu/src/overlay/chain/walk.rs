//! The frame chain panel: the events of [`super`] walked back from each
//! present to the one before (the frame's critical path), made anew four
//! times a second (`super::super::panels`).
//!
//! The walk, per frame: from the present's call on the thread that makes
//! it, back in time. On a thread that ran, the link lasts back to where it
//! last ended a wait. That wait is then explained by what ended it:
//! - a signal of the object it ended on (`SetEvent`, `ReleaseSemaphore`,
//!   `ReleaseMutex`, a condition variable's wake, a slim lock let go while
//!   it was waited for, `WakeByAddress`) made by another thread while it
//!   waited, the latest such: the time from the signal to the wait's end is
//!   a link of the waiting thread ("woken by"), and the walk goes on on the
//!   signalling thread from the signal;
//! - a critical section: the walk goes on on the thread that held it when
//!   the wait began, from the wait's end (when it let go is not recorded);
//! - an event the layer set because a fence reached its value, or a
//!   `Sleep(0)` poll during which a fence took a value: the card; the wait
//!   is a link ("waiting for the card") and the walk goes on before it on
//!   the same thread;
//! - `Sleep(n)`, the frame events' waits (the display's pacing): time; a
//!   link, and the walk goes on before it;
//! - anything else (a time-out, an object signalled by no recorded call:
//!   the driver's, the system's, a runtime mutex): "not attributed", a link
//!   with its time, and the walk goes on before it.
//!
//! The walk stops at the present before. Its links are contiguous, so the
//! frame's time is the sum of what each added. A link that ran is named by
//! the layer's call it was mostly in (`ExecuteCommandLists`, the present,
//! ...) or "running" (the title's code, and the layer's that is not timed
//! as a call: table fills, draws and the like).
//!
//! The card: its graphics queue's lists as they landed (the card's
//! timestamps, `crate::cardzones::tap::recent`), put on the performance
//! counter by a pair of readings of the two clocks taken at each refresh.
//! The card "waited" where nothing of ours was queued on that queue: from
//! the end of a list to the sending of the next submission (time when a
//! submission was sent and not begun, or between the lists of one, is not
//! counted as waiting for a thread).
//!
//! Frames are those whose present came between 1.3 and 0.3 seconds ago
//! (the card's lists land after they ran); the one shown is the latest of
//! those nearest their median length, the per-thread figures are over all
//! of them.

use std::collections::{HashMap, VecDeque};

use super::super::panels::{Extras, keys};
use super::super::{Band, Look, Panel, Row, Span, Tone};
use super::{Ev, kind, signal_kind as sk, wait_kind as wk};

const COLUMNS: u16 = 60;
/// Events kept, in seconds before the newest.
const KEEP_S: f64 = 2.5;
/// Frames walked: those whose present came this long ago or more...
const SETTLE_S: f64 = 0.3;
/// ...and less than this.
const SPAN_S: f64 = 1.3;
/// Two `Sleep(0)`s from one place this close are one poll.
const SPIN_GAP_US: u64 = 100;
/// A wait shorter than this (microseconds) that no signal ended did not
/// block: it is not counted as not attributed.
static SHORT_US: u64 = 50;

/// The most links one walk takes.
const MOST_LINKS: usize = 600;

/// `crate::framewaits::Call` numbers.
const EXECUTE: u8 = 0;
const PRESENT: u8 = 3;
const EVENT_POLL: u8 = 4;
const EVENT_WAIT: u8 = 5;
const CALL_NAMES: [&str; 6] =
    ["ExecuteCommandLists", "a queue's Signal", "a queue's Wait", "the present", "frame event poll", "frame event wait"];

/// A wait of a thread's, as the walk reads it.
#[derive(Clone, Debug)]
struct Wait {
    t0: u64,
    t1: u64,
    what: WaitWhat,
    obj: u64,
    extra: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitWhat {
    /// On an object a signal ends ([`wk`]).
    Object(u8),
    Section,
    RuntimeMutex,
    /// `Sleep(ms)` at place `obj`.
    Sleep(u32),
    /// A `Sleep(0)` poll at place `obj`.
    Spin,
    FrameEvent,
}

#[derive(Clone, Copy, Debug)]
struct Signal {
    t: u64,
    tid: u32,
    sub: u8,
    /// The layer set it for a fence (the card).
    card: bool,
}

/// A link of a chain.
#[derive(Clone, Debug)]
struct Link {
    tid: u32,
    doing: String,
    /// Waiting (not running).
    wait: bool,
    /// Not attributed.
    unknown: bool,
    a: u64,
    b: u64,
    /// The whole stretch the link is part of (a thread's run, a wait).
    took: u64,
    /// Ticks the card waited between submissions during the link.
    card_idle: u64,
}

/// One frame walked.
struct Frame {
    p0: u64,
    p1: u64,
    links: Vec<Link>,
    /// The walk from the frame's first `ExecuteCommandLists` back: its
    /// thread, when, and the links.
    first_submit: Option<(u32, u64, Vec<Link>)>,
}

#[derive(Default)]
struct Analysis {
    frames: usize,
    median_ms: f64,
    shown: Option<Frame>,
    /// Per thread over the frames walked: ticks on the chain, ticks the card
    /// waited during its links, links.
    threads: Vec<(u32, u64, u64)>,
    /// Ticks not walked (a walk cut at [`MOST_LINKS`]), over all frames.
    events: usize,
}

#[derive(Default)]
pub(in super::super) struct Model {
    read: HashMap<u32, u64>,
    events: HashMap<u32, VecDeque<Ev>>,
    names: HashMap<u32, String>,
    page: usize,
    /// What the panel shows under its bar: 0 the links the card waited
    /// during (default), 1 the whole chain in time order, 2 the walk to the
    /// frame's first submission.
    view: u8,
    analysis: Analysis,
    /// The graphics queue's clock against the counter: (card, counter,
    /// card ticks a second).
    calibration: Option<(u64, u64, u64)>,
    /// When the panel's figures were last logged (in 4-second steps).
    logged: u64,
}

fn qpf() -> f64 {
    super::frequency() as f64
}

fn ms(ticks: u64) -> f64 {
    ticks as f64 * 1e3 / qpf()
}

fn fmt_ms(v: f64) -> String {
    let v = v + 0.0;
    if v >= 99.95 { format!("{v:.0}") } else if v >= 9.995 { format!("{v:.1}") } else { format!("{v:.2}") }
}

/// The overlap of [a, b) with the intervals `idle` (sorted, apart).
fn overlap(idle: &[(u64, u64)], a: u64, b: u64) -> u64 {
    let from = idle.partition_point(|i| i.1 <= a);
    idle[from..].iter().take_while(|i| i.0 < b).map(|i| i.1.min(b).saturating_sub(i.0.max(a))).sum()
}

/// A thread's name from the system (its description), if it has one.
fn thread_name(tid: u32) -> String {
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
    use windows_sys::Win32::System::Threading::{GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION};
    // SAFETY: plain queries of a thread of ours; the handle and the text
    // are let go here.
    unsafe {
        let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
        if h.is_null() {
            return String::new();
        }
        let mut text = std::ptr::null_mut();
        let mut out = String::new();
        if GetThreadDescription(h, &mut text) >= 0 && !text.is_null() {
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            out = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
            LocalFree(text.cast());
        }
        CloseHandle(h);
        out
    }
}

impl Model {
    pub(in super::super) fn key(&mut self, action: u32) {
        if action & keys::PREVIOUS != 0 {
            self.page = self.page.saturating_sub(1);
        }
        if action & keys::NEXT != 0 {
            self.page += 1;
        }
        if action & keys::LOWER != 0 {
            self.view = (self.view + 1) % 3;
            self.page = 0;
        }
    }

    /// Reads the new events and walks the frames. `host`: the host exists.
    pub(in super::super) fn sample(&mut self, host: bool) {
        for ring in super::rings() {
            let from = self.read.get(&ring.tid).copied().unwrap_or(0);
            let (evs, next) = ring.since(from);
            self.read.insert(ring.tid, next);
            if !evs.is_empty() {
                self.events.entry(ring.tid).or_default().extend(evs);
            }
        }
        let now = super::now();
        let keep = (KEEP_S * qpf()) as u64;
        for evs in self.events.values_mut() {
            while evs.front().is_some_and(|e| e.t0 + keep < now) {
                evs.pop_front();
            }
        }
        if host && let Some(h) = crate::host::host() {
            self.calibration = h.gpu_calibration();
        }
        for &tid in self.events.keys() {
            self.names.entry(tid).or_insert_with(|| thread_name(tid));
        }
        self.analysis = self.analyse(now);
        let a = &self.analysis;
        if let Some(f) = &a.shown
            && f.p1 / (4 * super::frequency()) != self.logged
        {
            self.logged = f.p1 / (4 * super::frequency());
            let added: u64 = f.links.iter().map(|l| l.b - l.a).sum();
            let card: u64 = f.links.iter().map(|l| l.card_idle).sum();
            let unknown: u64 = f.links.iter().filter(|l| l.unknown).map(|l| l.b - l.a).sum();
            tracing::info!(
                "chain panel: {} frames walked, median {:.2} ms; the one shown {:.2} ms in {} links, added {:.2} ms, not attributed {:.2} ms, card waiting between submissions {:.2} ms (all walked frames: {:.2} ms a frame, on the chain {:.2}); {} events kept; panels' thread {:.1} ms a second",
                a.frames,
                a.median_ms,
                ms(f.p1 - f.p0),
                f.links.len(),
                ms(added),
                ms(unknown),
                ms(card),
                ms(a.threads.iter().map(|t| t.2).sum()) / a.frames.max(1) as f64,
                ms(a.threads.iter().map(|t| t.1).sum()) / a.frames.max(1) as f64,
                a.events,
                super::super::panels::thread_ms_a_second()
            );
        }
    }

    /// Whether `tid` is one of the layer's own threads (named `larp...`).
    fn layer_thread(&self, tid: u32) -> bool {
        self.names.get(&tid).is_some_and(|n| n.starts_with("larp"))
    }

    /// The card waiting for the title: its graphics queue's stretches from
    /// the end of one list to the start of the next where that next is the
    /// first of another submission, on the counter's clock, sorted. That is
    /// larp's own "between lists: a submission not yet sent" plus "sent
    /// and not begun" (`crate::cardzones`); the time between the lists of
    /// one submission is not counted.
    fn card_idle(&self) -> Vec<(u64, u64)> {
        let Some((card, counter, hz)) = self.calibration else { return Vec::new() };
        let to = |t: u64| -> u64 {
            let d = (t as i128 - card as i128) * super::frequency() as i128 / hz.max(1) as i128;
            (counter as i128 + d).max(0) as u64
        };
        let mut lists = crate::cardzones::tap::recent();
        lists.sort_by_key(|l| l[0]);
        let mut idle = Vec::new();
        let (mut reach, mut submission) = (0u64, 0u64);
        for [start, end, sub, _sent] in lists {
            if reach != 0 && start > reach && !(sub != 0 && sub == submission) {
                idle.push((to(reach), to(start)));
            }
            if end >= reach {
                (reach, submission) = (end, sub);
            }
        }
        idle
    }

    fn analyse(&self, now: u64) -> Analysis {
        // Per thread: its waits (by their end), its calls; signals by object.
        let mut waits: HashMap<u32, Vec<Wait>> = HashMap::new();
        let mut calls: HashMap<u32, Vec<(u64, u64, u8)>> = HashMap::new();
        let mut signals: HashMap<u64, Vec<Signal>> = HashMap::new();
        let mut fences: Vec<u64> = Vec::new();
        let mut presents: Vec<(u64, u32)> = Vec::new();
        let mut submits: Vec<(u64, u32)> = Vec::new();
        let spin_gap = SPIN_GAP_US * super::frequency() / 1_000_000;
        let mut count = 0;
        for (&tid, evs) in &self.events {
            let ws = waits.entry(tid).or_default();
            let layer = self.layer_thread(tid);
            for e in evs {
                count += 1;
                let t1 = e.t0 + u64::from(e.dur);
                match e.kind {
                    kind::WAIT => ws.push(Wait {
                        t0: e.t0,
                        t1,
                        what: match e.sub {
                            wk::SECTION => WaitWhat::Section,
                            wk::RUNTIME_MUTEX => WaitWhat::RuntimeMutex,
                            s => WaitWhat::Object(s),
                        },
                        obj: e.obj,
                        extra: e.extra,
                    }),
                    kind::SLEEP if e.extra == 0 => {
                        // One poll: Sleep(0)s from one place close together.
                        if let Some(last) = ws.last_mut()
                            && last.what == WaitWhat::Spin
                            && last.obj == e.obj
                            && e.t0 <= last.t1 + spin_gap
                        {
                            last.t1 = t1;
                        } else {
                            ws.push(Wait { t0: e.t0, t1, what: WaitWhat::Spin, obj: e.obj, extra: 0 });
                        }
                    }
                    kind::SLEEP => ws.push(Wait { t0: e.t0, t1, what: WaitWhat::Sleep(e.extra), obj: e.obj, extra: 0 }),
                    kind::SIGNAL => signals.entry(e.obj).or_default().push(Signal { t: e.t0, tid, sub: e.sub, card: false }),
                    kind::CARD_SET => signals.entry(e.obj).or_default().push(Signal { t: e.t0, tid, sub: 0, card: layer }),
                    kind::FENCE if layer => fences.push(e.t0),
                    kind::CALL => {
                        match e.sub {
                            PRESENT => presents.push((e.t0, tid)),
                            EXECUTE => submits.push((e.t0, tid)),
                            EVENT_WAIT | EVENT_POLL => {
                                ws.push(Wait { t0: e.t0, t1, what: WaitWhat::FrameEvent, obj: 0, extra: 0 });
                                continue;
                            }
                            _ => {}
                        }
                        calls.entry(tid).or_default().push((e.t0, t1, e.sub));
                    }
                    _ => {}
                }
            }
        }
        for ws in waits.values_mut() {
            ws.sort_by_key(|w| w.t1);
        }
        for s in signals.values_mut() {
            s.sort_by_key(|s| s.t);
        }
        for c in calls.values_mut() {
            c.sort_by_key(|c| c.0);
        }
        fences.sort_unstable();
        presents.sort_unstable();
        submits.sort_unstable();
        let idle = self.card_idle();
        let f = qpf();
        let (settle, span) = ((SETTLE_S * f) as u64, (SPAN_S * f) as u64);
        let frames: Vec<(u64, u64, u32)> = presents
            .windows(2)
            .filter(|w| w[1].0 + settle <= now && w[0].0 + span >= now && w[0].1 == w[1].1)
            .map(|w| (w[0].0, w[1].0, w[1].1))
            .collect();
        let mut out = Analysis { frames: frames.len(), events: count, ..Default::default() };
        if frames.is_empty() {
            return out;
        }
        let walker = Walker { waits: &waits, calls: &calls, signals: &signals, fences: &fences, idle: &idle };
        let mut lengths: Vec<u64> = frames.iter().map(|f| f.1 - f.0).collect();
        lengths.sort_unstable();
        let median = lengths[lengths.len() / 2];
        out.median_ms = ms(median);
        let mut per: HashMap<u32, (u64, u64)> = HashMap::new();
        let mut pick: Option<(u64, usize)> = None;
        let mut walked: Vec<Vec<Link>> = Vec::new();
        for (i, &(p0, p1, tid)) in frames.iter().enumerate() {
            let links = walker.walk(tid, p1, p0);
            for l in &links {
                let e = per.entry(l.tid).or_default();
                e.0 += l.b - l.a;
                e.1 += l.card_idle;
            }
            let off = (p1 - p0).abs_diff(median);
            if pick.is_none_or(|(best, _)| off <= best) {
                pick = Some((off, i));
            }
            walked.push(links);
        }
        let (_, i) = pick.expect("frames is not empty");
        let (p0, p1, _) = frames[i];
        let first_submit = submits.iter().find(|s| s.0 > p0 && s.0 < p1).map(|&(t, tid)| (tid, t, walker.walk(tid, t, p0)));
        out.shown = Some(Frame { p0, p1, links: std::mem::take(&mut walked[i]), first_submit });
        let mut threads: Vec<(u32, u64, u64)> = per.into_iter().map(|(tid, (on, card))| (tid, on, card)).collect();
        threads.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)));
        out.threads = threads;
        out
    }

    /// What a thread is called on the panel: its role where the layer knows
    /// it (the thread that presents; the recording threads, numbered by
    /// their ids; the one that waits for frame events), the layer's threads
    /// by their names, else its id.
    fn roles(&self) -> HashMap<u32, String> {
        let tallies = super::super::feed::snapshot();
        let mut recording: Vec<u32> =
            tallies.iter().filter(|(_, t)| t.draws > 0 || t.lists > 0).map(|(tid, _)| *tid).collect();
        recording.sort_unstable();
        let mut roles = HashMap::new();
        for (tid, t) in &tallies {
            let role = if t.calls[PRESENT as usize][0] > 0 {
                Some("submit".to_owned())
            } else if let Some(n) = recording.iter().position(|r| r == tid) {
                Some(format!("recording {n}"))
            } else if t.calls[EVENT_WAIT as usize][0] + t.calls[EVENT_POLL as usize][0] > 0 {
                Some("frame events".to_owned())
            } else if t.calls[EXECUTE as usize][0] > 0 {
                Some("submits".to_owned())
            } else {
                None
            };
            if let Some(role) = role {
                roles.insert(*tid, role);
            }
        }
        for (tid, name) in &self.names {
            if !name.is_empty() && !roles.contains_key(tid) {
                roles.insert(*tid, name.clone());
            }
        }
        roles
    }

    pub(in super::super) fn panel(&mut self, room: u32, look: &Look) -> (Panel, Extras) {
        let mut extras = Extras::default();
        let mut rows = vec![Row {
            band: Band::Head,
            spans: vec![span(0, "CHAIN", Tone::Heading), right("frame chain, F6", Tone::Dim)],
        }];
        if !super::installed() {
            rows.push(line("waits", "not recorded: start with LARP_FRAME_CHAIN=1", Tone::Fixed));
            return (Panel { columns: COLUMNS, rows }, extras);
        }
        let a = &self.analysis;
        let Some(frame) = &a.shown else {
            rows.push(line("frames walked", format!("none yet ({} events kept)", a.events), Tone::Dim));
            return (Panel { columns: COLUMNS, rows }, extras);
        };
        let roles = self.roles();
        let name = |tid: u32| roles.get(&tid).cloned().unwrap_or_else(|| format!("thread {tid}"));
        // Colours: by thread, in the order they first come on the chain.
        let mut order: Vec<u32> = Vec::new();
        for l in &frame.links {
            if !order.contains(&l.tid) {
                order.push(l.tid);
            }
        }
        let colour = |tid: u32| PALETTE[order.iter().position(|&t| t == tid).unwrap_or(0) % PALETTE.len()];
        let dim = |c: [u8; 3]| c.map(|v| (u16::from(v) * 5 / 10) as u8);
        let frame_ticks = frame.p1 - frame.p0;
        let frame_ms = ms(frame_ticks);
        rows.push(line(
            "frame shown",
            format!("{} ms  {:.0} fps", fmt_ms(frame_ms), 1000.0 / frame_ms.max(0.001)),
            Tone::Value,
        ));
        rows.push(line(
            "the one nearest the median of",
            format!("{} frames, {} ms", a.frames, fmt_ms(a.median_ms)),
            Tone::Dim,
        ));
        // The bar: the links in time order in their threads' colours (waits
        // darker), the card's waits between submissions hatched.
        let share = |t: u64| ((t as f64 / frame_ticks.max(1) as f64) * 65535.0).round().clamp(0.0, 65535.0) as u16;
        let bar_row = rows.len();
        rows.push(Row {
            band: Band::Meter {
                parts: frame
                    .links
                    .iter()
                    .map(|l| (share(l.b - l.a), if l.wait { dim(colour(l.tid)) } else { colour(l.tid) }))
                    .collect(),
                mark: None,
                thick: 10,
            },
            spans: Vec::new(),
        });
        for &(i0, i1) in &self.card_idle() {
            let (a0, b0) = (i0.max(frame.p0), i1.min(frame.p1));
            if a0 < b0 {
                extras.hatches.push((bar_row, share(a0 - frame.p0), share(b0 - frame.p0)));
            }
        }
        let card_idle_total: u64 = frame.links.iter().map(|l| l.card_idle).sum();
        rows.push(plain(vec![
            span(0, "hatched: the card waited (between submissions)", Tone::Dim),
            right(format!("{} ms", fmt_ms(ms(card_idle_total))), Tone::Rgb(WARN)),
        ]));
        // The links the card waited during, one row per stretch of
        // one thread (its wake and its run together), heaviest first.
        struct Stretch {
            tid: u32,
            doing: String,
            a: u64,
            b: u64,
            card: u64,
        }
        let mut stretches: Vec<Stretch> = Vec::new();
        let mut i = 0;
        while i < frame.links.len() {
            let tid = frame.links[i].tid;
            let mut j = i;
            while j < frame.links.len() && frame.links[j].tid == tid {
                j += 1;
            }
            let group = &frame.links[i..j];
            let main = group.iter().max_by_key(|l| l.b - l.a).expect("a group has a link");
            let woken = group.iter().find(|l| l.doing.starts_with("woken: "));
            let doing = match woken {
                Some(w) if !main.wait => {
                    let by = stretches.last().map_or_else(|| "?".to_owned(), |s| name(s.tid));
                    format!("{}, woken by {by} ({})", main.doing, w.doing.trim_start_matches("woken: "))
                }
                _ => main.doing.clone(),
            };
            stretches.push(Stretch {
                tid,
                doing,
                a: group[0].a,
                b: group[group.len() - 1].b,
                card: group.iter().map(|l| l.card_idle).sum(),
            });
            i = j;
        }
        let mut waited: Vec<&Stretch> = stretches.iter().filter(|s| s.card > 0).collect();
        waited.sort_by(|x, y| y.card.cmp(&x.card));
        let others: Vec<&Stretch> = stretches.iter().filter(|s| s.card == 0).collect();
        // The one the card waited for most, first thing under the header.
        if let Some(w) = waited.first() {
            rows.push(plain(vec![
                span(0, cut(&format!("card waits most for: {} {}", name(w.tid), w.doing), 50), Tone::Rgb(WARN)),
                right(format!("{} ms", fmt_ms(ms(w.card))), Tone::Rgb(WARN)),
            ]));
        }
        rows.push(rule());
        let n_frames = a.frames.max(1) as f64;
        // Each thread's figures over the second's frames.
        let per_thread = |out: &mut Vec<Row>| {
            out.push(plain(vec![
                span(0, format!("per thread, over {} frames", a.frames), Tone::Dim),
                right_at(46, "on chain", Tone::Dim),
                right(" card waited", Tone::Dim),
            ]));
            let shown_threads = 8;
            for &(tid, on, card) in a.threads.iter().take(shown_threads) {
                out.push(plain(vec![
                    span(0, cut(&name(tid), 30), if card > 0 { Tone::Rgb(WARN) } else { Tone::Text }),
                    right_at(46, format!("{} ms", fmt_ms(ms(on) / n_frames)), Tone::Value),
                    right(format!("{} ms", fmt_ms(ms(card) / n_frames)), if card > 0 { Tone::Rgb(WARN) } else { Tone::Dim }),
                ]));
            }
            if a.threads.len() > shown_threads {
                let rest = &a.threads[shown_threads..];
                out.push(plain(vec![
                    span(0, format!("{} other threads", rest.len()), Tone::Dim),
                    right_at(46, format!("{} ms", fmt_ms(ms(rest.iter().map(|t| t.1).sum()) / n_frames)), Tone::Dim),
                    right(format!("{} ms", fmt_ms(ms(rest.iter().map(|t| t.2).sum()) / n_frames)), Tone::Dim),
                ]));
            }
        };
        let keys_row = |view: u8| {
            plain(vec![span(
                0,
                match view {
                    0 => "End: full chain in time order (then first submission)",
                    1 => "Ins/Del: page   End: first submission (then card view)",
                    _ => "End: back to the card view",
                },
                Tone::Dim,
            )])
        };
        match self.view {
            0 => {
                rows.push(plain(vec![
                    span(0, "the card waited while:", Tone::Dim),
                    right_at(47, "at", Tone::Dim),
                    right_at(53, "took", Tone::Dim),
                    right(" card", Tone::Dim),
                ]));
                const MOST: usize = 12;
                for st in waited.iter().take(MOST) {
                    rows.push(plain(vec![
                        span(0, cut(&name(st.tid), 14), Tone::Rgb(colour(st.tid))),
                        span(15, cut(&st.doing, 26), Tone::Rgb(WARN)),
                        right_at(47, format!("+{}", fmt_ms(ms(st.a - frame.p0))), Tone::Dim),
                        right_at(53, fmt_ms(ms(st.b - st.a)), Tone::Text),
                        right(fmt_ms(ms(st.card)), Tone::Rgb(WARN)),
                    ]));
                }
                if waited.len() > MOST {
                    let rest = &waited[MOST..];
                    rows.push(plain(vec![
                        span(0, format!("{} more links", rest.len()), Tone::Dim),
                        right_at(53, fmt_ms(ms(rest.iter().map(|s| s.b - s.a).sum())), Tone::Dim),
                        right(fmt_ms(ms(rest.iter().map(|s| s.card).sum())), Tone::Rgb(WARN)),
                    ]));
                }
                let card_rows: u64 = waited.iter().map(|s| s.card).sum();
                rows.push(plain(vec![
                    span(0, "sum of the card rows (the header's)", Tone::Dim),
                    right_at(53, format!("({})", fmt_ms(ms(card_idle_total))), Tone::Dim),
                    right(fmt_ms(ms(card_rows)), Tone::Rgb(WARN)),
                ]));
                let other_ticks: u64 = others.iter().map(|s| s.b - s.a).sum();
                let waited_ticks: u64 = waited.iter().map(|s| s.b - s.a).sum();
                rows.push(plain(vec![
                    span(0, format!("{} links while the card had work", others.len()), Tone::Dim),
                    right_at(53, fmt_ms(ms(other_ticks)), Tone::Text),
                    right("-", Tone::Dim),
                ]));
                rows.push(plain(vec![
                    span(0, "frame = card rows' links + the rest", Tone::Dim),
                    right(
                        format!(
                            "{} = {} + {}",
                            fmt_ms(frame_ms),
                            fmt_ms(ms(waited_ticks)),
                            fmt_ms(ms(other_ticks + frame_ticks.saturating_sub(waited_ticks + other_ticks)))
                        ),
                        Tone::Value,
                    ),
                ]));
                rows.push(rule());
                per_thread(&mut rows);
                rows.push(keys_row(0));
            }
            2 => {
                let mut lower = Vec::new();
                match &frame.first_submit {
                    Some((tid, t, links)) => {
                        lower.push(plain(vec![
                            span(0, cut(&format!("first ExecuteCommandLists: {}", name(*tid)), 48), Tone::Text),
                            right(format!("+{} ms", fmt_ms(ms(t - frame.p0))), Tone::Value),
                        ]));
                        lower.push(plain(vec![span(0, "reached by, latest first:", Tone::Dim)]));
                        for l in links.iter().rev().take(16) {
                            lower.push(plain(vec![
                                span(0, cut(&name(l.tid), 14), Tone::Rgb(colour(l.tid))),
                                span(15, cut(&l.doing, 26), if l.unknown { Tone::Fixed } else { Tone::Text }),
                                right_at(49, format!("+{}", fmt_ms(ms(l.a - frame.p0))), Tone::Dim),
                                right_at(55, fmt_ms(ms(l.b - l.a)), Tone::Value),
                                right(fmt_ms(ms(l.card_idle)), Tone::Rgb(WARN)),
                            ]));
                        }
                        if links.len() > 16 {
                            let rest: u64 = links.iter().rev().skip(16).map(|l| l.b - l.a).sum();
                            lower.push(plain(vec![
                                span(0, format!("{} earlier links", links.len() - 16), Tone::Dim),
                                right_at(55, fmt_ms(ms(rest)), Tone::Dim),
                            ]));
                        }
                    }
                    None => lower.push(line("first ExecuteCommandLists", "none in the frame", Tone::Dim)),
                }
                rows.extend(lower);
                rows.push(keys_row(2));
            }
            _ => {
                rows.push(plain(vec![span(0, "keeps the card waiting:", Tone::Rgb(WARN))]));
                for st in waited.iter().take(5) {
                    rows.push(plain(vec![
                        span(0, cut(&name(st.tid), 14), Tone::Rgb(colour(st.tid))),
                        span(15, cut(&st.doing, 26), Tone::Rgb(WARN)),
                        right_at(47, format!("+{}", fmt_ms(ms(st.a - frame.p0))), Tone::Dim),
                        right_at(53, fmt_ms(ms(st.b - st.a)), Tone::Text),
                        right(fmt_ms(ms(st.card)), Tone::Rgb(WARN)),
                    ]));
                }
                if waited.len() > 5 {
                    let rest = &waited[5..];
                    rows.push(plain(vec![
                        span(0, format!("{} more links", rest.len()), Tone::Dim),
                        right(fmt_ms(ms(rest.iter().map(|s| s.card).sum())), Tone::Rgb(WARN)),
                    ]));
                }
                rows.push(rule());
                rows.push(plain(vec![
                    span(0, "thread", Tone::Dim),
                    span(15, "doing", Tone::Dim),
                    right_at(43, "at", Tone::Dim),
                    right_at(49, "took", Tone::Dim),
                    right_at(55, "added", Tone::Dim),
                    right(" card", Tone::Dim),
                ]));
                let mut tail = Vec::new();
                let added: u64 = frame.links.iter().map(|l| l.b - l.a).sum();
                tail.push(plain(vec![
                    span(0, "sum of added", Tone::Dim),
                    right_at(55, fmt_ms(ms(added)), Tone::Value),
                    right(fmt_ms(ms(card_idle_total)), Tone::Rgb(WARN)),
                ]));
                if frame_ticks > added {
                    tail.push(plain(vec![
                        span(0, "not walked (walk cut short)", Tone::Fixed),
                        right_at(55, fmt_ms(ms(frame_ticks - added)), Tone::Fixed),
                    ]));
                }
                tail.push(keys_row(1));
                let used = super::super::size(
                    &Panel { columns: COLUMNS, rows: rows.iter().chain(&tail).cloned().collect() },
                    look,
                )
                .1;
                let room_rows = (room.saturating_sub(used) / look.row).saturating_sub(2).max(4) as usize;
                let n = frame.links.len();
                let pages = n.div_ceil(room_rows).max(1);
                self.page = self.page.min(pages - 1);
                let (from, to) = (self.page * room_rows, (self.page * room_rows + room_rows).min(n));
                let before: u64 = frame.links[..from].iter().map(|l| l.b - l.a).sum();
                let after: u64 = frame.links[to..].iter().map(|l| l.b - l.a).sum();
                rows.push(plain(vec![
                    span(0, format!("page {} of {pages}: {from} links before", self.page + 1), Tone::Dim),
                    right_at(55, fmt_ms(ms(before)), Tone::Dim),
                ]));
                for l in &frame.links[from..to] {
                    let doing_tone = if l.card_idle > 0 {
                        Tone::Rgb(WARN)
                    } else if l.unknown {
                        Tone::Fixed
                    } else if l.wait {
                        Tone::Dim
                    } else {
                        Tone::Text
                    };
                    rows.push(plain(vec![
                        span(0, cut(&name(l.tid), 14), Tone::Rgb(colour(l.tid))),
                        span(15, cut(&l.doing, 22), doing_tone),
                        right_at(43, format!("+{}", fmt_ms(ms(l.a - frame.p0))), Tone::Dim),
                        right_at(49, fmt_ms(ms(l.took)), Tone::Text),
                        right_at(55, fmt_ms(ms(l.b - l.a)), Tone::Value),
                        right(
                            if l.card_idle > 0 { fmt_ms(ms(l.card_idle)) } else { "-".into() },
                            if l.card_idle > 0 { Tone::Rgb(WARN) } else { Tone::Dim },
                        ),
                    ]));
                }
                rows.push(plain(vec![
                    span(0, format!("{} links after", n - to), Tone::Dim),
                    right_at(55, fmt_ms(ms(after)), Tone::Dim),
                ]));
                rows.extend(tail);
            }
        }
        (Panel { columns: COLUMNS, rows }, extras)
    }
}

/// The card waiting, in the panel.
const WARN: [u8; 3] = [255, 112, 92];

const PALETTE: [[u8; 3]; 10] = [
    [86, 156, 255],
    [255, 146, 72],
    [96, 206, 124],
    [236, 206, 76],
    [184, 124, 255],
    [80, 214, 214],
    [244, 124, 206],
    [168, 196, 92],
    [204, 164, 126],
    [164, 164, 196],
];

/// What a walk reads.
struct Walker<'a> {
    waits: &'a HashMap<u32, Vec<Wait>>,
    calls: &'a HashMap<u32, Vec<(u64, u64, u8)>>,
    signals: &'a HashMap<u64, Vec<Signal>>,
    fences: &'a [u64],
    idle: &'a [(u64, u64)],
}

fn signal_name(sub: u8) -> &'static str {
    match sub {
        sk::SET_EVENT => "SetEvent",
        sk::RELEASE_SEMAPHORE => "ReleaseSemaphore",
        sk::RELEASE_MUTEX => "ReleaseMutex",
        sk::WAKE => "WakeConditionVariable",
        sk::WAKE_ALL => "WakeAllConditionVariable",
        sk::RELEASE_SLIM_LOCK => "slim lock let go",
        sk::WAKE_ADDRESS => "WakeByAddress",
        _ => "signal",
    }
}

fn wait_name(w: &Wait) -> String {
    match w.what {
        WaitWhat::Object(wk::OBJECT) => "wait on object".into(),
        WaitWhat::Object(wk::CONDITION) => "condition variable".into(),
        WaitWhat::Object(wk::SLIM_LOCK) => "slim lock".into(),
        WaitWhat::Object(wk::ADDRESS) => "WaitOnAddress".into(),
        WaitWhat::Object(_) => "wait".into(),
        WaitWhat::Section => "critical section".into(),
        WaitWhat::RuntimeMutex => "runtime mutex".into(),
        WaitWhat::Sleep(ms) => format!("Sleep({ms}) +{:x}", w.obj.saturating_sub(1)),
        WaitWhat::Spin => format!("Sleep(0) poll +{:x}", w.obj.saturating_sub(1)),
        WaitWhat::FrameEvent => "frame event (pacing)".into(),
    }
}

impl Walker<'_> {
    /// What a stretch `a`..`b` that thread `tid` ran is named: the layer's
    /// call it was mostly in, else "running".
    fn running(&self, tid: u32, a: u64, b: u64) -> String {
        let Some(calls) = self.calls.get(&tid) else { return "running".into() };
        let mut inside = [0u64; 6];
        let from = calls.partition_point(|c| c.1 <= a);
        for c in calls[from..].iter().take_while(|c| c.0 < b) {
            inside[usize::from(c.2).min(5)] += c.1.min(b).saturating_sub(c.0.max(a));
        }
        let (i, most) = inside.iter().enumerate().max_by_key(|x| x.1).map(|(i, v)| (i, *v)).unwrap_or((0, 0));
        if most * 2 > b - a { format!("in {}", CALL_NAMES[i]) } else { "running".into() }
    }

    /// A link of thread `tid` waiting in `w` from `a` to `b`.
    fn waiting(&self, tid: u32, w: &Wait, a: u64, b: u64, doing: String, unknown: bool) -> Link {
        Link { tid, doing, wait: true, unknown, a, b, took: w.t1 - w.t0, card_idle: overlap(self.idle, a, b) }
    }

    /// The chain from `t` on thread `tid` back to `stop`, in time order.
    fn walk(&self, mut tid: u32, mut t: u64, stop: u64) -> Vec<Link> {
        #[allow(non_snake_case)]
        let SHORT = SHORT_US * super::frequency() / 1_000_000;
        let mut links: Vec<Link> = Vec::new();
        let none: Vec<Wait> = Vec::new();
        fn push(links: &mut Vec<Link>, l: Link) {
            if l.b > l.a {
                links.push(l);
            }
        }
        let mut steps = 0;
        while t > stop && links.len() < MOST_LINKS && steps < 4 * MOST_LINKS {
            steps += 1;
            let ws = self.waits.get(&tid).unwrap_or(&none);
            let at = ws.partition_point(|w| w.t1 <= t);
            // A thread reached in a wait (the holder of a section, which let
            // go of it before): the wait up to here is its link.
            if let Some(w) = ws.get(at).filter(|w| w.t0 < t) {
                let a = w.t0.max(stop);
                push(&mut links, self.waiting(tid, w, a, t, format!("{} (after letting go)", wait_name(w)), false));
                t = a;
                continue;
            }
            let last = at.checked_sub(1).map(|i| &ws[i]);
            let run_from = last.map_or(stop, |w| w.t1.max(stop));
            // The run's whole length: from the wait's end to the next wait.
            let run_end = ws.get(at).map_or(t, |w| w.t0.max(t));
            push(&mut links, Link {
                tid,
                doing: self.running(tid, run_from, t),
                wait: false,
                unknown: false,
                a: run_from,
                b: t,
                took: run_end - last.map_or(run_from, |w| w.t1),
                card_idle: overlap(self.idle, run_from, t),
            });
            let Some(w) = last.filter(|w| w.t1 > stop) else { break };
            t = w.t1;
            let begin = w.t0.max(stop);
            match w.what {
                WaitWhat::Object(_) if w.obj != 0 => {
                    let signal = self.signals.get(&w.obj).and_then(|s| {
                        let end = s.partition_point(|s| s.t <= w.t1);
                        s[..end].iter().rev().take_while(|s| s.t >= w.t0).find(|s| s.tid != tid)
                    });
                    match signal {
                        Some(s) if s.card => {
                            push(&mut links, self.waiting(tid, w, begin, t, "waiting for the card (fence event)".into(), false))
                        }
                        Some(s) => {
                            let from = s.t.max(stop);
                            push(&mut links, self.waiting(tid, w, from, t, format!("woken: {}", signal_name(s.sub)), false));
                            (tid, t) = (s.tid, from);
                            continue;
                        }
                        // A wait that ended at once did not wait for anyone.
                        None if w.t1 - w.t0 < SHORT => push(&mut links, self.waiting(tid, w, begin, t, format!("{}, at once", wait_name(w)), false)),
                        None => push(&mut links, self.waiting(tid, w, begin, t, format!("{}: not attributed", wait_name(w)), true)),
                    }
                }
                WaitWhat::Section if w.extra != 0 && w.extra != tid => {
                    // Its holder let go of it by the wait's end.
                    tid = w.extra;
                    continue;
                }
                WaitWhat::Spin => {
                    let fence = self.fences.partition_point(|&f| f < w.t0) < self.fences.partition_point(|&f| f <= w.t1);
                    let (doing, unknown) = if fence {
                        (format!("{}: the card (fence)", wait_name(w)), false)
                    } else {
                        (format!("{}: not attributed", wait_name(w)), true)
                    };
                    push(&mut links, self.waiting(tid, w, begin, t, doing, unknown));
                }
                WaitWhat::Sleep(_) | WaitWhat::FrameEvent => push(&mut links, self.waiting(tid, w, begin, t, wait_name(w), false)),
                _ => push(&mut links, self.waiting(tid, w, begin, t, format!("{}: not attributed", wait_name(w)), true)),
            }
            t = begin;
        }
        links.reverse();
        // Links of one thread doing one thing, one after the other: one.
        let mut merged: Vec<Link> = Vec::new();
        for l in links {
            match merged.last_mut() {
                Some(m) if m.tid == l.tid && m.doing == l.doing && m.b == l.a => {
                    m.b = l.b;
                    m.card_idle += l.card_idle;
                    m.took = m.took.max(l.took);
                }
                _ => merged.push(l),
            }
        }
        merged
    }
}

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span { column, text: text.into(), tone }
}

fn right_at(end: u16, text: impl Into<String>, tone: Tone) -> Span {
    let text = text.into();
    span(end.saturating_sub(text.chars().count() as u16), text, tone)
}

fn right(text: impl Into<String>, tone: Tone) -> Span {
    right_at(COLUMNS, text, tone)
}

fn plain(spans: Vec<Span>) -> Row {
    Row { band: Band::Plain, spans }
}

fn line(label: &str, value: impl Into<String>, tone: Tone) -> Row {
    plain(vec![span(0, label, Tone::Dim), right(value, tone)])
}

fn rule() -> Row {
    Row { band: Band::Rule, spans: Vec::new() }
}

fn cut(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        text.to_owned()
    } else {
        let mut t: String = text.chars().take(width.saturating_sub(1)).collect();
        t.push('~');
        t
    }
}
