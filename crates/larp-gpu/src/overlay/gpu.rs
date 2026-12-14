//! The GPU panel (F7, `LARP_GPU_PANEL=1`), in the output's top right
//! corner: where the card's time goes, over the last second, made anew
//! four times a second (`super::panels`).
//!
//! From the card's timestamps by what ran (`crate::cardzones`, switched on
//! while the panel shows; its sums as the panel takes them,
//! `crate::cardzones::tap`), top to bottom:
//! 1. the frame (presents, `crate::queue::presented`), the graphics
//!    queue's work and idle, and one bar of the frame: its work by kind
//!    (draws, compute, the starts of the title's lists, each of the layer's
//!    own jobs) and its idle by cause (the parts of the time between lists),
//!    with a row in its colour for each part;
//! 2. totals: draws (ms, pipelines, draws a frame, `crate::draw::drawn`),
//!    compute (ms, programs, dispatches a frame, `crate::draw::dispatched`),
//!    the layer's jobs, the starts of lists, the queues;
//! 3. every kind of work, by ms a frame, a page at a time (Page Up, Page
//!    Down): all of them, the draws by the program of their last stage, or
//!    the compute programs (Home switches);
//! 4. the threads that feed the card: each recording thread's draws and
//!    lists, the submitting threads' `ExecuteCommandLists` and presents
//!    (`super::feed`'s tallies), and the frame line's preparing and waits.

use std::collections::{HashMap, VecDeque};
use std::time::Instant;

use super::feed::{self, TallySnap, figure};
use super::panels::keys;
use super::{Band, Look, Panel, Row, Span, Tone};
use crate::cardzones::tap::{self, GAPS, Ticks};

/// The panel's width in characters.
const COLUMNS: u16 = 64;
/// Samples kept: the last second's four stretches between them.
const SAMPLES: usize = 5;

/// What is read at each refresh.
struct Sample {
    at: Instant,
    presents: u64,
    draws: u64,
    dispatches: u64,
    tallies: HashMap<u32, TallySnap>,
    /// The card's sums landed since the sample before (none before the
    /// queues' clocks are known).
    take: Option<tap::Take>,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    #[default]
    All,
    ByProgram,
    Compute,
}

#[derive(Default)]
pub(super) struct Model {
    samples: VecDeque<Sample>,
    /// The host queues' clocks, ticks a second.
    hz: Option<[u64; 2]>,
    mode: Mode,
    page: usize,
    /// When the panel's figures were last logged.
    logged: u64,
}

/// What a kind of work is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Draw,
    Compute,
    Start,
    Layer,
    Other,
}

fn class(name: &str) -> Class {
    if name.starts_with("draws: ") || name == "draws" {
        Class::Draw
    } else if name.starts_with("layer: ") {
        Class::Layer
    } else if name == crate::cardzones::START {
        Class::Start
    } else if name == "dispatches" || name.starts_with("compute ") || name.contains("[compute ") {
        Class::Compute
    } else {
        Class::Other
    }
}

/// A row of the list: what it shows as, its stage, its queue, ms and
/// stretches a frame, the longest stretch in ms.
struct Entry {
    name: String,
    stage: String,
    ms: f64,
    runs: f64,
    longest: f64,
}

const DRAWS: [u8; 3] = [86, 156, 255];
const COMPUTE: [u8; 3] = [255, 146, 72];
const STARTS: [u8; 3] = [140, 232, 176];
const OTHER: [u8; 3] = [136, 140, 150];
const LAYER: [[u8; 3]; 8] = [
    [184, 124, 255],
    [255, 98, 124],
    [80, 214, 214],
    [236, 206, 76],
    [244, 124, 206],
    [168, 196, 92],
    [204, 164, 126],
    [164, 164, 196],
];
/// The idle parts' colours, in [`GAPS`]' order: muted, as the card is.
const IDLE: [[u8; 3]; GAPS.len()] = [
    [92, 104, 136],
    [124, 98, 146],
    [150, 132, 72],
    [72, 132, 132],
    [140, 84, 84],
    [112, 112, 112],
    [84, 124, 92],
    [84, 92, 110],
];
const UNCOVERED: [u8; 3] = [60, 64, 74];

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span { column, text: text.into(), tone }
}

/// A span ending at column `end` (exclusive).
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

fn meter(parts: Vec<(u16, [u8; 3])>, thick: u8) -> Row {
    Row { band: Band::Meter { parts, mark: None, thick }, spans: Vec::new() }
}

/// Milliseconds as the panel gives them.
fn ms(v: f64) -> String {
    let v = v.max(0.0);
    if v >= 99.95 {
        format!("{v:.0}")
    } else if v >= 9.995 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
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

/// A draw kind's programs ("vertex <id> + pixel <id>"): what it shows as
/// (the last stage's program, then the first's) and its stages ("vs+ps").
fn draw_shown(name: &str) -> (String, String) {
    let programs: Vec<(&str, String)> =
        name.trim_start_matches("draws: ").split(" + ").map(super::names::program).collect();
    let stages: Vec<&str> = programs.iter().map(|p| p.0).filter(|s| !s.is_empty()).collect();
    let text = match programs.as_slice() {
        [] => "draws".to_owned(),
        [only] => super::names::shown(&only.1),
        [first, .., last] => {
            let first = match super::names::name(&first.1) {
                Some(n) => n.to_owned(),
                None => first.1.chars().take(8).collect(),
            };
            format!("{} / {first}", super::names::shown(&last.1))
        }
    };
    (text, stages.join("+"))
}

/// What a kind shows as in the list, and its stage column.
fn shown(name: &str) -> (String, String) {
    match class(name) {
        Class::Draw => draw_shown(name),
        Class::Compute => {
            let (stage, id) = super::names::program(name);
            (super::names::shown(&id), if stage.is_empty() { "cs".into() } else { stage.into() })
        }
        Class::Layer => (name.trim_start_matches("layer: ").to_owned(), "layer".into()),
        Class::Start => ("list starts: clears, copies, barriers".into(), "title".into()),
        Class::Other => (name.to_owned(), "".into()),
    }
}

impl Model {
    pub(super) fn key(&mut self, action: u32) {
        if action & keys::PAGE_UP != 0 {
            self.page = self.page.saturating_sub(1);
        }
        if action & keys::PAGE_DOWN != 0 {
            self.page += 1;
        }
        if action & keys::MODE != 0 {
            self.mode = match self.mode {
                Mode::All => Mode::ByProgram,
                Mode::ByProgram => Mode::Compute,
                Mode::Compute => Mode::All,
            };
            self.page = 0;
        }
    }

    /// Reads what the panel shows. `host`: the host exists (a present was
    /// recorded), so its queues' clocks can be read.
    pub(super) fn sample(&mut self, now: Instant, host: bool) {
        if self.hz.is_none()
            && host
            && let Some(h) = crate::host::host()
            && let (Some(g), Some(c)) = (h.gpu_clock(), h.gpu_clock())
        {
            self.hz = Some([g.1.max(1), c.1.max(1)]);
        }
        let take = self.hz.map(tap::take);
        self.samples.push_back(Sample {
            at: now,
            presents: crate::queue::presented(),
            draws: crate::draw::drawn(),
            dispatches: crate::draw::dispatched(),
            tallies: feed::snapshot(),
            take,
        });
        while self.samples.len() > SAMPLES {
            self.samples.pop_front();
        }
    }

    pub(super) fn panel(&mut self, room: u32, look: &Look) -> Panel {
        let mut rows = vec![Row {
            band: Band::Head,
            spans: vec![span(0, "GPU", Tone::Heading), right("last 1 s, made 4x a second", Tone::Dim)],
        }];
        let (Some(first), Some(last)) = (self.samples.front(), self.samples.back()) else {
            rows.push(line("collecting", "-", Tone::Dim));
            return Panel { columns: COLUMNS, rows };
        };
        let frames = last.presents.saturating_sub(first.presents);
        let wall = last.at.duration_since(first.at).as_secs_f64() * 1e3;
        if frames == 0 || self.samples.len() < 2 {
            rows.push(line("frame", "no frames presented", Tone::Dim));
            return Panel { columns: COLUMNS, rows };
        }
        let n = frames as f64;
        let frame_ms = wall / n;
        let card_on = feed::gate() & feed::CARD != 0;
        // The card's sums over the window, by queue and kind.
        let mut kinds: HashMap<(usize, String), Ticks> = HashMap::new();
        let mut gaps = [[Ticks::default(); GAPS.len()]; 2];
        let mut read_backs = [Ticks::default(); 2];
        let mut full = 0u64;
        let mut taken = 0;
        for s in self.samples.iter().skip(1) {
            let Some(take) = &s.take else { continue };
            taken += 1;
            full += take.full;
            for (q, queue) in take.queues.iter().enumerate() {
                for (name, t) in &queue.kinds {
                    kinds.entry((q, name.clone())).or_default().add(*t);
                }
                for (g, t) in gaps[q].iter_mut().zip(queue.gaps) {
                    g.add(t);
                }
                read_backs[q].add(queue.read_backs);
            }
        }
        let measured = card_on && taken == self.samples.len() - 1 && self.hz.is_some();
        let hz = self.hz.unwrap_or([1, 1]);
        let to_ms = |q: usize, ticks: u64| ticks as f64 * 1e3 / hz[q] as f64 / n;

        // 1. The frame: the graphics queue's work and idle.
        let mut work: Vec<(String, f64, [u8; 3])> = Vec::new();
        let (mut draws, mut compute, mut starts, mut other) = ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
        let mut layer: HashMap<String, f64> = HashMap::new();
        let (mut pipelines, mut programs) = (0usize, 0usize);
        for ((q, name), t) in &kinds {
            let v = to_ms(*q, t.ticks);
            match class(name) {
                Class::Draw => {
                    draws[*q] += v;
                    pipelines += 1;
                }
                Class::Compute => {
                    compute[*q] += v;
                    programs += 1;
                }
                Class::Start => starts[*q] += v,
                Class::Layer => {
                    if *q == 0 {
                        *layer.entry(name.trim_start_matches("layer: ").to_owned()).or_default() += v;
                    } else {
                        other[1] += v;
                    }
                }
                Class::Other => other[*q] += v,
            }
        }
        let mut layer: Vec<(String, f64)> = layer.into_iter().collect();
        layer.sort_by(|a, b| b.1.total_cmp(&a.1));
        work.push(("draws".into(), draws[0], DRAWS));
        work.push(("compute (on the graphics queue)".into(), compute[0], COMPUTE));
        work.push(("list starts: clears, copies, barriers".into(), starts[0], STARTS));
        for (i, (name, v)) in layer.iter().enumerate() {
            work.push((format!("layer: {name}"), *v, LAYER[i % LAYER.len()]));
        }
        if other[0] > 0.0 {
            work.push(("other work".into(), other[0], OTHER));
        }
        let idle: Vec<(String, f64, [u8; 3])> =
            GAPS.iter().zip(gaps[0]).zip(IDLE).map(|((name, t), c)| (format!("idle: {name}"), to_ms(0, t.ticks), c)).collect();
        let work_ms: f64 = work.iter().map(|w| w.1).sum();
        let idle_ms: f64 = idle.iter().map(|w| w.1).sum();
        let uncovered = (frame_ms - work_ms - idle_ms).max(0.0);
        if measured && last.presents / 64 != self.logged {
            // About once a second at 60 fps: what the panel shows, for the
            // log's lines to be held against.
            self.logged = last.presents / 64;
            tracing::info!(
                "GPU panel (last {:.2} s, {frames} frames): frame {frame_ms:.2} ms, graphics queue work {work_ms:.2} ms, idle between lists {idle_ms:.2} ms, not covered {uncovered:.2} ms; compute queue {:.2} ms; {} kinds; panels' thread {:.1} ms a second",
                wall / 1e3,
                compute[1] + other[1] + draws[1] + starts[1],
                kinds.len(),
                super::panels::thread_ms_a_second()
            );
        }
        rows.push(line("frame (title's presents)", format!("{} ms", ms(frame_ms)), Tone::Value));
        if !measured {
            let why = if !card_on {
                "card timestamps off: not measured"
            } else {
                "card timestamps starting: not measured yet"
            };
            rows.push(line("card working, idle", why, Tone::Fixed));
        } else {
            rows.push(line("card working (graphics queue)", format!("{} ms", ms(work_ms)), Tone::Value));
            rows.push(line(
                "card idle (between its lists)",
                format!("{} ms  {:.0}%", ms(idle_ms), 100.0 * idle_ms / frame_ms.max(1e-6)),
                Tone::Value,
            ));
        }
        if measured {
            let scale = frame_ms.max(work_ms + idle_ms).max(1e-6);
            let share = |v: f64| ((v / scale) * f64::from(u16::MAX)).round().clamp(0.0, 65535.0) as u16;
            let mut parts: Vec<(String, f64, [u8; 3])> =
                work.iter().chain(idle.iter()).filter(|p| p.1 > 0.0).cloned().collect();
            if uncovered > 0.0 {
                parts.push(("not covered (no timestamps, window edges)".into(), uncovered, UNCOVERED));
            }
            rows.push(meter(parts.iter().map(|p| (share(p.1), p.2)).collect(), 4));
            // A row for each part of the bar of 0.01 ms or more; the rest
            // in one.
            let (shown_parts, small): (Vec<_>, Vec<_>) = parts.into_iter().partition(|p| p.1 >= 0.01);
            for (name, v, c) in shown_parts {
                let tone = if c == UNCOVERED { Tone::Dim } else { Tone::Rgb(c) };
                rows.push(plain(vec![
                    span(0, cut(&name, 44), tone),
                    right(format!("{} ms {:>3.0}%", ms(v), 100.0 * v / frame_ms), Tone::Text),
                ]));
                rows.push(meter(vec![(share(v), c)], 2));
            }
            if !small.is_empty() {
                let v: f64 = small.iter().map(|p| p.1).sum();
                rows.push(plain(vec![
                    span(0, format!("{} parts under 0.01 ms", small.len()), Tone::Dim),
                    right(format!("{} ms", ms(v)), Tone::Text),
                ]));
            }
            let rb = to_ms(0, read_backs[0].ticks);
            rows.push(plain(vec![
                span(0, "of the idle: timestamp read-backs (est.)", Tone::Dim),
                right(format!("{} ms", ms(rb)), Tone::Dim),
            ]));
        }

        // 2. Totals.
        rows.push(rule());
        let per_frame = |a: u64, b: u64| b.saturating_sub(a) as f64 / n;
        let draws_n = per_frame(first.draws, last.draws);
        let dispatches_n = per_frame(first.dispatches, last.dispatches);
        let total = |label: &str, v: Option<f64>, count: String, each: String| {
            plain(vec![
                span(0, label, Tone::Dim),
                right_at(25, v.map_or_else(|| "not measured".into(), |v| format!("{} ms", ms(v))), Tone::Value),
                right_at(39, count, Tone::Text),
                right(each, Tone::Text),
            ])
        };
        let m = |v: f64| measured.then_some(v);
        rows.push(total("draws", m(draws[0] + draws[1]), format!("{pipelines} pipelines"), format!("{draws_n:.0} draws/frame")));
        rows.push(total(
            "compute",
            m(compute[0] + compute[1]),
            format!("{programs} programs"),
            format!("{dispatches_n:.0} dispatches/frame"),
        ));
        rows.push(total(
            "layer's jobs",
            m(layer.iter().map(|l| l.1).sum::<f64>()),
            format!("{} kinds", layer.len()),
            "each: rows above".into(),
        ));
        rows.push(total("list starts", m(starts[0] + starts[1]), String::new(), "clears, copies, barriers".into()));
        let q_ms = |q: usize| kinds.iter().filter(|((k, _), _)| *k == q).map(|(_, t)| to_ms(q, t.ticks)).sum::<f64>();
        rows.push(plain(vec![
            span(0, "queues", Tone::Dim),
            right_at(25, if measured { format!("graphics {} ms", ms(q_ms(0))) } else { "graphics: not measured".into() }, Tone::Value),
            right_at(44, if measured { format!("compute {} ms", ms(q_ms(1))) } else { "compute: not measured".into() }, Tone::Value),
            right("copy: not measured", Tone::Dim),
        ]));
        if full > 0 {
            rows.push(line("marks not taken (list full)", format!("{:.1} a frame", full as f64 / n), Tone::Fixed));
        }

        // 4. The threads that feed the card (made before the list, which
        // takes the room left).
        let mut feeders = vec![rule(), plain(vec![span(0, "threads feeding the card", Tone::Dim)])];
        let mut tallies: Vec<(u32, TallySnap)> =
            last.tallies.iter().map(|(tid, t)| (*tid, t.since(first.tallies.get(tid)))).collect();
        tallies.sort_by_key(|t| t.0);
        let mut recording = 0;
        for (tid, t) in tallies.iter().filter(|t| t.1.draws > 0 || t.1.lists > 0) {
            feeders.push(plain(vec![
                span(0, format!("recording {recording}"), Tone::Text),
                span(13, format!("tid {tid}"), Tone::Dim),
                right_at(43, format!("{:.0} draws", t.draws as f64 / n), Tone::Value),
                right(format!("{:.1} lists a frame", t.lists as f64 / n), Tone::Value),
            ]));
            recording += 1;
        }
        const EXECUTE: usize = 0;
        const PRESENT: usize = 3;
        for (tid, t) in tallies.iter().filter(|t| t.1.calls[EXECUTE][0] > 0 || t.1.calls[PRESENT][0] > 0) {
            let what = if t.calls[PRESENT][0] > 0 { "submit (presents)" } else { "submits" };
            feeders.push(plain(vec![
                span(0, what, Tone::Text),
                span(18, format!("tid {tid}"), Tone::Dim),
                right_at(
                    46,
                    format!("ECL {} ms {:.1}x", ms(t.calls[EXECUTE][1] as f64 / 1e6 / n), t.calls[EXECUTE][0] as f64 / n),
                    Tone::Value,
                ),
                right(format!("present {} ms", ms(t.calls[PRESENT][1] as f64 / 1e6 / n)), Tone::Value),
            ]));
        }
        if feeders.len() == 2 {
            feeders.push(line("recording, submitting", "not measured", Tone::Dim));
        }
        if feed::SECONDS.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            let f = |i: usize| feed::figure_of(&feed::SECOND[i]).unwrap_or(0.0);
            feeders.push(line(
                "preparing submissions (frame line)",
                format!("{} ms, copies {} ms", ms(f(figure::PREPARING)), ms(f(figure::COPIES))),
                Tone::Value,
            ));
            feeders.push(line(
                "waited for the card, copies back",
                format!("{} ms, {} ms {:.1} MB", ms(f(figure::ON_GPU)), ms(f(figure::BACK)), f(figure::BACK_MB)),
                Tone::Value,
            ));
        } else {
            feeders.push(line("preparing submissions (frame line)", "not measured yet", Tone::Dim));
        }

        // 3. The list of kinds, in the room left.
        let mut entries: Vec<Entry> = Vec::new();
        let mode_name = match self.mode {
            Mode::All => "all kinds",
            Mode::ByProgram => "draws by last-stage program",
            Mode::Compute => "compute programs",
        };
        match self.mode {
            Mode::All | Mode::Compute => {
                for ((q, name), t) in &kinds {
                    if self.mode == Mode::Compute && class(name) != Class::Compute {
                        continue;
                    }
                    let (text, mut stage) = shown(name);
                    if *q == 1 {
                        stage.push_str("@cq");
                    }
                    entries.push(Entry {
                        name: text,
                        stage,
                        ms: to_ms(*q, t.ticks),
                        runs: t.stretches as f64 / n,
                        longest: t.longest as f64 * 1e3 / hz[*q] as f64,
                    });
                }
            }
            Mode::ByProgram => {
                let mut by: HashMap<String, (String, f64, f64, f64, usize)> = HashMap::new();
                for ((q, name), t) in &kinds {
                    if class(name) != Class::Draw {
                        continue;
                    }
                    let last_program = name.rsplit(" + ").next().unwrap_or(name).trim_start_matches("draws: ");
                    let (stage, id) = super::names::program(last_program);
                    let e = by.entry(id).or_insert_with(|| (stage.to_owned(), 0.0, 0.0, 0.0, 0));
                    e.1 += to_ms(*q, t.ticks);
                    e.2 += t.stretches as f64 / n;
                    e.3 = e.3.max(t.longest as f64 * 1e3 / hz[*q] as f64);
                    e.4 += 1;
                }
                for (id, (stage, v, runs, longest, count)) in by {
                    entries.push(Entry {
                        name: super::names::shown(&id),
                        stage: format!("{stage} x{count}"),
                        ms: v,
                        runs,
                        longest,
                    });
                }
            }
        }
        entries.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        let all_ms: f64 = entries.iter().map(|e| e.ms).sum();
        let mut list = vec![
            rule(),
            plain(vec![
                span(0, format!("{mode_name}: {} kinds", entries.len()), Tone::Text),
                right(if measured { format!("{} ms a frame", ms(all_ms)) } else { "not measured".into() }, Tone::Value),
            ]),
            plain(vec![
                span(0, "Home: kind of list   PgUp/PgDn: page   @cq: compute queue", Tone::Dim),
            ]),
            plain(vec![
                span(0, "name or id", Tone::Dim),
                span(34, "stage", Tone::Dim),
                right_at(48, "ms", Tone::Dim),
                right_at(55, "runs", Tone::Dim),
                right(" longest", Tone::Dim),
            ]),
        ];
        // The room the rest leaves, in rows, less the rows above and below
        // the page.
        let used = super::size(&Panel { columns: COLUMNS, rows: rows.iter().chain(&list).chain(&feeders).cloned().collect() }, look).1;
        let per_row = look.row;
        let room_rows = (room.saturating_sub(used) / per_row).saturating_sub(2).max(3) as usize;
        let pages = entries.len().div_ceil(room_rows).max(1);
        self.page = self.page.min(pages - 1);
        let from = self.page * room_rows;
        let to = (from + room_rows).min(entries.len());
        let above = &entries[..from.min(entries.len())];
        let below = &entries[to..];
        let sum = |e: &[Entry]| e.iter().map(|e| e.ms).sum::<f64>().max(0.0);
        list.push(plain(vec![
            span(0, format!("page {} of {pages}; {} kinds above", self.page + 1, above.len()), Tone::Dim),
            right_at(48, ms(sum(above)), Tone::Dim),
        ]));
        for e in &entries[from..to] {
            list.push(plain(vec![
                span(0, cut(&e.name, 33), Tone::Text),
                span(34, cut(&e.stage, 7), Tone::Dim),
                right_at(48, if measured { format!("{:.3}", e.ms) } else { "-".into() }, Tone::Value),
                right_at(55, format!("{:.1}", e.runs), Tone::Text),
                right(format!("{:.3}", e.longest), Tone::Text),
            ]));
        }
        list.push(plain(vec![
            span(0, format!("{} kinds below", below.len()), Tone::Dim),
            right_at(48, ms(sum(below)), Tone::Dim),
        ]));
        rows.extend(list);
        rows.extend(feeders);
        Panel { columns: COLUMNS, rows }
    }
}
