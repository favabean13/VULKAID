//! Panels of text the layer draws over the frame it presents: the settings
//! menu (`larp_hle::settings`) in the middle, the performance panel
//! ([`perf`]) in the top left corner, and the pipelines' progress
//! (`crate::pipeline`) in the middle of the top, each shown and hidden on
//! its own; and the frame chain panel ([`chain`], F6) beside the performance panel
//! and the GPU panel ([`gpu`], F7) in the top right corner, which are drawn
//! on a thread of their own ([`panels`]) and only copied at the present.
//! Drawn on the host side, at the output size, after the title's frame is
//! copied into the swap chain's buffer.
//!
//! A panel is opaque. It is drawn into pixels on the processor once per
//! change of its content, into an upload buffer of its own, and each
//! present while it shows copies that buffer into the back buffer
//! (`CopyTextureRegion`), on either path a picture reaches the swap chain
//! by (`Host::present`, and frame generation's own presents). With none
//! shown, the present reads one flag and nothing else is done; nothing runs
//! on the recording threads.

mod font;
pub mod perf;
pub mod chain;
pub(crate) mod feed;
pub mod gpu;
mod names;
pub mod panels;
pub mod menu;

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// bandaid, `LARP_OVERLAY_THREAD=1` (off by default): the performance
/// panel and the pipelines' progress at the top are made, drawn into pixels
/// and into an upload buffer on a thread of their own (`larp-overlay`),
/// as the frame chain and GPU panels are ([`panels`]); the present only
/// copies the last buffer drawn (one of the output it presents at). The
/// settings menu in the middle is drawn at the present, as before.
pub(crate) fn on_thread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_OVERLAY_THREAD").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("overlay: the corner and top panels are drawn on a thread of their own (LARP_OVERLAY_THREAD=1)");
        }
        on
    })
}

/// The output the present last copied panels into (`copy::record`): width,
/// height, the back buffer's format; 0 before.
static LAST_OUTPUT: AtomicU64 = AtomicU64::new(0);
static DRAWER_WAKE: (Mutex<bool>, std::sync::Condvar) = (Mutex::new(false), std::sync::Condvar::new());

/// Wakes the overlay's thread ([`on_thread`]), starting it the first time.
pub(crate) fn wake_drawer() {
    static STARTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    STARTED.get_or_init(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-overlay".into()).spawn(drawer) {
            tracing::warn!(error = %e, "overlay: no thread of its own; the corner and top panels are drawn at the present");
        }
    });
    *DRAWER_WAKE.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
    DRAWER_WAKE.1.notify_one();
}

/// The overlay's thread: at each wake, the performance panel made if due,
/// and the corner and top panels drawn if they changed.
fn drawer() {
    larp_tracy::thread_name("larp-overlay");
    loop {
        {
            let mut woken = DRAWER_WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*woken {
                woken = DRAWER_WAKE.1.wait(woken).unwrap_or_else(|e| e.into_inner());
            }
            *woken = false;
        }
        perf::refresh();
        let v = LAST_OUTPUT.load(Ordering::Relaxed);
        let Some(host) = crate::host::host() else { continue };
        if v == 0 {
            continue;
        }
        let (width, height, format) = ((v & 0xFFFF) as u32, (v >> 16 & 0xFFFF) as u32, (v >> 32) as i32);
        let format = larp_d3d::DXGI_FORMAT(format);
        for place in [Place::Corner, Place::Top] {
            if place == Place::Corner && menu::takes_corner(format) {
                continue;
            }
            if SLOTS[place as usize].shown.load(Ordering::Acquire) {
                copy::prepare(host, format, width, height, place);
            }
        }
    }
}

/// The colour of a span of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// A value as it stands.
    Value,
    /// A value fixed elsewhere (by the environment).
    Fixed,
    /// "Takes effect at once".
    Now,
    /// "Takes effect at the next start".
    Later,
    /// A colour of its own (the performance panel's memory pools).
    Rgb([u8; 3]),
}

/// What a row is, which sets its height and its background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// The panel's title row.
    Title,
    /// The row the cursor is on.
    Selected,
    /// A thin row with a line across.
    Rule,
    /// A bar graph across the row, oldest bar first, the newest against
    /// the right margin: each bar's height (255 the row's) and colour.
    /// Its spans are not drawn.
    Bars(Vec<(u8, Tone)>),
    /// A row of two lines' height whose first span is drawn at twice the
    /// size (each of its characters takes two columns); the other spans
    /// stand on its baseline.
    Head,
    /// A thin bar across the row, `thick` pixels high before scaling, a
    /// pixel below the row's top: a dim track, the parts laid on it from
    /// the left (each's length in 65,535ths of the track, and its colour),
    /// and a light mark across the row's height at `mark` (the same
    /// scale). The row is three pixels higher than the bar. Its spans are
    /// not drawn.
    Meter { parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8 },
    /// A tab bar across the row, in the title's colour: the first span's
    /// text at the left (the keys for the page before), the last's at the
    /// right (for the page after), and the spans between them the pages,
    /// each centred in an equal cell; the cell of page `shown` lit, with a
    /// line along its foot. The spans' columns are not used.
    Tabs { shown: usize },
}

/// Text at a column of the panel's grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A panel: rows of spans on a grid `columns` characters wide (what is
/// past the edge is cut).
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

/// A place a panel is drawn at, each with a panel of its own: the middle
/// of the output (the menu's, [`show`]), its top left corner
/// ([`show_in_corner`]) and the middle of its top ([`show_at_top`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Middle = 0,
    Corner = 1,
    Top = 2,
}

const PLACES: [Place; 3] = [Place::Middle, Place::Corner, Place::Top];

/// A place's panel: whether it shows, and the panel with its number (one
/// more at each show, over all places).
struct Slot {
    shown: AtomicBool,
    panel: Mutex<Option<(u64, Panel)>>,
}

static SLOTS: [Slot; 3] = [const { Slot { shown: AtomicBool::new(false), panel: Mutex::new(None) } }; 3];
/// Whether any panel shows: the one thing the present reads while none does.
static SHOWN: AtomicBool = AtomicBool::new(false);
/// Held while a place's flag and [`SHOWN`] change together, so that one
/// place hiding does not clear [`SHOWN`] while the other is being shown.
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put(place: Place, panel: Panel) {
    let slot = &SLOTS[place as usize];
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *slot.panel.lock().unwrap_or_else(|e| e.into_inner()) = Some((number, panel));
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    slot.shown.store(true, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
}

fn take_away(place: Place) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    SLOTS[place as usize].shown.store(false, Ordering::Release);
    SHOWN.store(SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire)) || panels::any(), Ordering::Release);
}

/// The CPU or GPU panel was shown or hidden ([`panels`]): whether a panel
/// is to be drawn at all, again.
fn panels_changed() {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    SHOWN.store(SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire)) || panels::any(), Ordering::Release);
}

/// Shows `panel` in the middle from the next present on, in place of the
/// one shown there.
pub fn show(panel: Panel) {
    put(Place::Middle, panel);
}

/// Shows no panel in the middle from the next present on.
pub fn hide() {
    take_away(Place::Middle);
}

/// Shows `panel` in the top left corner from the next present on, in place
/// of the one shown there.
pub(crate) fn show_in_corner(panel: Panel) {
    put(Place::Corner, panel);
}

/// Shows no panel in the corner from the next present on.
pub(crate) fn hide_corner() {
    take_away(Place::Corner);
}

/// Shows `panel` in the middle of the top from the next present on, in
/// place of the one shown there.
pub(crate) fn show_at_top(panel: Panel) {
    put(Place::Top, panel);
}

/// Shows no panel at the top from the next present on.
pub(crate) fn hide_top() {
    take_away(Place::Top);
}

/// Whether a panel is to be drawn.
pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// A cell of the grid before scaling: the smoothed glyph (10 x 18) and a
/// pixel of space on either side and below it.
const CELL_W: u32 = 12;
const GLYPH_H: u32 = 18;
/// Rows' heights before scaling, and the panel's margin.
const ROW_H: u32 = 26;
const TITLE_H: u32 = 34;
const RULE_H: u32 = 12;
const MARGIN: u32 = 20;

/// How a panel is drawn: the scale of its pixels, and its spacing before
/// scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Look {
    /// Pixels of the picture for one before scaling; need not be whole.
    scale: f32,
    /// Around the rows, and between the panel's sides and its text.
    margin: u32,
    /// A plain row's height.
    row: u32,
    /// A line around the panel.
    border: bool,
}

impl Look {
    /// The settings menu's, at a whole scale.
    fn menu(scale: u32) -> Look {
        Look { scale: scale as f32, margin: MARGIN, row: ROW_H, border: true }
    }

    /// The corner panel's: closer set, with no line around it.
    fn corner(scale: f32) -> Look {
        Look { scale, margin: 12, row: 22, border: false }
    }

    /// A length before scaling, in the picture's pixels.
    fn px(&self, v: u32) -> u32 {
        (v as f32 * self.scale).round() as u32
    }
}

const BACKGROUND: [u8; 3] = [16, 18, 24];
const BORDER: [u8; 3] = [58, 74, 102];
const TITLE_BAND: [u8; 3] = [26, 32, 46];
const SELECTED_BAND: [u8; 3] = [36, 54, 86];
const RULE: [u8; 3] = [46, 54, 70];
const MARK: [u8; 3] = [238, 241, 246];

fn tone(tone: Tone) -> [u8; 3] {
    match tone {
        Tone::Heading => [238, 241, 246],
        Tone::Text => [214, 220, 230],
        Tone::Dim => [128, 138, 152],
        Tone::Value => [146, 210, 255],
        Tone::Fixed => [228, 182, 100],
        Tone::Now => [132, 204, 148],
        Tone::Later => [212, 170, 112],
        Tone::Rgb(colour) => colour,
    }
}

fn row_height(band: &Band, look: &Look) -> u32 {
    match band {
        Band::Title => TITLE_H,
        Band::Rule => RULE_H,
        Band::Bars(_) | Band::Head => 2 * look.row,
        Band::Meter { thick, .. } => u32::from(*thick) + 3,
        Band::Plain | Band::Selected | Band::Tabs { .. } => look.row,
    }
}

/// Where the first row starts before scaling: a title row against the
/// border, any other a margin below it.
fn top(panel: &Panel, look: &Look) -> u32 {
    if panel.rows.first().is_some_and(|r| r.band == Band::Title) { 1 } else { look.margin }
}

/// The panel's size in pixels before scaling.
fn size(panel: &Panel, look: &Look) -> (u32, u32) {
    let width = 2 * look.margin + u32::from(panel.columns) * CELL_W;
    let height = top(panel, look) + look.margin + panel.rows.iter().map(|r| row_height(&r.band, look)).sum::<u32>();
    (width, height)
}

/// The largest whole scale at which the menu's panel fits the output, from
/// one for each 1080 rows of it; 0 if it does not fit at 1.
fn scale(panel: &Panel, width: u32, height: u32) -> u32 {
    let (w, h) = size(panel, &Look::menu(1));
    let mut s = (height / 1080).max(1);
    while s > 0 && (w * s > width || h * s > height) {
        s -= 1;
    }
    s
}

/// A panel drawn: `width` x `height` pixels, RGB, rows top to bottom.
pub(crate) struct Picture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[u8; 3]>,
}

/// Draws `panel` as `look` has it. An edge is its place before scaling
/// times the look's scale, rounded to a pixel. A glyph's pixels are laid
/// over the picture by how much of each of the picture's they cover, so
/// text keeps its shape at a scale that is not whole; at a whole scale
/// every pixel is covered wholly or not at all.
fn raster(panel: &Panel, look: Look) -> Picture {
    let (w, h) = size(panel, &look);
    let px = |v: u32| look.px(v);
    let (width, height) = (px(w).max(1), px(h).max(1));
    let one = px(1).max(1);
    let mut pixels = vec![BACKGROUND; (width * height) as usize];
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, colour: [u8; 3]| {
        let (x0, x1) = (x0.min(width), x1.min(width));
        for y in y0..y1.min(height) {
            let row = (y * width) as usize;
            if x0 < x1 {
                pixels[row + x0 as usize..row + x1 as usize].fill(colour);
            }
        }
    };
    if look.border {
        fill(0, 0, width, one, BORDER);
        fill(0, height - one, width, height, BORDER);
        fill(0, 0, one, height, BORDER);
        fill(width - one, 0, width, height, BORDER);
    }
    let mut y = top(panel, &look);
    // Text, drawn once the bands are down: column, top before scaling, the
    // glyphs' size (1, or 2 for a head row's first span), text, colour.
    let mut texts: Vec<(u32, u32, u32, &str, [u8; 3])> = Vec::new();
    for row in &panel.rows {
        let rh = row_height(&row.band, &look);
        let (y0, y1) = (px(y), px(y + rh));
        match &row.band {
            Band::Title => fill(one, y0, width - one, y1, TITLE_BAND),
            Band::Selected => fill(px(look.margin / 2), y0, width - px(look.margin / 2), y1, SELECTED_BAND),
            Band::Rule => {
                let line = px(y + rh / 2);
                fill(px(look.margin), line, width - px(look.margin), line + one, RULE);
            }
            Band::Bars(bars) => {
                // A baseline, and the bars standing on it in slots of three
                // (two of bar, one of gap) before scaling.
                let (left, right) = (look.margin, w - look.margin);
                let base = y + rh - 1;
                fill(px(left), px(base), px(right), y1, RULE);
                let shown = bars.len().min(((right - left) / 3) as usize);
                let mut x = right - shown as u32 * 3;
                for &(tall, tone_of) in &bars[bars.len() - shown..] {
                    let bar = (u32::from(tall) * (rh - 2) / 255).max(u32::from(tall > 0));
                    fill(px(x), px(base - bar), px(x + 2), px(base), tone(tone_of));
                    x += 3;
                }
                y += rh;
                continue;
            }
            Band::Meter { parts, mark, thick } => {
                let (left, right) = (px(look.margin), px(w - look.margin));
                let (top, bottom) = (px(y + 1), px(y + 1 + u32::from(*thick)));
                let bottom = bottom.max(top + 1);
                fill(left, top, right, bottom, RULE);
                let along = |at: u64| left + (at * u64::from(right - left) / u64::from(u16::MAX)) as u32;
                let mut at = 0u64;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    fill(along(at), top, along(next), bottom, colour);
                    at = next;
                }
                if let Some(mark) = mark {
                    let x = along(u64::from(*mark)).min(right - one);
                    fill(x, y0, x + one, y1, MARK);
                }
                y += rh;
                continue;
            }
            Band::Tabs { shown } => {
                fill(px(look.margin / 2), y0, width - px(look.margin / 2), y1, TITLE_BAND);
                let n = row.spans.len();
                if n >= 3 {
                    let columns = u32::from(panel.columns);
                    let chars = |s: &Span| s.text.chars().count() as u32;
                    let (left, right) = (&row.spans[0], &row.spans[n - 1]);
                    let a = chars(left) + 2;
                    let b = columns.saturating_sub(chars(right) + 2);
                    let pages = (n - 2) as u32;
                    let cell = b.saturating_sub(a) / pages;
                    let first = y + rh.saturating_sub(GLYPH_H) / 2;
                    texts.push((0, first, 1, left.text.as_str(), tone(Tone::Dim)));
                    texts.push((columns - chars(right), first, 1, right.text.as_str(), tone(Tone::Dim)));
                    for (i, page) in row.spans[1..n - 1].iter().enumerate() {
                        let at = a + i as u32 * cell;
                        let lit = i == *shown;
                        if lit {
                            let (x0, x1) = (px(look.margin + at * CELL_W), px(look.margin + (at + cell) * CELL_W));
                            fill(x0, y0, x1, y1, SELECTED_BAND);
                            fill(x0, y1.saturating_sub(2 * one), x1, y1, tone(Tone::Value));
                        }
                        let column = at + cell.saturating_sub(chars(page)) / 2;
                        texts.push((column, first, 1, page.text.as_str(), tone(if lit { Tone::Heading } else { Tone::Dim })));
                    }
                }
                y += rh;
                continue;
            }
            Band::Plain | Band::Head => {}
        }
        // Glyphs sit in the middle of their row. In a head row the first
        // span's are twice the size and the others stand on its baseline (a
        // glyph's is 14 of its 18 rows down).
        let head = row.band == Band::Head;
        let first = y + rh.saturating_sub(GLYPH_H * if head { 2 } else { 1 }) / 2;
        for (n, span) in row.spans.iter().enumerate() {
            let (big, at) = match (head, n) {
                (true, 0) => (2, first),
                (true, _) => (1, first + 14),
                (false, _) => (1, first),
            };
            texts.push((u32::from(span.column), at, big, span.text.as_str(), tone(span.tone)));
        }
        y += rh;
    }
    for (column, top, big, text, colour) in texts {
        for (i, c) in text.chars().enumerate() {
            let column = column + i as u32 * big;
            if column + big > u32::from(panel.columns) {
                break;
            }
            if c == ' ' {
                continue;
            }
            let glyph = font::glyph(c);
            let left = look.margin + column * CELL_W + big;
            // The picture's pixels for one of the glyph's.
            let k = look.scale * big as f32;
            let (x0, y0) = (px(left), px(top));
            let x1 = px(left + glyph[0].len() as u32 * big).min(width);
            let y1 = px(top + GLYPH_H * big).min(height);
            for y in y0..y1 {
                let (v0, v1) = ((y - y0) as f32 / k, (y + 1 - y0) as f32 / k);
                for x in x0..x1 {
                    let (u0, u1) = ((x - x0) as f32 / k, (x + 1 - x0) as f32 / k);
                    let mut cover = 0.0f32;
                    for gy in (v0 as usize)..glyph.len().min(v1.ceil() as usize) {
                        let tall = v1.min(gy as f32 + 1.0) - v0.max(gy as f32);
                        for gx in (u0 as usize)..glyph[gy].len().min(u1.ceil() as usize) {
                            if glyph[gy][gx] {
                                cover += tall * (u1.min(gx as f32 + 1.0) - u0.max(gx as f32));
                            }
                        }
                    }
                    let cover = (cover / ((u1 - u0) * (v1 - v0))).clamp(0.0, 1.0);
                    if cover > 0.0 {
                        let at = (y * width + x) as usize;
                        let under = pixels[at];
                        pixels[at] = std::array::from_fn(|n| {
                            (f32::from(under[n]) + (f32::from(colour[n]) - f32::from(under[n])) * cover).round() as u8
                        });
                    }
                }
            }
        }
    }
    Picture {
        width,
        height,
        pixels,
    }
}

/// How a back buffer's texel is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texel {
    Rgba8,
    Bgra8,
    Rgb10a2,
    /// Four half floats; the colours are made linear.
    Rgba16f,
}

impl Texel {
    pub(crate) fn bytes(self) -> usize {
        if self == Texel::Rgba16f { 8 } else { 4 }
    }
}

/// An f32 in [0, 1] as an IEEE half (normal values and zero only).
fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    ((exp as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
}

/// Writes `picture` into `to`, rows `pitch` bytes apart, as `texel`s.
/// The colours are display values: stored as they are in the eight- and
/// ten-bit formats (which the title's frame fills with display values),
/// made linear for the float one.
///
/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * texel.bytes()`.
pub(crate) unsafe fn encode(picture: &Picture, texel: Texel, to: *mut u8, pitch: usize) {
    // A ten-bit back buffer in HDR10 holds PQ: the panel at paper white, not at 10,000 nits
    // (each colour's word kept, the panels have a few dozen).
    let pq = (texel == Texel::Rgb10a2 && crate::hdr::hdr_active()).then(crate::hdr::paper_white);
    let mut pq_cache: std::collections::HashMap<[u8; 3], u32> = std::collections::HashMap::new();
    let linear = |v: u8| {
        let c = f32::from(v) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    for y in 0..picture.height as usize {
        let row = &picture.pixels[y * picture.width as usize..(y + 1) * picture.width as usize];
        // SAFETY: inside the caller's rows.
        let out = unsafe { to.add(y * pitch) };
        for (x, &[r, g, b]) in row.iter().enumerate() {
            // SAFETY: as above; `x` is below the width.
            unsafe {
                match texel {
                    Texel::Rgba8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([r, g, b, 255]),
                    Texel::Bgra8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([b, g, r, 255]),
                    Texel::Rgb10a2 => {
                        let ten = |v: u8| u32::from(v) * 1023 / 255;
                        let v = match pq {
                            Some(white) => *pq_cache.entry([r, g, b]).or_insert_with(|| crate::hdr::pq_word([r, g, b], white)),
                            None => ten(r) | ten(g) << 10 | ten(b) << 20 | 3 << 30,
                        };
                        out.add(4 * x).cast::<u32>().write_unaligned(v);
                    }
                    Texel::Rgba16f => {
                        let v = [half(linear(r)), half(linear(g)), half(linear(b)), half(1.0)];
                        out.add(8 * x).cast::<[u16; 4]>().write_unaligned(v);
                    }
                }
            }
        }
    }
}

/// The panel to draw at `place`: its number, its picture and the look it
/// was drawn with (`look_of` gives it, or none if the panel does not fit),
/// unless it is the one numbered `drawn`. Drawn outside the place's lock,
/// which [`show`] takes.
fn picture(place: Place, drawn: u64, look_of: impl FnOnce(&Panel) -> Option<Look>) -> Option<(u64, Picture, Look)> {
    let (number, panel) = {
        let panel = SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
        let (number, panel) = panel.as_ref()?;
        if *number == drawn {
            return None;
        }
        (*number, panel.clone())
    };
    let look = look_of(&panel)?;
    Some((number, raster(&panel, look), look))
}

pub(crate) use copy::record;

/// The copy of the drawn panel into the back buffer (D3D12).
mod copy {
    use std::sync::Mutex;

    use larp_d3d::*;

    use super::{Look, PLACES, Panel, Place, SLOTS, Texel, encode, picture, scale, size};

    /// A place's drawn panel: an upload buffer laid out as a texture of the
    /// back buffer's format, for one output, and the number of the panel in
    /// it. A changed panel is drawn into a new buffer; the one before lives
    /// on with the lists that copy from it.
    struct Drawn {
        output: (u32, u32, i32),
        buffer: Option<(crate::res::Res, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        number: u64,
        /// How far the picture stands in from the output's edges (the
        /// corner's panel).
        inset: u32,
    }

    /// Between the corner's panel and the output's edges, before scaling.
    pub(super) const CORNER_INSET: u32 = 16;

    /// The scale the corner's panel is drawn at: the monitor's scale for
    /// text (its DPI over 96) times how much the picture is stretched into
    /// the window, so that the panel is as large on the screen as the
    /// system's setting asks of text. At 96 DPI it is 3/4: the font's lines
    /// are 18 pixels, a little above the system's own text. In eighths, so
    /// that the panel's edges fall the same from one drawing to the next.
    pub(super) fn corner_scale(back_height: u32) -> f32 {
        const AT_96_DPI: f32 = 0.75;
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
        ((dpi as f32 / 96.0 * AT_96_DPI * stretch * 8.0).round() / 8.0).clamp(0.5, 4.0)
    }

    /// The scale the menu is drawn at: the monitor's scale for text times the
    /// stretch, as [`corner_scale`] without its 3/4, so the menu is as large on
    /// the screen at any frame size (its sizes were measured at 96 DPI).
    pub(super) fn menu_scale(back_height: u32) -> f32 {
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
        ((dpi as f32 / 96.0 * stretch * 8.0).round() / 8.0).clamp(0.5, 4.0)
    }

    static DRAWN: [Mutex<Option<Drawn>>; 3] = [const { Mutex::new(None) }; 3];

    pub(super) fn texel(format: DXGI_FORMAT) -> Option<Texel> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM => Texel::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM => Texel::Rgb10a2,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
            _ => return None,
        })
    }

    /// Records into `list` the copies of the panels shown into `back` (in
    /// the copy-destination state, `width` x `height` of `format`), drawing
    /// a panel first if it changed. Returns the buffers copied from, which
    /// the caller keeps until the list has run; `None` if nothing was
    /// recorded.
    pub(crate) fn record(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &crate::res::Res,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<crate::res::Res>> {
        let texel = texel(format)?;
        if super::on_thread() {
            let packed = u64::from(width & 0xFFFF) | u64::from(height & 0xFFFF) << 16 | (format.0 as u32 as u64) << 32;
            if super::LAST_OUTPUT.swap(packed, std::sync::atomic::Ordering::Relaxed) != packed {
                super::wake_drawer();
            }
        }
        let mut buffers: Vec<crate::res::Res> = PLACES
            .iter()
            .filter(|&&place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire))
            // `LARP_MENU=imgui`: the corner's panel is drawn in the menu's style instead (`menu`).
            .filter(|&&place| !(place == Place::Corner && super::menu::takes_corner(format)))
            .filter_map(|&place| record_one(host, list, back, format, texel, width, height, place))
            .collect();
        buffers.extend(super::panels::record(list, back, format, width, height));
        (!buffers.is_empty()).then_some(buffers)
    }

    /// The panel at `place` drawn into a new upload buffer for an output of
    /// `width` x `height` of `format`, unless it is the one numbered
    /// `drawn`: its number, the buffer and its footprint, and its inset.
    fn draw(
        host: &crate::host::Host,
        texel: Texel,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
        place: Place,
        drawn: u64,
    ) -> Option<(u64, (crate::res::Res, D3D12_PLACED_SUBRESOURCE_FOOTPRINT), u32)> {
        let look_of = |panel: &Panel| match place {
            Place::Middle => {
                let s = scale(panel, width, height);
                (s > 0).then(|| Look::menu(s))
            }
            Place::Corner | Place::Top => {
                let look = Look::corner(corner_scale(height));
                let (w, h) = size(panel, &look);
                (look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height).then_some(look)
            }
        };
        let (number, picture, look) = picture(place, drawn, look_of)?;
        let pitch =
            (picture.width as u64 * texel.bytes() as u64).next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
        let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: format,
                Width: picture.width,
                Height: picture.height,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        // SAFETY: the new buffer, mapped, is `pitch` bytes a row for the
        // picture's rows, and nothing reads it yet.
        unsafe { encode(&picture, texel, data, pitch as usize) };
        let inset = if place == Place::Middle { 0 } else { look.px(CORNER_INSET) };
        Some((number, (resource, footprint), inset))
    }

    /// bandaid, `LARP_OVERLAY_THREAD=1` (on the overlay's thread,
    /// `super::drawer`): the panel at `place` drawn for the output, if it
    /// is newer than the one drawn, with no lock of the present's held
    /// while it is drawn; the present copies it from then on.
    pub(super) fn prepare(host: &crate::host::Host, format: DXGI_FORMAT, width: u32, height: u32, place: Place) {
        let Some(texel) = texel(format) else { return };
        let output = (width, height, format.0);
        let number = DRAWN[place as usize]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|d| d.output == output)
            .map_or(0, |d| d.number);
        let Some((number, buffer, inset)) = draw(host, texel, format, width, height, place, number) else { return };
        let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
        if drawn.as_ref().is_some_and(|d| d.output != output) {
            *drawn = None;
        }
        let d = drawn.get_or_insert_with(|| Drawn { output, buffer: None, number: 0, inset: 0 });
        if number > d.number {
            d.buffer = Some(buffer);
            d.number = number;
            d.inset = inset;
        }
    }

    /// [`record`] for the panel at `place`.
    #[allow(clippy::too_many_arguments)]
    fn record_one(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &crate::res::Res,
        format: DXGI_FORMAT,
        texel: Texel,
        width: u32,
        height: u32,
        place: Place,
    ) -> Option<crate::res::Res> {
        let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
        let output = (width, height, format.0);
        if drawn.as_ref().is_some_and(|d| d.output != output) {
            *drawn = None;
        }
        let d = drawn.get_or_insert_with(|| Drawn { output, buffer: None, number: 0, inset: 0 });
        if super::on_thread() && place != Place::Middle {
            // Drawn on the overlay's thread ([`prepare`]): woken for a
            // panel newer than the one drawn.
            let newer = SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|(n, _)| *n != d.number);
            if newer {
                super::wake_drawer();
            }
        } else if let Some((number, buffer, inset)) = draw(host, texel, format, width, height, place, d.number) {
            d.buffer = Some(buffer);
            d.number = number;
            d.inset = inset;
        }
        let (buffer, footprint) = d.buffer.as_ref()?;
        let f = footprint.Footprint;
        let inset = d.inset;
        if f.Width + inset > width || f.Height + inset > height {
            return None;
        }
        let (x, y) = match place {
            Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
            Place::Corner => (inset, inset),
            Place::Top => ((width - f.Width) / 2, inset),
        };
        // The back buffer is a copy destination and holds the footprint at (x, y); the caller
        // keeps the buffer until the list has run.
        crate::rec::copy_texture_region(
            list,
            crate::rec::Loc::Sub(back, 0),
            [x, y, 0],
            crate::rec::Loc::Placed(buffer, crate::rec::placed(footprint)),
            None,
        );
        Some(buffer.clone())
    }
}

#[cfg(test)]
mod preview {
    use super::*;

    fn bmp(path: &std::path::Path, p: &Picture) {
        let row = (p.width * 3).div_ceil(4) * 4;
        let size = 54 + row * p.height;
        let mut out = Vec::with_capacity(size as usize);
        out.extend_from_slice(b"BM");
        for v in [size, 0, 54, 40, p.width, p.height.wrapping_neg()] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&[0u8; 24]);
        for y in 0..p.height {
            let start = out.len();
            for x in 0..p.width {
                let [r, g, b] = p.pixels[(y * p.width + x) as usize];
                out.extend_from_slice(&[b, g, r]);
            }
            out.resize(start + row as usize, 0);
        }
        std::fs::write(path, out).unwrap();
    }

    fn s(column: u16, text: &str, tone: Tone) -> Span {
        Span { column, text: text.into(), tone }
    }

    /// `LARP_OVERLAY_PREVIEW=<folder>`: the corner panel and the menu, drawn
    /// with sample figures, as BMP files there (to look at the overlay
    /// without the title).
    #[test]
    fn overlay_preview() {
        let Some(dir) = std::env::var_os("LARP_OVERLAY_PREVIEW") else { return };
        let dir = std::path::PathBuf::from(dir);
        let line = |label: &str, value: &str, tone: Tone| Row {
            band: Band::Plain,
            spans: vec![s(0, label, Tone::Dim), s(30 - value.chars().count() as u16, value, tone)],
        };
        let bars = (0..120).map(|i| (150 + (i * 7 % 40) as u8, if i % 37 == 5 { Tone::Fixed } else { Tone::Value })).collect();
        let corner = Panel {
            columns: 30,
            rows: vec![
                Row { band: Band::Head, spans: vec![s(0, "58", Tone::Heading), s(5, "fps", Tone::Dim), s(23, "17.2 ms", Tone::Value)] },
                Row { band: Band::Bars(bars), spans: vec![] },
                line("1% low", " 44 fps   22.7 ms", Tone::Value),
                line("0.1% low", " 31 fps   32.3 ms", Tone::Value),
                line("longest", " 24 fps   41.0 ms", Tone::Dim),
                line("GPU", "71%  3 MB/frame", Tone::Value),
                line("CPU time", "16.9 ms", Tone::Value),
                line("GPU time", "12.2 ms", Tone::Value),
                line("GPU idle", "5.0 ms", Tone::Value),
                line("RAM", "6.4 GB", Tone::Value),
                line("VRAM", "7.1 / 9.0 / 9.4 GB", Tone::Value),
                Row { band: Band::Meter { parts: vec![(30000, [86, 156, 255]), (12000, [255, 146, 72]), (6000, [84, 92, 110])], mark: Some(64000), thick: 4 }, spans: vec![] },
                Row { band: Band::Plain, spans: vec![s(0, "streamed", Tone::Rgb([86, 156, 255])), s(24, "4.1 GB", Tone::Text)] },
                Row { band: Band::Meter { parts: vec![(30000, [86, 156, 255])], mark: None, thick: 2 }, spans: vec![] },
                line("pipelines", "9209", Tone::Value),
            ],
        };
        bmp(&dir.join("corner.bmp"), &raster(&corner, Look::corner(2.0)));
        // The same panel at a 1440-row output: as the text panel draws it, and in the menu's style (`menu`), at the
        // same size and place, over a plain picture; both 2560 x 1440 RGB.
        let look = Look::corner(copy::corner_scale(1440));
        let old = raster(&corner, look);
        let (w, h) = (2560u32, 1440u32);
        let ground = |x: u32, y: u32| [(70 + x * 60 / w) as u8, (80 + y * 40 / h) as u8, (60 + y * 30 / h) as u8];
        let mut flat = Picture { width: w, height: h, pixels: (0..w * h).map(|i| ground(i % w, i / w)).collect() };
        let at = look.px(copy::CORNER_INSET);
        for yy in 0..old.height {
            for xx in 0..old.width {
                flat.pixels[((at + yy) * w + at + xx) as usize] = old.pixels[(yy * old.width + xx) as usize];
            }
        }
        bmp(&dir.join("corner-text-1440.bmp"), &flat);
        show_in_corner(corner.clone());
        let view = menu::corner(w, h).expect("fits");
        let rgba: Vec<u8> = (0..w * h).flat_map(|i| { let [r, g, b] = ground(i % w, i / w); [r, g, b, 255] }).collect();
        let drawn = larp_imgui::preview(&[(None, 0.0, true)], Some(&view), w, h, Some(&rgba));
        let pixels = drawn[0].chunks(4).map(|p| [p[0], p[1], p[2]]).collect();
        bmp(&dir.join("corner-imgui-1440.bmp"), &Picture { width: w, height: h, pixels });
        let mut rows = vec![
            Row { band: Band::Title, spans: vec![s(1, "bandaid settings", Tone::Heading), s(66, "2/14   F10", Tone::Dim)] },
            Row { band: Band::Tabs { shown: 0 }, spans: vec![s(0, "LB  Q", Tone::Dim), s(0, "Picture", Tone::Text), s(0, "Untested", Tone::Text), s(0, "E  RB", Tone::Dim)] },
            Row { band: Band::Rule, spans: vec![] },
        ];
        for (n, (label, value, when, wt)) in
            [("Output size", "3840x2160", "next start", Tone::Later), ("Upscaler", "dlss", "now, resets", Tone::Now), ("Frame rate", "60", "now", Tone::Now)]
                .into_iter()
                .enumerate()
        {
            rows.push(Row {
                band: if n == 1 { Band::Selected } else { Band::Plain },
                spans: vec![s(2, label, if n == 1 { Tone::Heading } else { Tone::Text }), s(34, value, Tone::Value), s(60, when, wt)],
            });
        }
        rows.push(Row { band: Band::Rule, spans: vec![] });
        rows.push(Row {
            band: Band::Plain,
            spans: vec![s(1, "Up/Down move   Q/E or LB/RB page   A/Enter change   B/Esc close   F10 hide", Tone::Dim)],
        });
        bmp(&dir.join("menu.bmp"), &raster(&Panel { columns: 76, rows }, Look::menu(1)));
    }
}
