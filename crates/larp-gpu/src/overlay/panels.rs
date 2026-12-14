//! The frame chain panel ([`super::chain`], F6) and the GPU panel
//! ([`super::gpu`], F7): when each shows, the keys that move in them, and
//! their drawing.
//!
//! Shown from the start with `LARP_CHAIN_PANEL=1` and `LARP_GPU_PANEL=1`
//! (read the first time the layer counts anything, [`super::feed`]);
//! toggled by `larp_hle`'s input ([`toggle`]), which takes the panels'
//! keys from the title only while a panel shows ([`key`]).
//!
//! Hidden, nothing of theirs runs: the present reads the overlay's one flag
//! as before. Shown, a thread of their own (`larp-panels`) samples what
//! they show four times a second, makes each panel anew, draws it into
//! pixels and those into an upload buffer of its own; the present only
//! copies the buffer into the back buffer ([`record`]), taking this
//! module's lock for the moment it reads which buffer. No lock of the
//! submission path is taken here. What a panel needs counted is switched on
//! while it shows ([`super::feed::want`]): both the card's timestamps
//! (`crate::cardzones`) and the layer's counts of the title's calls and
//! waits, the chain panel also the title's waits and signals
//! ([`super::chain`]).
//!
//! Places at the output: the chain panel right of the performance panel's
//! place (whether that shows or not), the GPU panel in the top right
//! corner, both at the performance panel's scale; a panel that does not fit
//! the output is not shown. At 1920 x 1080 and the scale of 96 DPI the
//! three take 288, 558 and 594 pixels of the width.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_d3d::*;

use super::{Look, Panel, Picture};

/// A panel of this module's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    Chain = 0,
    Gpu = 1,
}

const BOTH: [Which; 2] = [Which::Chain, Which::Gpu];

fn bit(which: Which) -> u8 {
    1 << which as u8
}

/// Which panels show, a bit each.
static SHOWN: AtomicU8 = AtomicU8::new(0);

/// Whether either panel shows.
#[inline]
pub(crate) fn any() -> bool {
    SHOWN.load(Relaxed) != 0
}

/// Whether `which` shows.
pub fn shown(which: Which) -> bool {
    SHOWN.load(Relaxed) & bit(which) != 0
}

static CHANGING: Mutex<()> = Mutex::new(());

/// Shows `which` if it is hidden, hides it if it shows.
pub fn toggle(which: Which) {
    super::feed::gate();
    set(which, !shown(which));
}

fn set(which: Which, on: bool) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    let before = SHOWN.load(Relaxed);
    let after = if on { before | bit(which) } else { before & !bit(which) };
    if after == before {
        return;
    }
    SHOWN.store(after, Relaxed);
    let (chain, gpu) = (after & bit(Which::Chain) != 0, after & bit(Which::Gpu) != 0);
    crate::cardzones::tap::set(gpu);
    crate::cardzones::tap::keep(chain);
    if super::feed::want(gpu || chain, chain || gpu) {
        crate::cardzones::started();
    }
    super::chain::set(chain);
    if !on {
        *READY[which as usize].lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    super::panels_changed();
    tracing::info!(panel = ?which, shown = on, "overlay panel shown or hidden");
    wake();
}

/// The panels asked for in the environment are shown: at the first look at
/// the counting switch (`super::feed`). For runs nobody plays,
/// `LARP_PANEL_SCHEDULE=<panel>:<from>-<to>[,...]` (panel `chain` or
/// `gpu`, seconds since the process started) shows a panel in each
/// stretch and hides it after, as its key would.
pub(crate) fn from_environment() {
    for (which, name) in [(Which::Chain, "LARP_CHAIN_PANEL"), (Which::Gpu, "LARP_GPU_PANEL")] {
        if std::env::var(name).is_ok_and(|v| !matches!(v.trim(), "" | "0")) {
            set(which, true);
        }
    }
    let Ok(text) = std::env::var("LARP_PANEL_SCHEDULE") else { return };
    let mut steps: Vec<(f64, Which, bool)> = Vec::new();
    for part in text.split(',') {
        let Some((panel, range)) = part.trim().split_once(':') else { continue };
        let which = match panel.trim() {
            "chain" => Which::Chain,
            "gpu" => Which::Gpu,
            _ => continue,
        };
        let Some((from, to)) = range.split_once('-') else { continue };
        let (Ok(from), Ok(to)) = (from.trim().parse::<f64>(), to.trim().parse::<f64>()) else { continue };
        steps.push((from, which, true));
        steps.push((to, which, false));
    }
    steps.sort_by(|a, b| a.0.total_cmp(&b.0));
    tracing::info!(schedule = %text, "overlay panels: shown and hidden on a schedule");
    let _ = std::thread::Builder::new().name("larp-panel-schedule".into()).spawn(move || {
        for (at, which, on) in steps {
            let wait = at - process_age();
            if wait > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(wait));
            }
            set(which, on);
        }
    });
}

/// Seconds since the process started.
fn process_age() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    let mut times = [FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4];
    let mut now = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let [created, exited, kernel, user] = &mut times;
    // SAFETY: plain queries of our own process.
    unsafe {
        windows_sys::Win32::System::Threading::GetProcessTimes(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            created,
            exited,
            kernel,
            user,
        );
        windows_sys::Win32::System::SystemInformation::GetSystemTimeAsFileTime(&mut now);
    }
    let v = |f: &FILETIME| (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)) as f64 / 1e7;
    v(&now) - v(&times[0])
}

/// The keys a shown panel takes (`larp_hle`'s input): on the GPU panel,
/// pages of its list and its list's kind; on the chain panel, pages of the
/// chain and what its lower part shows.
pub mod keys {
    pub const PAGE_UP: u32 = 1;
    pub const PAGE_DOWN: u32 = 2;
    /// The GPU panel's list: all kinds, draws by last-stage program,
    /// compute.
    pub const MODE: u32 = 4;
    /// The chain panel: the page before, after; what its lower part shows
    /// (each thread's second, the walk to the frame's first submission).
    pub const PREVIOUS: u32 = 8;
    pub const NEXT: u32 = 0x10;
    pub const LOWER: u32 = 0x20;
}

static KEYS: Mutex<Vec<(Which, u32)>> = Mutex::new(Vec::new());

/// `action` (a [`keys`] bit) was pressed for `which`.
pub fn key(which: Which, action: u32) {
    if !shown(which) {
        return;
    }
    KEYS.lock().unwrap_or_else(|e| e.into_inner()).push((which, action));
    wake();
}

// ------------------------------------------------------------ the thread

static WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// Wakes the panels' thread, starting it the first time.
fn wake() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-panels".into()).spawn(run) {
            tracing::warn!(error = %e, "overlay panels: no thread; the CPU and GPU panels are not drawn");
        }
    });
    *WAKE.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
    WAKE.1.notify_one();
}

/// How often the panels are made anew.
pub(super) const REFRESH: Duration = Duration::from_millis(250);

fn run() {
    larp_tracy::thread_name("larp-panels");
    let mut chain = super::chain::walk::Model::default();
    let mut gpu = super::gpu::Model::default();
    let mut sampled = Instant::now() - REFRESH;
    let mut last_mask = 0u8;
    loop {
        let mask = SHOWN.load(Relaxed);
        // A panel shown again starts from nothing: what it kept is of
        // before, when nothing it reads was counted.
        let turned_on = mask & !last_mask;
        last_mask = mask;
        if turned_on & bit(Which::Gpu) != 0 {
            gpu = Default::default();
        }
        if turned_on & bit(Which::Chain) != 0 {
            chain = Default::default();
        }
        if mask == 0 {
            chain = Default::default();
            gpu = Default::default();
            let mut woken = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*woken {
                woken = WAKE.1.wait(woken).unwrap_or_else(|e| e.into_inner());
            }
            *woken = false;
            continue;
        }
        let keys = std::mem::take(&mut *KEYS.lock().unwrap_or_else(|e| e.into_inner()));
        for (which, action) in keys {
            match which {
                Which::Chain => chain.key(action),
                Which::Gpu => gpu.key(action),
            }
        }
        let output = output();
        let now = Instant::now();
        let due = now.duration_since(sampled) >= REFRESH;
        let work = Instant::now();
        if due {
            sampled = now;
            // The host exists once a present has been recorded (`output`).
            let host = output.is_some();
            if mask & bit(Which::Chain) != 0 {
                chain.sample(host);
            }
            if mask & bit(Which::Gpu) != 0 {
                gpu.sample(now, host);
            }
        }
        DRAW_US.fetch_add(work.elapsed().as_micros() as u64, Relaxed);
        if let Some(output) = output {
            for which in BOTH {
                if mask & bit(which) == 0 {
                    continue;
                }
                let made = Instant::now();
                let look = Look::corner(super::copy::corner_scale(output.1));
                // The height there is for a panel, before scaling.
                let room = ((output.1 as f32 / look.scale) as u32).saturating_sub(2 * super::copy::CORNER_INSET);
                let (panel, extras) = match which {
                    Which::Chain => chain.panel(room, &look),
                    Which::Gpu => (gpu.panel(room, &look), Extras::default()),
                };
                draw(which, &panel, &extras, look, output);
                DRAW_US.fetch_add(made.elapsed().as_micros() as u64, Relaxed);
            }
        }
        let wait = REFRESH.saturating_sub(sampled.elapsed());
        let woken = WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        let (mut woken, _) = WAKE.1.wait_timeout_while(woken, wait, |w| !*w).unwrap_or_else(|e| e.into_inner());
        *woken = false;
    }
}

/// Microseconds the panels' thread spent sampling, making and drawing
/// panels, since the start.
pub(super) static DRAW_US: AtomicU64 = AtomicU64::new(0);

/// The panels' thread's busy milliseconds a second since the last call
/// (for the panels' log lines).
pub(super) fn thread_ms_a_second() -> f64 {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (now, us) = (Instant::now(), DRAW_US.load(Relaxed));
    let v = last.map_or(0.0, |(t, u)| (us - u) as f64 / 1e3 / now.duration_since(t).as_secs_f64().max(1e-3));
    *last = Some((now, us));
    v
}

// ------------------------------------------------------------ drawing

/// A bar inside a text row, drawn over the panel's pixels: the row's index,
/// its first column and its width in columns, and its parts (each's length
/// in 65,535ths of the width, and its colour).
pub(super) struct InlineBar {
    pub(super) row: usize,
    pub(super) column: u16,
    pub(super) width: u16,
    pub(super) parts: Vec<(u16, [u8; 3])>,
}

/// What is drawn over a panel's pixels: bars in text rows, and stretches of
/// a meter row hatched (the row's index, from and to in 65,535ths of the
/// meter's width).
#[derive(Default)]
pub(super) struct Extras {
    pub(super) bars: Vec<InlineBar>,
    pub(super) hatches: Vec<(usize, u16, u16)>,
}

/// A panel drawn and in an upload buffer, for the output it was drawn for,
/// and where it goes there.
struct Ready {
    output: (u32, u32, i32),
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    at: (u32, u32),
    /// A texture in the card's own memory the buffer is copied into once
    /// (at the first present that copies it), so that each present copies
    /// the panel from the card's memory and not over the bus; none if it
    /// could not be made (the buffer is copied from then).
    texture: Option<ID3D12Resource>,
    in_card: bool,
}

// SAFETY: a D3D12 resource may be used from any thread.
unsafe impl Send for Ready {}

static READY: [Mutex<Option<Ready>>; 2] = [const { Mutex::new(None) }; 2];

/// The output the panels are drawn for, as the present last told
/// ([`record`]): width, height, the back buffer's format; 0 before.
static OUTPUT: AtomicU64 = AtomicU64::new(0);

fn output() -> Option<(u32, u32, i32)> {
    let v = OUTPUT.load(Relaxed);
    (v != 0).then(|| ((v & 0xFFFF) as u32, (v >> 16 & 0xFFFF) as u32, (v >> 32) as i32))
}

/// The width of the performance panel's picture before scaling: its
/// columns and margins (`super::perf`, 30 columns).
const PERF_WIDTH: u32 = 2 * 12 + 30 * super::CELL_W;

fn draw(which: Which, panel: &Panel, extras: &Extras, look: Look, output: (u32, u32, i32)) {
    let Some(texel) = super::copy::texel(DXGI_FORMAT(output.2)) else {
        return;
    };
    let mut picture = super::raster(panel, look);
    inline_bars(&mut picture, panel, &extras.bars, look);
    hatches(&mut picture, panel, &extras.hatches, look);
    let inset = look.px(super::copy::CORNER_INSET);
    let at = match which {
        Which::Chain => (inset + look.px(PERF_WIDTH) + inset, inset),
        Which::Gpu => (output.0.saturating_sub(picture.width + inset), inset),
    };
    if at.0 + picture.width > output.0 || at.1 + picture.height > output.1 {
        *READY[which as usize].lock().unwrap_or_else(|e| e.into_inner()) = None;
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let pitch =
        (u64::from(picture.width) * texel.bytes() as u64).next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
    let size = pitch * u64::from(picture.height);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: a new upload buffer of our own, mapped whole; nothing reads it
    // until it is handed to the present below.
    unsafe {
        if host
            .device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buffer)
            .is_err()
        {
            return;
        }
        let Some(b) = buffer.as_ref() else { return };
        if b.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        super::encode(&picture, texel, data.cast(), pitch as usize);
    }
    let Some(buffer) = buffer else { return };
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(output.2),
            Width: picture.width,
            Height: picture.height,
            Depth: 1,
            RowPitch: pitch as u32,
        },
    };
    let texture = {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(picture.width),
            Height: picture.height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(output.2),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture)
                .ok()
                .and(texture)
        }
    };
    // The buffer before lives on with the lists that copy from it.
    *READY[which as usize].lock().unwrap_or_else(|e| e.into_inner()) =
        Some(Ready { output, buffer, footprint, at, texture, in_card: false });
}

/// Where row `index` of `panel` starts before scaling.
fn row_top(panel: &Panel, look: &Look, index: usize) -> u32 {
    super::top(panel, look) + panel.rows[..index.min(panel.rows.len())].iter().map(|r| super::row_height(&r.band, look)).sum::<u32>()
}

/// Draws `bars` over `picture`, `panel` drawn with `look`: each a track of
/// the overlay's rule colour eight pixels high (before scaling) in the
/// middle of its row, its parts laid on it from the left.
fn inline_bars(picture: &mut Picture, panel: &Panel, bars: &[InlineBar], look: Look) {
    const THICK: u32 = 8;
    for bar in bars {
        if bar.row >= panel.rows.len() {
            continue;
        }
        let rh = super::row_height(&panel.rows[bar.row].band, &look);
        let y = row_top(panel, &look, bar.row) + rh.saturating_sub(THICK) / 2;
        let x = look.margin + u32::from(bar.column) * super::CELL_W;
        let (x0, x1) = (look.px(x), look.px(x + u32::from(bar.width) * super::CELL_W - 2));
        let (y0, y1) = (look.px(y), look.px(y + THICK).max(look.px(y) + 1));
        let mut fill = |a: u32, b: u32, colour: [u8; 3]| {
            for yy in y0..y1.min(picture.height) {
                let row = (yy * picture.width) as usize;
                let (a, b) = (a.min(picture.width), b.min(picture.width));
                if a < b {
                    picture.pixels[row + a as usize..row + b as usize].fill(colour);
                }
            }
        };
        fill(x0, x1, super::RULE);
        let along = |at: u64| x0 + (at * u64::from(x1 - x0) / u64::from(u16::MAX)) as u32;
        let mut at = 0u64;
        for &(len, colour) in &bar.parts {
            let next = (at + u64::from(len)).min(u64::from(u16::MAX));
            fill(along(at), along(next), colour);
            at = next;
        }
    }
}

/// Hatches stretches of meter rows: light stripes across the meter's
/// height, and a light line along its top and bottom.
fn hatches(picture: &mut Picture, panel: &Panel, hatches: &[(usize, u16, u16)], look: Look) {
    const LIGHT: [u8; 3] = [236, 238, 244];
    let w = super::size(panel, &look).0;
    for &(row, from, to) in hatches {
        let Some(super::Row { band: super::Band::Meter { thick, .. }, .. }) = panel.rows.get(row) else { continue };
        let y = row_top(panel, &look, row);
        let (left, right) = (look.px(look.margin), look.px(w - look.margin));
        let (top, bottom) = (look.px(y + 1), look.px(y + 1 + u32::from(*thick)).max(look.px(y + 1) + 1));
        let along = |at: u16| left + (u64::from(at) * u64::from(right - left) / u64::from(u16::MAX)) as u32;
        let (x0, x1) = (along(from), along(to).max(along(from) + 1));
        let one = look.px(1).max(1);
        for yy in top..bottom.min(picture.height) {
            for xx in x0..x1.min(picture.width) {
                let edge = yy < top + one || yy + one >= bottom;
                if edge || (xx + yy) % (4 * one) < one {
                    picture.pixels[(yy * picture.width + xx) as usize] = LIGHT;
                }
            }
        }
    }
}

/// At a present, with the back buffer `back` (`width` x `height` of
/// `format`, a copy destination) open in `list`: the copies of the panels
/// that show and are drawn for this output. Returns the buffers copied
/// from, which the caller keeps until the list has run.
pub(crate) fn record(
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) -> Vec<ID3D12Resource> {
    let mask = SHOWN.load(Relaxed);
    if mask == 0 {
        return Vec::new();
    }
    let packed = u64::from(width & 0xFFFF) | u64::from(height & 0xFFFF) << 16 | (format.0 as u32 as u64) << 32;
    if OUTPUT.swap(packed, Relaxed) != packed {
        wake();
    }
    let mut buffers = Vec::new();
    for which in BOTH {
        if mask & bit(which) == 0 {
            continue;
        }
        let mut ready = READY[which as usize].lock().unwrap_or_else(|e| e.into_inner());
        let Some(r) = ready.as_mut() else { continue };
        let f = r.footprint.Footprint;
        if r.output != (width, height, format.0) || r.at.0 + f.Width > width || r.at.1 + f.Height > height {
            continue;
        }
        let buffer = crate::rec::Loc::Placed(&r.buffer, crate::rec::placed(&r.footprint));
        let from = match &r.texture {
            Some(texture) => {
                let texture_at = crate::rec::Loc::Sub(texture, 0);
                if !r.in_card {
                    crate::rec::copy_texture_region(list, texture_at, [0; 3], buffer, None);
                    // SAFETY: an open list; the texture, new, was the copy's destination.
                    unsafe {
                        list.ResourceBarrier(&[crate::host::transition(
                            texture,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                    }
                    r.in_card = true;
                    buffers.push(r.buffer.clone());
                }
                buffers.push(texture.clone());
                texture_at
            }
            None => {
                buffers.push(r.buffer.clone());
                buffer
            }
        };
        // The back buffer is a copy destination and holds the footprint at the place; the
        // caller keeps the buffer until the list has run.
        crate::rec::copy_texture_region(list, crate::rec::Loc::Sub(back, 0), [r.at.0, r.at.1, 0], from, None);
    }
    buffers
}
