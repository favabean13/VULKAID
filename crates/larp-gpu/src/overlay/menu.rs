//! bandaid, `LARP_MENU=imgui` (off by default): the settings menu drawn with Dear ImGui (`larp-imgui`) in place
//! of the text panel in the middle: slanted tabs between the shoulder buttons' caps, a sliding light on the row
//! and the tab shown, switches and value pickers, all animated, over a see-through plate. Not on an HDR output
//! (the text panel stays there), nor on a back buffer of a format other than 8- or 10-bit UNORM.
//!
//! `larp_hle::settings` hands the menu's state over with [`show`] / [`hide`]; each present while it shows (and
//! while it fades out) [`record`] builds the frame and draws it into the back buffer, on the present's list.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use larp_d3d::*;

pub use larp_imgui::{Kind, MenuRow, MenuView, Tone};

/// Whether the switch is on (read once).
fn switched_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_MENU").is_ok_and(|v| v.trim().eq_ignore_ascii_case("imgui"));
        if on {
            tracing::info!("overlay: the settings menu is drawn with Dear ImGui (LARP_MENU=imgui)");
        }
        on
    })
}

/// Whether the menu is to be drawn with ImGui now: the switch is on, the output is not HDR and the drawing did not
/// fail to start. Else the text panel ([`super::show`]).
pub fn on() -> bool {
    switched_on() && !crate::hdr::hdr_active() && !FAILED.load(Ordering::Relaxed)
}

/// The menu while it shows; `None` while it is closed.
static MENU: Mutex<Option<MenuView>> = Mutex::new(None);
/// Whether there is something to draw: the menu, or its fade as it closes.
static DRAWING: AtomicBool = AtomicBool::new(false);
/// The drawing could not start (no font, no device objects): the text panel from then on.
static FAILED: AtomicBool = AtomicBool::new(false);
/// The drawing, and larp-vk's renderer of it on the host device.
static UI: Mutex<Option<(larp_imgui::Ui, larp_vk::Ui)>> = Mutex::new(None);

/// Shows `menu` from the next present on.
pub fn show(menu: MenuView) {
    let mut shown = MENU.lock().unwrap_or_else(|e| e.into_inner());
    *shown = Some(menu);
    DRAWING.store(true, Ordering::Release);
}

/// Closes the menu (it fades out over the next presents).
pub fn hide() {
    MENU.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// Whether the drawing takes a back buffer of `format`: 8- or 10-bit UNORM, not HDR.
fn takes(format: DXGI_FORMAT) -> bool {
    matches!(format, DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM)
        && !crate::hdr::hdr_active()
}

/// Whether the performance panel in the corner is drawn here, in the menu's style, on a back buffer of `format`
/// (and not as the text panel, `super::copy`).
pub(crate) fn takes_corner(format: DXGI_FORMAT) -> bool {
    on() && takes(format) && super::SLOTS[super::Place::Corner as usize].shown.load(Ordering::Acquire)
}

/// Whether a present of `format` is to call [`record`].
pub(crate) fn drawing(format: DXGI_FORMAT) -> bool {
    DRAWING.load(Ordering::Acquire) || takes_corner(format)
}

/// Frames the drawing's buffers are kept for: more than the presents in flight, frame generation's included.
const FRAMES: u32 = 16;

/// Draws the menu into `back` (`width` x `height` of `format`), on `list`. `back` is in the copy-destination state
/// before and after.
pub(crate) fn record(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) {
    if !takes(format) {
        return;
    }
    let _zone = larp_tracy::zone!("overlay: ImGui menu");
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64();
    let mut ui = UI.lock().unwrap_or_else(|e| e.into_inner());
    if ui.is_none() {
        let renderer = larp_vk::Ui::new(device.vk(), FRAMES).inspect_err(|e| tracing::warn!(error = %e, "overlay: no ImGui renderer"));
        *ui = larp_imgui::Ui::new().zip(renderer.ok());
        if ui.is_none() {
            tracing::warn!("overlay: the ImGui menu could not start; the text menu is shown");
            FAILED.store(true, Ordering::Relaxed);
            DRAWING.store(false, Ordering::Release);
            return;
        }
    }
    let Some((ui, renderer)) = ui.as_mut() else { return };
    let menu = MENU.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let corner = if takes_corner(format) { corner(width, height) } else { None };
    if !ui.frame(menu.as_ref(), corner.as_ref(), width, height, super::copy::menu_scale(height), now) {
        // Faded out: nothing to draw until the next show (not one made since the menu was read).
        let waiting = MENU.lock().unwrap_or_else(|e| e.into_inner());
        if waiting.is_none() {
            DRAWING.store(false, Ordering::Release);
        }
        return;
    }
    let to = |from, next| {
        // SAFETY: the present's list, open; the back buffer it draws into.
        unsafe { list.ResourceBarrier(&[crate::host::transition(back, from, next)]) };
    };
    // (said once each: where a crash at the menu's first showing stopped, in the log)
    static OPENED: AtomicBool = AtomicBool::new(false);
    let first = menu.is_some() && !OPENED.swap(true, Ordering::Relaxed);
    if first {
        tracing::info!(width, height, ?format, "overlay: the ImGui menu's first frame: recording it");
    }
    to(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET);
    let drawn = back.vk_texture().map(|texture| {
        let view = larp_vk::ImageView::whole(texture, 0, larp_vk::ViewUse::Target)?;
        list.with_vk(|l| {
            let drawn = ui.record(renderer, l, &view);
            l.keep_view(view);
            drawn
        })
        .unwrap_or(Ok(false))
    });
    if let Some(Err(e)) = &drawn {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(error = %e, "overlay: the ImGui menu was not drawn (said once)");
        }
    }
    to(D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST);
    if first {
        tracing::info!(drawn = ?drawn.as_ref().map(|d| d.as_ref().map_err(|e| e.to_string())), "overlay: the ImGui menu's first frame recorded");
    }
}

/// `LARP_PANEL_FONT`: the corner panel's text in a font with letters all as wide (the default: Cascadia Mono, else
/// Consolas), with `pixel` in the overlay's own pixel font, or with `ui` in the menu's font; read once.
fn panel_font() -> PanelFont {
    static FONT: std::sync::OnceLock<PanelFont> = std::sync::OnceLock::new();
    *FONT.get_or_init(|| match std::env::var("LARP_PANEL_FONT").unwrap_or_default().trim() {
        "pixel" => PanelFont::Pixel,
        "ui" => PanelFont::Ui,
        _ => PanelFont::Mono,
    })
}

#[derive(Clone, Copy, PartialEq)]
enum PanelFont {
    Mono,
    Pixel,
    Ui,
}

/// `LARP_PANEL_COLOURS`: the corner panel in the overlay's own colours (the default: each memory pool in its own
/// colour, the text white, the frame bars orange), with `blue` the values and the frame bars blue as the overlay's
/// own panel draws them, or with `series` in the menu's white, blue and pink; read once.
fn colours() -> Colours {
    static COLOURS: std::sync::OnceLock<Colours> = std::sync::OnceLock::new();
    *COLOURS.get_or_init(|| match std::env::var("LARP_PANEL_COLOURS").unwrap_or_default().trim() {
        "series" => Colours::Series,
        "blue" => Colours::Blue,
        _ => Colours::Orange,
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Colours {
    Orange,
    Blue,
    Series,
}

fn classic_colours() -> bool {
    colours() != Colours::Series
}


/// A tone in the orange colours: headings, text and values white, labels (and a value of less note, as the longest
/// frame's) a light grey, what is late or fixed pink-red; the rest as the overlay's own.
fn orange(tone: super::Tone) -> [u8; 3] {
    use super::Tone as T;
    match tone {
        T::Heading | T::Text | T::Value | T::Now => [238, 238, 242],
        T::Dim => [0xb8, 0xb5, 0xb9],
        T::Fixed | T::Later => [255, 104, 136],
        t => super::tone(t),
    }
}

/// Capitals' heights before scaling: a plain row's text and a head row's first span (the frame rate).
const BODY_CAP: f32 = 13.0;
const HEAD_CAP: f32 = 26.0;

/// `[r, g, b]` as the drawing's colour, opaque.
fn rgba([r, g, b]: [u8; 3]) -> u32 {
    u32::from(r) | u32::from(g) << 8 | u32::from(b) << 16 | 0xFF << 24
}

/// `[r, g, b]` at `a` (0..255) of opacity.
fn rgba_at([r, g, b]: [u8; 3], a: u8) -> u32 {
    rgba([r, g, b]) & 0x00FF_FFFF | u32::from(a) << 24
}

/// The panel's colours on the menu's plate: white, the values' blue and the series' pink.
const WHITE: [u8; 3] = [255, 255, 255];
const BLUE: [u8; 3] = [146, 210, 255];
const PINK: [u8; 3] = [252, 138, 179];
/// The dark rim of a meter and its knob.
const RIM: u32 = 0xff16_0c18;

/// A span's or a bar's tone in those colours: headings and text white, labels a dimmer white, values blue, what
/// is fixed, late or a hitch pink; a colour of its own (the memory pools', the generated rate's) through `own`.
fn ink(tone: super::Tone, own: &mut impl FnMut([u8; 3]) -> u32) -> u32 {
    use super::Tone as T;
    match tone {
        T::Heading | T::Text => rgba(WHITE),
        T::Dim => rgba_at(WHITE, 165),
        T::Value | T::Now => rgba(BLUE),
        T::Fixed | T::Later => rgba(PINK),
        T::Rgb(c) => own(c),
    }
}

/// A tone's colour: the overlay's own ([`super::tone`]) with `classic`, else the menu's ([`ink`]).
fn paint(classic: bool, tone: super::Tone, own: &mut impl FnMut([u8; 3]) -> u32) -> u32 {
    match colours() {
        _ if !classic => ink(tone, own),
        Colours::Orange => rgba(orange(tone)),
        _ => rgba(super::tone(tone)),
    }
}

/// A frame bar's colour: in the orange colours the overlay's own (larp's blue bars, a hitch amber), else as
/// [`paint`].
fn bar_paint(classic: bool, tone: super::Tone, own: &mut impl FnMut([u8; 3]) -> u32) -> u32 {
    match colours() {
        Colours::Orange => rgba(super::tone(tone)),
        _ => paint(classic, tone, own),
    }
}

/// The performance panel in the corner laid out for an output of `width` x `height`: where the text panel would be
/// at its size before scaling ([`super::Look::corner`] at 1, [`super::size`], the corner's inset), its bands where it has them
/// and its spans on its grid, the values against its right edge; `None` if it does not fit or none shows.
pub(super) fn corner(width: u32, height: u32) -> Option<larp_imgui::PanelView> {
    use super::{Band, CELL_W, GLYPH_H, Look, copy, row_height, size, top};
    use larp_imgui::{Align, Font, PanelRect, PanelText, PanelView};
    let slot = super::SLOTS[super::Place::Corner as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
    let (_, panel) = slot.as_ref()?;
    // The text panel's size: scaled with the shown DPI as it is ([`copy::corner_scale`]), each edge and each text's
    // place on a whole pixel. With the overlay's own pixel font (the default) each glyph starts on a whole pixel and
    // each of its output pixels is lit whole or not at all, by whether the glyph covers half of it: sharp at any
    // scale (smoothing the coverage at 3/4 blurred it), the glyph as it is at a whole scale. With
    // `LARP_PANEL_FONT=ui` the text is the menu's font, its capitals' height on a whole pixel.
    let own_font = panel_font() == PanelFont::Pixel;
    let mono = panel_font() == PanelFont::Mono;
    let look = Look::corner(copy::corner_scale(height));
    let (w, h) = size(panel, &look);
    if look.px(w + 2 * copy::CORNER_INSET) > width || look.px(h + 2 * copy::CORNER_INSET) > height {
        return None;
    }
    let s = look.scale;
    let inset = (copy::CORNER_INSET as f32 * s).round();
    let x = |v: f32| (inset + v * s).round();
    let y = |v: f32| (inset + v * s).round();
    let mut view = PanelView { x0: x(0.0), y0: y(0.0), x1: x(w as f32), y1: y(h as f32), ..PanelView::default() };
    // The memory pools' colours (and the generated rate's), each new one the next of pink, blue and white, then
    // the same dimmer: the pools' bar and their rows (largest first in both) agree. The pools' remainder and the
    // heaps' free space stay dim.
    // With the overlay's own colours (`colours`: orange, the default, or blue) every pool's colour is the panel's own.
    let classic = classic_colours();
    let mut seen: Vec<([u8; 3], u32)> = Vec::new();
    let mut own = move |c: [u8; 3]| {
        if classic {
            return rgba(c);
        }
        if let Some(&(_, v)) = seen.iter().find(|(k, _)| *k == c) {
            return v;
        }
        let n = seen.iter().filter(|(_, v)| *v >> 24 != 70).count();
        let dim = c[0].abs_diff(c[2]) < 60 && c[1].abs_diff(c[2]) < 60;
        let v = if dim { rgba_at(WHITE, 70) } else { rgba_at([PINK, BLUE, WHITE][n % 3], if n < 3 { 255 } else { 150 }) };
        seen.push((c, v));
        v
    };
    let track = rgba_at(WHITE, 40);
    // The settings' line between rows (white at 0.09).
    let line = rgba_at(WHITE, 23);
    let mut rects: Vec<PanelRect> = Vec::new();
    // In output pixels, at least one across and high.
    let mut rect = |x0: f32, y0: f32, x1: f32, y1: f32, c: u32| {
        rects.push(PanelRect { x0, y0, x1: x1.max(x0 + 1.0), y1: y1.max(y0 + 1.0), rgba: c });
    };
    let margin = look.margin as f32;
    let (left, right) = (margin, (w - look.margin) as f32);
    let (lx, rx) = (x(left), x(right));
    let columns = u32::from(panel.columns);
    let (body_cap, head_cap) = ((BODY_CAP * s).round(), (HEAD_CAP * s).round());
    let mut texts = Vec::new();
    // Each row's top and height in whole output pixels, its height rounded once: rows of a kind are all as high,
    // and their text sits at the same place in each.
    // The orange colours: a line along the panel's top edge in larp's blue, as the frame bars.
    if colours() == Colours::Orange {
        rect(x(0.0), y(0.0), x(w as f32), y(0.0) + (2.0 * s).round().max(2.0), rgba(super::tone(super::Tone::Value)));
    }
    let mut oy = y(top(panel, &look) as f32);
    for (i, row) in panel.rows.iter().enumerate() {
        let rh = (row_height(&row.band, &look) as f32 * s).round();
        match &row.band {
            Band::Bars(bars) => {
                // A baseline, and the bars standing on it in slots of three (two of bar, one of gap).
                let base = oy + rh - 1.0;
                rect(lx, base, rx, oy + rh, track);
                let slot = (3.0 * s).round().max(2.0);
                let bw = (slot - 1.0).max(1.0);
                let shown = bars.len().min(((rx - lx) / slot) as usize);
                let mut bx = rx - shown as f32 * slot;
                for &(tall, t) in &bars[bars.len() - shown..] {
                    let bar = (f32::from(tall) * (rh - 2.0) / 255.0).round().max(if tall > 0 { 1.0 } else { 0.0 });
                    rect(bx, base - bar, bx + bw, base, bar_paint(classic, t, &mut own));
                    bx += slot;
                }
            }
            Band::Meter { parts, mark, thick } => {
                // As the series' sliders: the bar in a dark rim a pixel wide, its fill, and at the fill's end a knob a
                // little taller than the bar, rimmed the same.
                let th = (f32::from(*thick) * s).round().max(1.0);
                let t = oy + ((rh - th) / 2.0).floor();
                let b = t + th;
                // The overlay's own: the bar and its fill alone, no rim or knob.
                if !classic {
                    rect(lx - 1.0, t - 1.0, rx + 1.0, b + 1.0, RIM);
                }
                rect(lx, t, rx, b, track);
                let along = |v: u64| lx + (v as f32 * (rx - lx) / f32::from(u16::MAX)).floor();
                let mut from = 0u64;
                let mut knob: Option<(f32, u32)> = None;
                for &(len, c) in parts {
                    let next = (from + u64::from(len)).min(u64::from(u16::MAX));
                    let v = own(c);
                    rect(along(from), t, along(next), b, v);
                    if v >> 24 != 70 && next > from {
                        knob = Some((along(next), v | 0xff00_0000));
                    }
                    from = next;
                }
                if let Some((e, v)) = knob.filter(|_| !classic) {
                    let e = e.clamp(lx + 2.0, rx - 2.0);
                    rect(e - 3.0, t - 2.0, e + 1.0, b + 2.0, RIM);
                    rect(e - 2.0, t - 1.0, e, b + 1.0, v);
                }
                if let Some(mark) = mark {
                    let mx = along(u64::from(*mark)).min(rx - 1.0);
                    rect(mx, oy, mx + 1.0, oy + rh, rgba(WHITE));
                }
            }
            Band::Rule => {
                let at = oy + (rh / 2.0).floor();
                rect(lx, at, rx, at + 1.0, track);
            }
            _ => {
                // Text: a head row's first span large, the others on its baseline; a span that ends at the
                // panel's edge set against it; in a head row, a span after the first follows the one before.
                let head = row.band == Band::Head;
                let cap = if head { head_cap } else { body_cap };
                let base = oy + ((rh - cap) / 2.0).round() + cap;
                // As the settings' rows: a line under each, where the next row is text too.
                if colours() != Colours::Orange
                    && row.band == Band::Plain
                    && panel.rows.get(i + 1).is_some_and(|r| r.band == Band::Plain)
                {
                    rect(lx, oy + rh - 1.0, rx, oy + rh, line);
                }
                if own_font {
                    // As the overlay's own panel set them: on its grid of columns, in the middle of the row; in a
                    // head row the first span twice the size and the others on its baseline (14 of a glyph's 18
                    // rows down).
                    let rh_units = row_height(&row.band, &look);
                    let first = rh_units.saturating_sub(GLYPH_H * if head { 2 } else { 1 }) / 2;
                    for (n, span) in row.spans.iter().enumerate() {
                        let (big, top_units) = match (head, n) {
                            (true, 0) => (2u32, first),
                            (true, _) => (1, first + 14),
                            (false, _) => (1, first),
                        };
                        let against = u32::from(span.column) + span.text.chars().count() as u32 >= columns;
                        let label = n == 0 && !against && span.tone == super::Tone::Dim;
                        let colour = if label && !classic { rgba_at(WHITE, 235) } else { paint(classic, span.tone, &mut own) };
                        let k = s * big as f32;
                        let ty = (oy + top_units as f32 * s).round();
                        for (i, c) in span.text.chars().enumerate() {
                            let column = u32::from(span.column) + i as u32 * big;
                            if column + big > columns {
                                break;
                            }
                            if c == ' ' {
                                continue;
                            }
                            let gx0 = x(margin + (column * CELL_W + big) as f32);
                            let glyph = super::font::glyph(c);
                            let (gw, gh) = (glyph[0].len(), glyph.len());
                            let (pw, ph) = ((gw as f32 * k).round() as usize, (gh as f32 * k).round() as usize);
                            // The share of output pixel (px, py) the glyph's set pixels cover.
                            let cover = |px: usize, py: usize| {
                                let (u0, u1) = (px as f32 / k, (px + 1) as f32 / k);
                                let (v0, v1) = (py as f32 / k, (py + 1) as f32 / k);
                                let mut c = 0.0f32;
                                for gy in (v0 as usize)..gh.min(v1.ceil() as usize) {
                                    let tall = v1.min(gy as f32 + 1.0) - v0.max(gy as f32);
                                    for gx in (u0 as usize)..gw.min(u1.ceil() as usize) {
                                        if glyph[gy][gx] {
                                            c += tall * (u1.min(gx as f32 + 1.0) - u0.max(gx as f32));
                                        }
                                    }
                                }
                                c / ((u1 - u0) * (v1 - v0))
                            };
                            for py in 0..ph {
                                let mut from: Option<usize> = None;
                                for px in 0..=pw {
                                    let on = px < pw && cover(px, py) >= 0.5;
                                    match (on, from) {
                                        (true, None) => from = Some(px),
                                        (false, Some(a)) => {
                                            let y0 = ty + py as f32;
                                            rect(gx0 + a as f32, y0, gx0 + px as f32, y0 + 1.0, colour);
                                            from = None;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    oy += rh;
                    continue;
                }
                for (n, span) in row.spans.iter().enumerate() {
                    let chars = span.text.chars().count() as u32;
                    let big = head && n == 0;
                    let against = u32::from(span.column) + chars >= columns;
                    let (px, align) = if against {
                        (rx, Align::Right)
                    } else if head && n > 0 {
                        (6.0 * s, Align::After)
                    } else {
                        (x(margin + f32::from(span.column) * CELL_W as f32), Align::Left)
                    };
                    // A row's label white, as the settings' are; the rest in its tone.
                    let label = n == 0 && !against && span.tone == super::Tone::Dim;
                    texts.push(PanelText {
                        text: span.text.clone(),
                        x: px,
                        baseline: base,
                        cap: if big { head_cap } else { body_cap },
                        rgba: if label && !classic { rgba_at(WHITE, 235) } else { paint(classic, span.tone, &mut own) },
                        font: if mono { Font::Mono } else if big { Font::Head } else { Font::Bold },
                        align,
                    });
                }
            }
        }
        oy += rh;
    }
    view.y1 = oy + (margin * s).round();
    view.rects = rects;
    view.texts = texts;
    Some(view)
}
