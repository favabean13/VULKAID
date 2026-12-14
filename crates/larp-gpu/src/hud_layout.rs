//! Minimap placement and scale on a native ultrawide output, applied before
//! HUD composition (gamingwithhomie/larp 1558f093c by Kassadd, GPL-3.0-or-later).
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static EDGES: AtomicBool = AtomicBool::new(false);
static SCALE: AtomicU32 = AtomicU32::new(1.0f32.to_bits());

pub fn ask_placement(value: f64) {
    EDGES.store(value == 1.0, Ordering::Relaxed);
}

pub fn ask_scale(value: f64) {
    let value = if value.is_finite() { value.clamp(0.5, 1.5) as f32 } else { 1.0 };
    SCALE.store(value.to_bits(), Ordering::Relaxed);
}

/// On a native ultrawide output (`larp_core::NATIVE_OUTPUT`) with the radar
/// at the screen's edge or not at 100%. (Upstream's experimental virtual HUD,
/// `LARP_EXPERIMENTAL_VIRTUAL_HUD`, is not ported.)
pub(crate) fn active() -> bool {
    larp_core::NATIVE_OUTPUT.get().is_some()
        && (EDGES.load(Ordering::Relaxed) || f32::from_bits(SCALE.load(Ordering::Relaxed)) != 1.0)
}

/// Virtual dimensions used for layout. A larger virtual surface makes the
/// authored UI proportionally smaller when the title maps it to the output.
/// The centered mode uses the 16:9 authored stage, while the edge mode
/// spans the actual output aspect ratio.
pub(crate) fn virtual_size(output: (u32, u32), edges: bool, scale: f32) -> Option<(u32, u32)> {
    let (width, height) = output;
    if width == 0 || height == 0 || !scale.is_finite() || !(0.5..=1.5).contains(&scale) {
        return None;
    }
    let base_height = 2160.0_f64 / f64::from(scale);
    let base_width = if edges {
        base_height * f64::from(width) / f64::from(height)
    } else {
        base_height * 16.0 / 9.0
    };
    if base_width > 16384.0 || base_height > 16384.0 {
        return None;
    }
    Some((base_width.round() as u32, base_height.round() as u32))
}

pub(crate) fn viewport(
    original: crate::d3d12::D3D12_VIEWPORT,
    minimap: bool,
) -> Option<crate::d3d12::D3D12_VIEWPORT> {
    if !active() { return None; }
    let &(width, height) = larp_core::NATIVE_OUTPUT.get()?;
    let (stage_width, stage_height) = virtual_size((width, height), false, 1.0)?;
    let ratio = (height as f32 * stage_width as f32) / (width as f32 * stage_height as f32);
    let scale = if minimap { f32::from_bits(SCALE.load(Ordering::Relaxed)) } else { 1.0 };
    let edges = minimap && EDGES.load(Ordering::Relaxed);
    virtual_size((width, height), edges, scale)?;
    let left = if edges { 0.0 } else { 1920.0 * (1.0 - ratio) };
    Some(crate::d3d12::D3D12_VIEWPORT {
        TopLeftX: left,
        TopLeftY: 2160.0 * (1.0 - scale),
        Width: 3840.0 * ratio * scale,
        Height: 2160.0 * scale,
        ..original
    })
}

#[cfg(test)]
mod tests {
    use super::virtual_size;

    #[test]
    fn virtual_dimensions_preserve_layout_across_aspects_and_scales() {
        assert_eq!(virtual_size((3440, 1440), false, 1.0), Some((3840, 2160)));
        assert_eq!(virtual_size((3440, 1440), true, 1.0), Some((5160, 2160)));
        assert_eq!(virtual_size((3440, 1440), true, 0.75), Some((6880, 2880)));
        assert_eq!(virtual_size((5120, 1440), true, 1.0), Some((7680, 2160)));
        assert_eq!(virtual_size((2560, 1440), true, 1.0), Some((3840, 2160)));
        assert_eq!(virtual_size((0, 1440), true, 1.0), None);
        assert_eq!(virtual_size((3440, 1440), true, f32::NAN), None);
        assert_eq!(virtual_size((16384, 360), true, 0.5), None);
    }
}
