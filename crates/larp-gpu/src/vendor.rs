//! The host card's maker, for what only NVIDIA's cards have (DLSS frame
//! generation): on another card the frame generator falls back to AMD's FSR
//! (`crate::dlssfg`). Decided once, when the host device is made
//! ([`at_device`]). After larp-dilih 1.2.3's module of the same name
//! (GPL-3.0-or-later), its card's maker alone: the wave-size and
//! shader-compiler choices it also makes are not taken.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};


pub const NVIDIA: u32 = 0x10DE;
pub const AMD: u32 = 0x1002;
pub const INTEL: u32 = 0x8086;

/// The host card's PCI vendor id; 0 until the device is made or where it
/// cannot be asked.
static VENDOR: AtomicU32 = AtomicU32::new(0);

/// The maker's name for vendor id `id`.
pub fn name(id: u32) -> &'static str {
    match id {
        NVIDIA => "NVIDIA",
        AMD => "AMD",
        INTEL => "Intel",
        0x1414 => "Microsoft (software)",
        0 => "unknown",
        _ => "other",
    }
}

/// The host card's PCI vendor id (0: not known).
pub fn vendor() -> u32 {
    VENDOR.load(Relaxed)
}

/// The host device is made: notes its card's maker.
pub(crate) fn at_device(device: &crate::gpu::Device) {
    let (vendor, id) = (device.vendor(), device.vk().props.device_id);
    VENDOR.store(vendor, Relaxed);
    tracing::info!("host GPU: {} (vendor {vendor:#06x}, device {id:#06x})", name(vendor));
}
