//! Reflex on Vulkan (`VK_NV_low_latency2`): what `larp-gpu`'s `reflex.rs` asks of NVAPI on
//! D3D12 (`NvAPI_D3D_SetSleepMode`, `NvAPI_D3D_Sleep`, `NvAPI_D3D_SetLatencyMarker`), asked of a
//! swap chain instead, since Vulkan's low latency mode is the swap chain's.
//!
//! - [`Swapchain::set_low_latency`] is the sleep mode; the swap chain keeps it across a resize.
//! - [`Swapchain::latency_sleep`] is the sleep before a game tick: the driver signals a timeline
//!   of the swap chain's when the frame may begin, and the call waits for it.
//! - [`Swapchain::latency_marker`] marks where a frame's simulation, submission and present begin
//!   and end, by the frame's number. [`Swapchain::present_frame`] gives that number to the
//!   present (`VK_KHR_present_id`) and to its submission, so the driver ties the markers to the
//!   picture.
//!
//! Where the device has no `VK_NV_low_latency2` (any card but NVIDIA's, or a driver without it)
//! each is nothing, as on D3D12 where NVAPI is not there: the mode reads as off and nothing
//! sleeps.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;

use crate::device::Device;
use crate::error::{Result, vk_err};
use crate::fence::Fence;
use crate::swapchain::Swapchain;

/// The low latency mode (`NV_SET_SLEEP_MODE_PARAMS`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LowLatency {
    pub on: bool,
    /// The card's clocks kept up while it waits for the CPU.
    pub boost: bool,
    /// The shortest time between frames, in microseconds: a frame cap (0 for none).
    pub minimum_interval_us: u32,
}

/// Where in a frame a marker stands (`NV_LATENCY_MARKER_TYPE`; Vulkan's numbers are the same for
/// these).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatencyMarker {
    SimulationStart,
    SimulationEnd,
    SubmitStart,
    SubmitEnd,
    PresentStart,
    PresentEnd,
    InputSample,
}

impl LatencyMarker {
    fn raw(self) -> vk::LatencyMarkerNV {
        use vk::LatencyMarkerNV as M;
        match self {
            Self::SimulationStart => M::SIMULATION_START,
            Self::SimulationEnd => M::SIMULATION_END,
            Self::SubmitStart => M::RENDERSUBMIT_START,
            Self::SubmitEnd => M::RENDERSUBMIT_END,
            Self::PresentStart => M::PRESENT_START,
            Self::PresentEnd => M::PRESENT_END,
            Self::InputSample => M::INPUT_SAMPLE,
        }
    }
}

/// A swap chain's low latency state.
pub(crate) struct Latency {
    /// The extension's functions, where the device has it.
    loader: Option<ash::nv::low_latency2::Device>,
    mode: LowLatency,
    /// The timeline the driver signals at the end of a sleep, and the sleeps so far.
    sleep: Option<Arc<Fence>>,
    slept: u64,
    /// The last frame number given to a present (they must grow).
    presented: u64,
}

impl Latency {
    pub(crate) fn new(device: &Device) -> Self {
        let loader = device
            .caps
            .low_latency
            .then(|| ash::nv::low_latency2::Device::new(&device.instance, &device.raw));
        Self {
            loader,
            mode: LowLatency::default(),
            sleep: None,
            slept: 0,
            presented: 0,
        }
    }

    /// Whether swap chains are made with the low latency mode allowed.
    pub(crate) fn on_device(&self) -> bool {
        self.loader.is_some()
    }

    /// Gives the mode again to a swap chain made anew.
    pub(crate) fn remade(&self, swapchain: vk::SwapchainKHR) -> Result<()> {
        if self.loader.is_some() && self.mode != LowLatency::default() {
            self.apply(swapchain, self.mode)?;
        }
        Ok(())
    }

    fn apply(&self, swapchain: vk::SwapchainKHR, mode: LowLatency) -> Result<()> {
        let Some(loader) = &self.loader else {
            return Ok(());
        };
        let info = vk::LatencySleepModeInfoNV::default()
            .low_latency_mode(mode.on)
            .low_latency_boost(mode.on && mode.boost)
            .minimum_interval_us(mode.minimum_interval_us);
        unsafe { loader.set_latency_sleep_mode(swapchain, Some(&info)) }
            .map_err(vk_err("vkSetLatencySleepModeNV"))
    }

    /// The present id for a present of frame `frame`: none without the extension, for frame 0,
    /// or for a number not past the last one given.
    pub(crate) fn present_id(&mut self, frame: u64) -> Option<u64> {
        self.loader.as_ref()?;
        if frame <= self.presented {
            return None;
        }
        self.presented = frame;
        Some(frame)
    }
}

impl Swapchain {
    /// Whether the device has Reflex's low latency mode (`VK_NV_low_latency2`).
    pub fn has_low_latency(&self) -> bool {
        self.latency.on_device()
    }

    /// `NvAPI_D3D_SetSleepMode`: whether the mode was given (false where the device has none).
    pub fn set_low_latency(&mut self, mode: LowLatency) -> Result<bool> {
        if !self.latency.on_device() {
            return Ok(false);
        }
        // With no swap chain (a minimized window) the mode is given to the next one made.
        if self.raw != vk::SwapchainKHR::null() {
            self.latency.apply(self.raw, mode)?;
        }
        self.latency.mode = mode;
        Ok(true)
    }

    /// The mode last given (off where the device has none).
    pub fn low_latency(&self) -> LowLatency {
        self.latency.mode
    }

    /// `NvAPI_D3D_Sleep`: waits for as long as the driver says, up to `timeout`, before a frame
    /// begins. False where nothing slept (no mode on, or the device has none).
    pub fn latency_sleep(&mut self, timeout: Option<Duration>) -> Result<bool> {
        match self.latency_sleep_begin()? {
            Some((sleep, value)) => sleep.wait(value, timeout),
            None => Ok(false),
        }
    }

    /// [`Swapchain::latency_sleep`]'s first half, for a caller that must not hold the swap chain
    /// while it waits (its presents go on meanwhile): the sleep asked of the driver, and the
    /// timeline and value the driver signals when it ends. None where nothing sleeps.
    pub fn latency_sleep_begin(&mut self) -> Result<Option<(Arc<Fence>, u64)>> {
        let Some(loader) = &self.latency.loader else {
            return Ok(None);
        };
        if !self.latency.mode.on || self.raw == vk::SwapchainKHR::null() {
            return Ok(None);
        }
        if self.latency.sleep.is_none() {
            self.latency.sleep = Some(Arc::new(Fence::new(&self.device, 0)?));
        }
        let sleep = self.latency.sleep.clone().expect("made above");
        let value = self.latency.slept + 1;
        let info = vk::LatencySleepInfoNV::default()
            .signal_semaphore(sleep.raw)
            .value(value);
        unsafe { loader.latency_sleep(self.raw, &info) }.map_err(vk_err("vkLatencySleepNV"))?;
        self.latency.slept = value;
        Ok(Some((sleep, value)))
    }

    /// `NvAPI_D3D_SetLatencyMarker` of frame `frame` (the number its present is given,
    /// [`Swapchain::present_frame`]). Nothing where the device has no low latency mode.
    pub fn latency_marker(&self, frame: u64, marker: LatencyMarker) {
        let Some(loader) = &self.latency.loader else {
            return;
        };
        if self.raw == vk::SwapchainKHR::null() {
            return;
        }
        let info = vk::SetLatencyMarkerInfoNV::default()
            .present_id(frame)
            .marker(marker.raw());
        unsafe { loader.set_latency_marker(self.raw, &info) };
    }
}
