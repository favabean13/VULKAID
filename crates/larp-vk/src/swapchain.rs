//! Window surfaces and swap chains: what DXGI's swap chain does for the layer's presents.
//!
//! The shape follows DXGI's: [`Swapchain::back_buffer`] is `GetCurrentBackBufferIndex` with
//! `GetBuffer` (the image is acquired then), the caller records its copy or draws into it in
//! [`State::Present`](crate::State::Present) and out again, and [`Swapchain::present`] is
//! `ExecuteCommandLists` with `Present`: the lists run once the image is the swap chain's to
//! give, and the image is shown once they have run.
//!
//! - `DXGI_PRESENT_ALLOW_TEARING` at interval 0 is the immediate present mode (else mailbox,
//!   else FIFO); interval 1 is FIFO.
//! - HDR10 (`SetColorSpace1(RGB_FULL_G2084_NONE_P2020)`) is a swap chain in
//!   `HDR10_ST2084_EXT`'s color space, `SetHDRMetaData` [`Swapchain::set_hdr_metadata`].
//! - The frame latency waitable object is [`Swapchain::wait_frames`]: the presents in the air
//!   are counted on a timeline of the swap chain's own.
//! - Reflex's low latency mode, its sleep and its markers are the swap chain's
//!   (`crate::latency`); [`Swapchain::present_frame`] gives a present its frame's number.
//! - Unlike DXGI's, the buffers have the window's size where the system says so (Windows,
//!   X11): a picture of another size is drawn to [`Swapchain::extent`], scaled.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;

use crate::device::{Device, Queue, QueueKind};
use crate::error::{Error, Result, vk_err};
use crate::fence::Fence;
use crate::latency::Latency;
use crate::list::{Barrier, List, State};
use crate::memory::{ImageDesc, Texture};

/// A window's surface (or a headless one).
pub struct Surface {
    /// Kept: the instance must outlive its surfaces.
    _device: Arc<Device>,
    loader: ash::khr::surface::Instance,
    pub raw: vk::SurfaceKHR,
}

impl Surface {
    /// The surface of a window, for a device made with [`DeviceOptions::for_display`]
    /// (`crate::DeviceOptions`).
    ///
    /// # Safety
    ///
    /// The handles must name a live window of that display, which outlives the surface.
    pub unsafe fn of_window(
        device: &Arc<Device>,
        display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
    ) -> Result<Self> {
        let raw = unsafe {
            ash_window::create_surface(&device.entry, &device.instance, display, window, None)
        }
        .map_err(vk_err("vkCreate*SurfaceKHR"))?;
        Ok(Self::from_raw(device, raw))
    }

    /// The surface of a Win32 window (`HWND`) of module `hinstance`.
    ///
    /// # Safety
    ///
    /// As [`Surface::of_window`]'s.
    pub unsafe fn of_win32(
        device: &Arc<Device>,
        hwnd: std::num::NonZeroIsize,
        hinstance: Option<std::num::NonZeroIsize>,
    ) -> Result<Self> {
        let mut handle = raw_window_handle::Win32WindowHandle::new(hwnd);
        handle.hinstance = hinstance;
        unsafe {
            Self::of_window(
                device,
                raw_window_handle::RawDisplayHandle::Windows(
                    raw_window_handle::WindowsDisplayHandle::new(),
                ),
                raw_window_handle::RawWindowHandle::Win32(handle),
            )
        }
    }

    /// A surface of no window, for a device made with `DeviceOptions::headless`.
    pub fn headless(device: &Arc<Device>) -> Result<Self> {
        let loader = ash::ext::headless_surface::Instance::new(&device.entry, &device.instance);
        let raw = unsafe {
            loader.create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
        }
        .map_err(vk_err("vkCreateHeadlessSurfaceEXT"))?;
        Ok(Self::from_raw(device, raw))
    }

    fn from_raw(device: &Arc<Device>, raw: vk::SurfaceKHR) -> Self {
        Self {
            _device: device.clone(),
            loader: ash::khr::surface::Instance::new(&device.entry, &device.instance),
            raw,
        }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { self.loader.destroy_surface(self.raw, None) };
    }
}

/// What a swap chain is asked to be (`DXGI_SWAP_CHAIN_DESC1`'s part that matters here).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapchainDesc {
    pub width: u32,
    pub height: u32,
    /// `B8G8R8A8_UNORM`, `R8G8B8A8_UNORM`, `A2B10G10R10_UNORM_PACK32` (HDR10's) or
    /// `R16G16B16A16_SFLOAT`; what the surface does not have is presented as
    /// `B8G8R8A8_UNORM` (see [`Swapchain::desc`]).
    pub format: vk::Format,
    pub buffers: u32,
    /// Presents that the screen's refresh does not hold (`ALLOW_TEARING` at interval 0).
    pub tearing: bool,
    /// HDR10: ST 2084 over BT.2020 (with `A2B10G10R10_UNORM_PACK32`).
    pub hdr10: bool,
}

/// A swap chain's image.
pub struct BackBuffer {
    device: Arc<Device>,
    raw: vk::Image,
    desc: ImageDesc,
}

impl Texture for BackBuffer {
    fn image(&self) -> vk::Image {
        self.raw
    }
    fn desc(&self) -> &ImageDesc {
        &self.desc
    }
    fn device(&self) -> &Arc<Device> {
        &self.device
    }
}

pub struct Swapchain {
    pub(crate) device: Arc<Device>,
    surface: Arc<Surface>,
    loader: ash::khr::swapchain::Device,
    hdr: Option<ash::ext::hdr_metadata::Device>,
    pub(crate) raw: vk::SwapchainKHR,
    /// Reflex's low latency mode (`crate::latency`).
    pub(crate) latency: Latency,
    /// What was asked, and what was made of it (format, extent, HDR as the surface has them).
    asked: SwapchainDesc,
    made: SwapchainDesc,
    images: Vec<BackBuffer>,
    /// Semaphores the acquires signal, with the timeline value of the submission that waits
    /// on each (it is free once that has run).
    acquired: Vec<(vk::Semaphore, u64)>,
    next: usize,
    /// One per image: what its present waits on.
    rendered: Vec<vk::Semaphore>,
    /// The image acquired and not yet presented, with its acquire semaphore.
    current: Option<(u32, usize)>,
    /// Presents' submissions, counted.
    timeline: Fence,
    submitted: u64,
    /// One per image until its first present: its move from no layout to presentable, run in
    /// that present's submission ahead of the caller's lists (an image may be used, its layout
    /// moved included, only once acquired).
    first: Vec<Option<List>>,
    /// The first moves submitted, kept until the swap chain is retired.
    spent: Vec<List>,
}

impl Swapchain {
    pub fn new(device: &Arc<Device>, surface: &Arc<Surface>, desc: SwapchainDesc) -> Result<Self> {
        if !device.caps.swapchain {
            return Err(Error::Other(
                "a swap chain, on a device made without surface extensions".into(),
            ));
        }
        let queue = device.queue(QueueKind::Graphics);
        let presents = unsafe {
            surface.loader.get_physical_device_surface_support(
                device.physical,
                queue.family,
                surface.raw,
            )
        }
        .map_err(vk_err("vkGetPhysicalDeviceSurfaceSupportKHR"))?;
        if !presents {
            return Err(Error::Other(
                "the graphics queue's family cannot present to the surface".into(),
            ));
        }
        let mut s = Self {
            device: device.clone(),
            surface: surface.clone(),
            loader: ash::khr::swapchain::Device::new(&device.instance, &device.raw),
            hdr: device
                .caps
                .hdr_metadata
                .then(|| ash::ext::hdr_metadata::Device::new(&device.instance, &device.raw)),
            raw: vk::SwapchainKHR::null(),
            latency: Latency::new(device),
            asked: desc,
            made: desc,
            images: Vec::new(),
            acquired: Vec::new(),
            next: 0,
            rendered: Vec::new(),
            current: None,
            timeline: Fence::new(device, 0)?,
            submitted: 0,
            first: Vec::new(),
            spent: Vec::new(),
        };
        s.make(desc)?;
        Ok(s)
    }

    /// The swap chain as made: its buffers' format and size, and whether it is in HDR10.
    pub fn desc(&self) -> SwapchainDesc {
        self.made
    }

    pub fn extent(&self) -> vk::Extent2D {
        vk::Extent2D {
            width: self.made.width,
            height: self.made.height,
        }
    }

    /// (Re)makes the swap chain for `desc`, the old one retired into it.
    fn make(&mut self, desc: SwapchainDesc) -> Result<()> {
        let device = self.device.clone();
        let d = &device;
        let sl = &self.surface.loader;
        let surface = self.surface.raw;
        let caps = unsafe { sl.get_physical_device_surface_capabilities(d.physical, surface) }
            .map_err(vk_err("vkGetPhysicalDeviceSurfaceCapabilitiesKHR"))?;
        let formats = unsafe { sl.get_physical_device_surface_formats(d.physical, surface) }
            .map_err(vk_err("vkGetPhysicalDeviceSurfaceFormatsKHR"))?;
        let modes = unsafe { sl.get_physical_device_surface_present_modes(d.physical, surface) }
            .map_err(vk_err("vkGetPhysicalDeviceSurfacePresentModesKHR"))?;

        let has = |f: vk::Format, cs: vk::ColorSpaceKHR| {
            formats.iter().any(|s| s.format == f && s.color_space == cs)
        };
        let hdr10 = vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        let srgb = vk::ColorSpaceKHR::SRGB_NONLINEAR;
        let (format, space) = if desc.hdr10
            && d.caps.color_spaces
            && has(vk::Format::A2B10G10R10_UNORM_PACK32, hdr10)
        {
            (vk::Format::A2B10G10R10_UNORM_PACK32, hdr10)
        } else if has(desc.format, srgb) {
            (desc.format, srgb)
        } else if let Some(f) = formats.iter().find(|f| {
            f.color_space == srgb
                && matches!(
                    f.format,
                    vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
                )
        }) {
            (f.format, srgb)
        } else {
            let f = formats
                .first()
                .ok_or_else(|| Error::Other("a surface of no formats".into()))?;
            (f.format, f.color_space)
        };
        if desc.hdr10 && space != hdr10 {
            tracing::warn!(
                "swap chain: HDR10 asked for, but the surface has no HDR10; presenting SDR"
            );
        }
        let mode = if desc.tearing {
            [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX]
                .into_iter()
                .find(|m| modes.contains(m))
                .unwrap_or(vk::PresentModeKHR::FIFO)
        } else {
            vk::PresentModeKHR::FIFO
        };
        let extent = if caps.current_extent.width == u32::MAX {
            vk::Extent2D {
                width: desc
                    .width
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: desc
                    .height
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        } else {
            caps.current_extent
        };
        if extent.width == 0 || extent.height == 0 {
            // A minimized window: none can be made until it is shown again. The old one goes,
            // and `back_buffer` has none to give (DXGI's occluded present) until one is made.
            if self.raw != vk::SwapchainKHR::null() {
                self.retire();
            }
            return Ok(());
        }
        let mut count = desc.buffers.max(caps.min_image_count);
        if caps.max_image_count != 0 {
            count = count.min(caps.max_image_count);
        }
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|a| caps.supported_composite_alpha.contains(*a))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE);
        let usage = (vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::STORAGE)
            & caps.supported_usage_flags;
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(count)
            .image_format(format)
            .image_color_space(space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .composite_alpha(alpha)
            .present_mode(mode)
            .clipped(true)
            .old_swapchain(self.raw);
        let mut latency = vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true);
        let info = if self.latency.on_device() {
            info.push_next(&mut latency)
        } else {
            info
        };
        let info = if caps
            .supported_transforms
            .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
        {
            info.pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
        } else {
            info.pre_transform(caps.current_transform)
        };
        let raw = unsafe { self.loader.create_swapchain(&info, None) }
            .map_err(vk_err("vkCreateSwapchainKHR"))?;
        self.retire();
        self.raw = raw;
        self.latency.remade(raw)?;
        let images = unsafe { self.loader.get_swapchain_images(raw) }
            .map_err(vk_err("vkGetSwapchainImagesKHR"))?;
        let desc_of = ImageDesc {
            dim: vk::ImageType::TYPE_2D,
            format,
            width: extent.width,
            height: extent.height,
            depth_or_layers: 1,
            mips: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: true,
            depth_stencil: false,
            unordered_access: usage.contains(vk::ImageUsageFlags::STORAGE),
            shader_resource: usage.contains(vk::ImageUsageFlags::SAMPLED),
        };
        self.images = images
            .into_iter()
            .map(|raw| BackBuffer {
                device: d.clone(),
                raw,
                desc: desc_of,
            })
            .collect();
        let semaphore = || unsafe {
            d.raw
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .map_err(vk_err("vkCreateSemaphore"))
        };
        for _ in 0..=self.images.len() {
            self.acquired.push((semaphore()?, 0));
        }
        for _ in 0..self.images.len() {
            self.rendered.push(semaphore()?);
        }
        self.made = SwapchainDesc {
            width: extent.width,
            height: extent.height,
            format,
            buffers: self.images.len() as u32,
            tearing: mode != vk::PresentModeKHR::FIFO,
            hdr10: space == hdr10,
        };
        tracing::info!(made = ?self.made, ?mode, ?space, "swap chain: made");

        // DXGI's buffers start out presentable: so do these, from their first present on (the
        // move is in its submission, once the image is acquired).
        self.spent.clear();
        self.first = self
            .images
            .iter()
            .map(|b| {
                let mut list = List::new(d, QueueKind::Graphics)?;
                list.begin()?;
                list.barrier(&[Barrier::Image {
                    image: b,
                    before: State::Undefined,
                    after: State::Present,
                    mips: None,
                    layers: None,
                }]);
                list.end()?;
                Ok(Some(list))
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    /// Waits for every present's submission, and destroys the swap chain's semaphores and the
    /// swap chain (a new one made from it has taken it over).
    fn retire(&mut self) {
        let _ = self.timeline.wait(self.submitted, None);
        let d = &self.device.raw;
        // (the presents themselves may still wait on their semaphores: the queue finishes them)
        let _ = unsafe { d.queue_wait_idle_locked(self.device.queue(QueueKind::Graphics)) };
        for (s, _) in self.acquired.drain(..) {
            unsafe { d.destroy_semaphore(s, None) };
        }
        for s in self.rendered.drain(..) {
            unsafe { d.destroy_semaphore(s, None) };
        }
        if self.raw != vk::SwapchainKHR::null() {
            unsafe { self.loader.destroy_swapchain(self.raw, None) };
            self.raw = vk::SwapchainKHR::null();
        }
        self.images.clear();
        self.first.clear();
        self.spent.clear();
        self.current = None;
        self.next = 0;
    }

    /// `ResizeBuffers`: the swap chain made again for another size or format (the window's
    /// size where the system gives it).
    pub fn resize(&mut self, width: u32, height: u32, format: vk::Format) -> Result<()> {
        let desc = SwapchainDesc {
            width,
            height,
            format,
            ..self.asked
        };
        self.asked = desc;
        self.make(desc)
    }

    /// `SetColorSpace1`: the swap chain made again in HDR10 (ST 2084 over BT.2020) or not.
    pub fn set_hdr10(&mut self, on: bool) -> Result<()> {
        if self.asked.hdr10 == on {
            return Ok(());
        }
        self.asked.hdr10 = on;
        self.make(self.asked)
    }

    /// The present mode changed: presents that do not wait for the screen (`Present` at
    /// interval 0) or that do (interval 1 and up). Made again only when it changes.
    pub fn set_tearing(&mut self, on: bool) -> Result<()> {
        if self.asked.tearing == on {
            return Ok(());
        }
        self.asked.tearing = on;
        self.make(self.asked)
    }

    /// `GetCurrentBackBufferIndex` and `GetBuffer`: the image the next present shows, which
    /// the swap chain gives now (it may wait for one). `None`: the swap chain no longer fits
    /// the window; [`Swapchain::resize`] it.
    pub fn back_buffer(&mut self) -> Result<Option<(u32, &BackBuffer)>> {
        if let Some((index, _)) = self.current {
            return Ok(Some((index, &self.images[index as usize])));
        }
        // None made (the window is minimized).
        if self.raw == vk::SwapchainKHR::null() {
            return Ok(None);
        }
        let slot = self.next;
        let (semaphore, used) = self.acquired[slot];
        // The semaphore is free once the submission that waited on it has run.
        self.timeline.wait(used, None)?;
        let got = unsafe {
            self.loader
                .acquire_next_image(self.raw, u64::MAX, semaphore, vk::Fence::null())
        };
        let index = match got {
            Ok((index, _suboptimal)) => index,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(None),
            Err(e) => return Err(vk_err("vkAcquireNextImageKHR")(e)),
        };
        self.next = (slot + 1) % self.acquired.len();
        self.current = Some((index, slot));
        Ok(Some((index, &self.images[index as usize])))
    }

    /// `ExecuteCommandLists` of `lists` on the graphics queue, with `signals` after, and
    /// `Present`: the lists wait for the back buffer, the present for them. `Ok(false)`: the
    /// swap chain no longer fits the window (the frame may not have been shown); resize it.
    pub fn present(
        &mut self,
        lists: &[vk::CommandBuffer],
        signals: &[(&Fence, u64)],
    ) -> Result<bool> {
        self.present_frame(lists, signals, 0)
    }

    /// [`Swapchain::present`] of frame `frame`, the number Reflex's markers name it by
    /// ([`Swapchain::latency_marker`]): the present and its submission carry it where the
    /// device has the low latency mode. Numbers must grow; 0, or one not past the last, is none.
    pub fn present_frame(
        &mut self,
        lists: &[vk::CommandBuffer],
        signals: &[(&Fence, u64)],
        frame: u64,
    ) -> Result<bool> {
        self.present_after(lists, &[], signals, frame)
    }

    /// [`Swapchain::present_frame`] once each `(fence, value)` of `waits` is reached as well (the
    /// work of another queue, or of submissions of its own, that drew the frame).
    pub fn present_after(
        &mut self,
        lists: &[vk::CommandBuffer],
        waits: &[(&Fence, u64)],
        signals: &[(&Fence, u64)],
        frame: u64,
    ) -> Result<bool> {
        let id = self.latency.present_id(frame);
        let Some((index, slot)) = self.current.take() else {
            return Err(Error::Other("a present without a back buffer".into()));
        };
        let d = &self.device;
        self.submitted += 1;
        self.acquired[slot].1 = self.submitted;
        let mut wait_infos = Vec::with_capacity(waits.len() + 1);
        wait_infos.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.acquired[slot].0)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        );
        wait_infos.extend(waits.iter().map(|(f, v)| {
            vk::SemaphoreSubmitInfo::default()
                .semaphore(f.raw)
                .value(*v)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        }));
        let mut signal_infos: Vec<_> = signals
            .iter()
            .map(|(f, v)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(f.raw)
                    .value(*v)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            })
            .collect();
        signal_infos.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.timeline.raw)
                .value(self.submitted)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        );
        signal_infos.push(
            vk::SemaphoreSubmitInfo::default()
                .semaphore(self.rendered[index as usize])
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
        );
        // (the image's move to presentable first, at its first present)
        let first = self.first.get_mut(index as usize).and_then(Option::take);
        let list_infos: Vec<_> = first
            .iter()
            .map(|l| l.raw)
            .chain(lists.iter().copied())
            .map(|c| vk::CommandBufferSubmitInfo::default().command_buffer(c))
            .collect();
        self.spent.extend(first);
        let mut submitted_id =
            vk::LatencySubmissionPresentIdNV::default().present_id(id.unwrap_or(0));
        let mut submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&wait_infos)
            .command_buffer_infos(&list_infos)
            .signal_semaphore_infos(&signal_infos);
        if id.is_some() {
            submit = submit.push_next(&mut submitted_id);
        }
        let queue = d.queue(QueueKind::Graphics);
        let _held = queue.lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { d.raw.queue_submit2(queue.raw, &[submit], vk::Fence::null()) }
            .map_err(vk_err("vkQueueSubmit2"))?;
        let swapchains = [self.raw];
        let indices = [index];
        let waits = [self.rendered[index as usize]];
        let ids = [id.unwrap_or(0)];
        let mut present_id = vk::PresentIdKHR::default().present_ids(&ids);
        let mut info = vk::PresentInfoKHR::default()
            .wait_semaphores(&waits)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if id.is_some() {
            info = info.push_next(&mut present_id);
        }
        match unsafe { self.loader.queue_present(queue.raw, &info) } {
            Ok(false) => Ok(true),
            // suboptimal: shown, but made again would fit better
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(false),
            Err(e) => Err(vk_err("vkQueuePresentKHR")(e)),
        }
    }

    /// The frame latency waitable object: waits until at most `frames` presents are in the
    /// air; whether they were within `timeout`.
    pub fn wait_frames(&self, frames: u32, timeout: Option<Duration>) -> Result<bool> {
        let reached = self.submitted.saturating_sub(u64::from(frames));
        self.timeline.wait(reached, timeout)
    }

    /// `SetHDRMetaData` of HDR10's mastering display (`DXGI_HDR_METADATA_HDR10`'s values, in
    /// its units: primaries in 0.00002, luminances in nits but the minimum's 0.0001 nits).
    /// Nothing where the device has no `VK_EXT_hdr_metadata` or the swap chain is not HDR10.
    pub fn set_hdr_metadata(&self, m: &Hdr10Metadata) {
        let Some(hdr) = &self.hdr else { return };
        if !self.made.hdr10 || self.raw == vk::SwapchainKHR::null() {
            return;
        }
        let xy = |p: [u16; 2]| vk::XYColorEXT {
            x: f32::from(p[0]) * 0.00002,
            y: f32::from(p[1]) * 0.00002,
        };
        let data = vk::HdrMetadataEXT::default()
            .display_primary_red(xy(m.red))
            .display_primary_green(xy(m.green))
            .display_primary_blue(xy(m.blue))
            .white_point(xy(m.white))
            .max_luminance(m.max_mastering_luminance as f32)
            .min_luminance(m.min_mastering_luminance as f32 * 0.0001)
            .max_content_light_level(f32::from(m.max_content_light_level))
            .max_frame_average_light_level(f32::from(m.max_frame_average_light_level));
        unsafe { hdr.set_hdr_metadata(&[self.raw], &[data]) };
    }
}

/// `DXGI_HDR_METADATA_HDR10`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hdr10Metadata {
    pub red: [u16; 2],
    pub green: [u16; 2],
    pub blue: [u16; 2],
    pub white: [u16; 2],
    pub max_mastering_luminance: u32,
    pub min_mastering_luminance: u32,
    pub max_content_light_level: u16,
    pub max_frame_average_light_level: u16,
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        self.retire();
    }
}

trait WaitIdle {
    unsafe fn queue_wait_idle_locked(&self, queue: &Queue) -> ash::prelude::VkResult<()>;
}

impl WaitIdle for ash::Device {
    /// `vkQueueWaitIdle` under the queue's lock.
    unsafe fn queue_wait_idle_locked(&self, queue: &Queue) -> ash::prelude::VkResult<()> {
        let _held = queue.lock.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { self.queue_wait_idle(queue.raw) }
    }
}
