//! The window's drawing: a `larp-vk` device and a Vulkan swap chain on the window, and
//! `larp_imgui::Ui` (the in-game menu's own drawing) drawn by `larp-vk`'s renderer straight into
//! each swap chain image over a cleared backdrop. One frame in flight: each frame waits for the
//! card, which for a launcher's few frames costs nothing.

use std::num::NonZeroIsize;
use std::sync::Arc;
use std::time::Duration;

use larp_vk::{
    Barrier, Device, DeviceOptions, Fence, ImageView, List, QueueKind, State, Surface, Swapchain,
    SwapchainDesc, ViewUse, vk,
};
use windows::Win32::Foundation::HWND;
use windows::Win32::UI::WindowsAndMessaging::{GWLP_HINSTANCE, GetWindowLongPtrW};
use windows::core::Result;

const BUFFERS: u32 = 2;
const FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;

pub struct Gpu {
    ui: larp_imgui::Ui,
    renderer: larp_vk::Ui,
    device: Arc<Device>,
    chain: Swapchain,
    /// A view of each swap chain image that the frame draws into, made at its first frame.
    views: Vec<Option<ImageView>>,
    /// The last frame's list, kept until the frame is done.
    list: Option<List>,
    done: Fence,
    frame: u64,
    pub width: u32,
    pub height: u32,
}

/// A failure of `larp-vk`'s, as the window's errors are.
fn vk_error(e: larp_vk::Error) -> windows::core::Error {
    windows::core::Error::new(windows::core::HRESULT(0x8000_4005u32 as i32), e.to_string())
}

impl Gpu {
    pub fn new(hwnd: HWND, width: u32, height: u32) -> Result<Self> {
        let (width, height) = (width.max(1), height.max(1));
        let display = raw_window_handle::RawDisplayHandle::Windows(raw_window_handle::WindowsDisplayHandle::new());
        let options = DeviceOptions::for_display(display).map_err(vk_error)?;
        let device = Device::new(&options).map_err(vk_error)?;
        let window = NonZeroIsize::new(hwnd.0 as isize).ok_or_else(windows::core::Error::empty)?;
        // SAFETY: the window is alive; its module handle is read, not kept.
        let instance = NonZeroIsize::new(unsafe { GetWindowLongPtrW(hwnd, GWLP_HINSTANCE) });
        // SAFETY: the window outlives the surface (the launcher drops its drawing first).
        let surface = Arc::new(unsafe { Surface::of_win32(&device, window, instance) }.map_err(vk_error)?);
        let desc = SwapchainDesc { width, height, format: FORMAT, buffers: BUFFERS, tearing: false, hdr10: false };
        let chain = Swapchain::new(&device, &surface, desc).map_err(vk_error)?;
        let ui = larp_imgui::Ui::new().ok_or_else(windows::core::Error::empty)?;
        let renderer = larp_vk::Ui::new(&device, BUFFERS).map_err(vk_error)?;
        let done = Fence::new(&device, 0).map_err(vk_error)?;
        Ok(Self { ui, renderer, device, chain, views: Vec::new(), list: None, done, frame: 0, width, height })
    }

    /// Waits for the last frame.
    fn wait(&mut self) -> Result<()> {
        self.done.wait(self.frame, Some(Duration::from_secs(10))).map_err(vk_error)?;
        self.list = None;
        Ok(())
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<()> {
        let (width, height) = (width.max(1), height.max(1));
        if (width, height) == (self.width, self.height) {
            return Ok(());
        }
        self.wait()?;
        self.views.clear();
        self.chain.resize(width, height, FORMAT).map_err(vk_error)?;
        self.width = width;
        self.height = height;
        Ok(())
    }

    /// Draws `menu` with `keys` at `scale` over `backdrop` (RGBA, 0..1) and presents it, waiting for the screen's
    /// refresh.
    pub fn draw(
        &mut self,
        menu: &larp_imgui::MenuView,
        keys: &larp_imgui::Keys,
        scale: f32,
        now: f64,
        backdrop: [f32; 4],
    ) -> Result<()> {
        self.ui.frame_keyed(Some(menu), Some(keys), None, self.width, self.height, scale, now);
        let mut list = List::new(&self.device, QueueKind::Graphics).map_err(vk_error)?;
        {
            // (none while the window is smaller than the surface allows: nothing is drawn)
            let Some((i, back)) = self.chain.back_buffer().map_err(vk_error)? else {
                return Ok(());
            };
            list.begin().map_err(vk_error)?;
            let i = i as usize;
            if self.views.len() <= i {
                self.views.resize_with(i + 1, || None);
            }
            let view = match &mut self.views[i] {
                Some(view) => view,
                slot => slot.insert(ImageView::whole(back, 0, ViewUse::Target).map_err(vk_error)?),
            };
            let to = |list: &mut List, before, after| {
                list.barrier(&[Barrier::Image { image: back, before, after, mips: None, layers: None }])
            };
            to(&mut list, State::Present, State::RenderTarget);
            list.clear_target(view, vk::ClearColorValue { float32: backdrop }, &[]);
            self.ui.record(&mut self.renderer, &mut list, view).map_err(vk_error)?;
            to(&mut list, State::RenderTarget, State::Present);
        }
        list.end().map_err(vk_error)?;
        self.frame += 1;
        self.chain.present(&[list.raw], &[(&self.done, self.frame)]).map_err(vk_error)?;
        self.list = Some(list);
        self.wait()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}
