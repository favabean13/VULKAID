//! DXGI over Vulkan: the factory lists Vulkan's cards as adapters, an adapter's outputs are the
//! monitors Windows shows on it (and whether each is in HDR), and a swap chain is a Vulkan one.
//!
//! A swap chain is larp-vk's presenter (`larp_vk::Presenter`), whose buffers are textures of
//! the application's: `GetBuffer` gives one that lives as long as the application keeps it, and
//! the Vulkan swap chain may be made again (resized, put in HDR, its present mode changed)
//! under it.

#![allow(non_snake_case, non_camel_case_types)]

use std::ffi::c_void;
use std::sync::{Arc, Mutex, Weak};

use crate::com::*;
use crate::device::Device;
use crate::hand::*;
use crate::own::*;
use crate::resource;
use crate::types::*;

/// `DXGI_ERROR_NOT_FOUND`: no adapter or output of that index.
pub const DXGI_ERROR_NOT_FOUND: HRESULT = HRESULT(0x887A_0002_u32 as i32);

fn not_found() -> Error {
    Error::from_hresult(DXGI_ERROR_NOT_FOUND)
}

/// The devices made, for an adapter's memory budget (`QueryVideoMemoryInfo`), which Vulkan
/// gives of a device only.
static DEVICES: Mutex<Vec<Weak<larp_vk::Device>>> = Mutex::new(Vec::new());

pub(crate) fn register(device: &Arc<larp_vk::Device>) {
    let mut d = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
    d.retain(|w| w.strong_count() > 0);
    d.push(Arc::downgrade(device));
}

fn device_of(uuid: &[u8; 16]) -> Option<Arc<larp_vk::Device>> {
    let d = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
    d.iter()
        .filter_map(Weak::upgrade)
        .find(|v| v.adapter_ids().0 == *uuid)
}

fn luid_of(l: Option<[u8; 8]>) -> LUID {
    l.map_or(LUID::default(), |l| LUID {
        LowPart: u32::from_le_bytes([l[0], l[1], l[2], l[3]]),
        HighPart: i32::from_le_bytes([l[4], l[5], l[6], l[7]]),
    })
}

fn wide<const N: usize>(s: &str) -> [u16; N] {
    let mut out = [0u16; N];
    for (o, c) in out.iter_mut().take(N - 1).zip(s.encode_utf16()) {
        *o = c;
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Factory

pub struct Factory {
    common: Common,
    /// The cards, listed once (`EnumAdapters1` is called in loops).
    adapters: Vec<IDXGIAdapter>,
}

impl HasCommon for Factory {
    fn common(&self) -> &Common {
        &self.common
    }
}

fn factory<T: Interface>() -> Result<T> {
    // Listed once a run: each list makes and ends a Vulkan instance, which takes the system's
    // layers' time (tens of milliseconds and more), and the cards do not change.
    static LISTED: std::sync::OnceLock<Vec<larp_vk::Adapter>> = std::sync::OnceLock::new();
    let listed = match LISTED.get() {
        Some(listed) => listed,
        None => {
            let listed = larp_vk::adapters(&crate::device::device_options()).map_err(vk)?;
            LISTED.get_or_init(|| listed)
        }
    };
    let adapters = listed
        .iter()
        .cloned()
        .map(|info| {
            IDXGIAdapter(
                Arc::new(Adapter {
                    common: Common::default(),
                    luid: luid_of(info.luid),
                    info,
                })
                .into(),
            )
        })
        .collect();
    IDXGIFactory(
        Arc::new(Factory {
            common: Common::default(),
            adapters,
        })
        .into(),
    )
    .cast()
}

pub unsafe fn CreateDXGIFactory<T: Interface>() -> Result<T> {
    factory()
}

pub unsafe fn CreateDXGIFactory1<T: Interface>() -> Result<T> {
    factory()
}

pub unsafe fn CreateDXGIFactory2<T: Interface>(_flags: DXGI_CREATE_FACTORY_FLAGS) -> Result<T> {
    factory()
}

impl IDXGIFactory {
    pub unsafe fn EnumAdapters(&self, index: u32) -> Result<IDXGIAdapter> {
        self.0
            .adapters
            .get(index as usize)
            .cloned()
            .ok_or_else(not_found)
    }

    pub unsafe fn EnumAdapters1(&self, index: u32) -> Result<IDXGIAdapter1> {
        unsafe { self.EnumAdapters(index) }
    }

    /// The cards in the order Vulkan's are listed here (discrete first), as the high
    /// performance preference orders them.
    pub unsafe fn EnumAdapterByGpuPreference<T: Interface>(
        &self,
        index: u32,
        _preference: DXGI_GPU_PREFERENCE,
    ) -> Result<T> {
        self.0
            .adapters
            .get(index as usize)
            .ok_or_else(not_found)?
            .cast()
    }

    pub unsafe fn EnumAdapterByLuid<T: Interface>(&self, luid: LUID) -> Result<T> {
        let found = self
            .0
            .adapters
            .iter()
            .find(|a| a.0.luid == luid)
            .ok_or_else(not_found)?;
        found.cast()
    }

    /// Tearing is a present mode of Vulkan's that every Windows driver has.
    pub unsafe fn CheckFeatureSupport(
        &self,
        feature: DXGI_FEATURE,
        data: *mut c_void,
        size: u32,
    ) -> Result<()> {
        if feature != DXGI_FEATURE_PRESENT_ALLOW_TEARING
            || size as usize != size_of::<BOOL>()
            || data.is_null()
        {
            return Err(invalid("a DXGI feature other than tearing"));
        }
        // SAFETY: the caller's place, of a BOOL's size.
        unsafe { data.cast::<BOOL>().write_unaligned(BOOL(1)) };
        Ok(())
    }

    /// Nothing to do: DXGI's own full-screen switching (Alt+Enter) is not done here.
    pub unsafe fn MakeWindowAssociation(
        &self,
        _window: HWND,
        _flags: DXGI_MWA_FLAGS,
    ) -> Result<()> {
        Ok(())
    }

    /// A swap chain on `queue`'s device, for `window`.
    pub unsafe fn CreateSwapChainForHwnd<P0: Param<ID3D12CommandQueue>, P4: Param<IDXGIOutput>>(
        &self,
        queue: P0,
        window: HWND,
        desc: *const DXGI_SWAP_CHAIN_DESC1,
        _fullscreen: Option<*const DXGI_SWAP_CHAIN_FULLSCREEN_DESC>,
        _output: P4,
    ) -> Result<IDXGISwapChain1> {
        let queue = queue.param().ok_or_else(|| invalid("no queue"))?.clone();
        // SAFETY: the caller's description.
        let desc = *unsafe { desc.as_ref() }.ok_or_else(|| invalid("no description"))?;
        SwapChain::make(self.clone(), queue, window, desc)
    }
}

// ---------------------------------------------------------------------------------------------
// Adapter

pub struct Adapter {
    common: Common,
    pub(crate) info: larp_vk::Adapter,
    luid: LUID,
}

impl HasCommon for Adapter {
    fn common(&self) -> &Common {
        &self.common
    }
}

/// `DXGI_ADAPTER_FLAG_SOFTWARE`.
const SOFTWARE: u32 = 2;

impl IDXGIAdapter {
    pub unsafe fn GetDesc1(&self) -> Result<DXGI_ADAPTER_DESC1> {
        let i = &self.0.info;
        Ok(DXGI_ADAPTER_DESC1 {
            Description: wide(&i.name),
            VendorId: i.vendor_id,
            DeviceId: i.device_id,
            SubSysId: 0,
            Revision: 0,
            DedicatedVideoMemory: i.local_bytes as usize,
            DedicatedSystemMemory: 0,
            SharedSystemMemory: i.shared_bytes as usize,
            AdapterLuid: self.0.luid,
            Flags: if i.software() { SOFTWARE } else { 0 },
        })
    }

    pub unsafe fn GetDesc(&self) -> Result<DXGI_ADAPTER_DESC> {
        let d = unsafe { self.GetDesc1() }?;
        Ok(DXGI_ADAPTER_DESC {
            Description: d.Description,
            VendorId: d.VendorId,
            DeviceId: d.DeviceId,
            SubSysId: d.SubSysId,
            Revision: d.Revision,
            DedicatedVideoMemory: d.DedicatedVideoMemory,
            DedicatedSystemMemory: d.DedicatedSystemMemory,
            SharedSystemMemory: d.SharedSystemMemory,
            AdapterLuid: d.AdapterLuid,
        })
    }

    /// The memory budget of a device made on the card (`VK_EXT_memory_budget`), else the card's
    /// memory with nothing used.
    pub unsafe fn QueryVideoMemoryInfo(
        &self,
        _node: u32,
        group: DXGI_MEMORY_SEGMENT_GROUP,
        info: *mut DXGI_QUERY_VIDEO_MEMORY_INFO,
    ) -> Result<()> {
        let local = group == DXGI_MEMORY_SEGMENT_GROUP_LOCAL;
        let i = &self.0.info;
        let (budget, usage) = match device_of(&i.uuid).and_then(|d| d.memory_budget()) {
            Some(b) if local => b.local,
            Some(b) => b.shared,
            None if local => (i.local_bytes, 0),
            None => (i.shared_bytes, 0),
        };
        // SAFETY: the caller's place.
        let info = unsafe { info.as_mut() }.ok_or_else(|| invalid("no place for the answer"))?;
        *info = DXGI_QUERY_VIDEO_MEMORY_INFO {
            Budget: budget,
            CurrentUsage: usage,
            AvailableForReservation: budget / 2,
            CurrentReservation: 0,
        };
        Ok(())
    }

    /// The driver's version for `IDXGIDevice` (DXGI's "UMD version", as the Vulkan driver gives
    /// it), else `DXGI_ERROR_UNSUPPORTED`.
    pub unsafe fn CheckInterfaceSupport(&self, iid: *const GUID) -> Result<i64> {
        // SAFETY: the caller's id.
        let iid = unsafe { iid.as_ref() }.ok_or_else(|| invalid("no interface id"))?;
        if *iid == IDXGIDevice::IID {
            Ok(i64::from(self.0.info.driver_version))
        } else {
            Err(Error::from_hresult(DXGI_ERROR_UNSUPPORTED))
        }
    }

    /// The monitors Windows shows on the card.
    pub unsafe fn EnumOutputs(&self, index: u32) -> Result<IDXGIOutput> {
        let monitor = monitors()
            .into_iter()
            .filter(|m| m.luid == self.0.luid)
            .nth(index as usize)
            .ok_or_else(not_found)?;
        Ok(IDXGIOutput(
            Arc::new(Output {
                common: Common::default(),
                monitor,
            })
            .into(),
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Outputs

/// A monitor, as `DXGI_OUTPUT_DESC1` gives it.
#[derive(Clone, Copy)]
struct Monitor {
    name: [u16; 32],
    rect: RECT,
    handle: HMONITOR,
    /// The card it is on.
    luid: LUID,
    /// Windows' HDR ("advanced color") is on.
    hdr: bool,
    bits: u32,
}

pub struct Output {
    common: Common,
    monitor: Monitor,
}

// SAFETY: a monitor's handle is a number, not memory of this process.
unsafe impl Send for Output {}
// SAFETY: as above.
unsafe impl Sync for Output {}

impl HasCommon for Output {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl IDXGIOutput {
    pub unsafe fn GetDesc(&self) -> Result<DXGI_OUTPUT_DESC> {
        let m = &self.0.monitor;
        Ok(DXGI_OUTPUT_DESC {
            DeviceName: m.name,
            DesktopCoordinates: m.rect,
            AttachedToDesktop: BOOL(1),
            Rotation: DXGI_MODE_ROTATION_IDENTITY,
            Monitor: m.handle,
        })
    }

    /// The monitor's color space as Windows has it now. Its luminances are not known here (they
    /// are in its EDID): 0, which the layer's HDR takes as "unknown" and replaces with its own.
    pub unsafe fn GetDesc1(&self) -> Result<DXGI_OUTPUT_DESC1> {
        let m = &self.0.monitor;
        let (space, primaries) = if m.hdr {
            (
                DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
                [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            )
        } else {
            (
                DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
                [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
            )
        };
        Ok(DXGI_OUTPUT_DESC1 {
            DeviceName: m.name,
            DesktopCoordinates: m.rect,
            AttachedToDesktop: BOOL(1),
            Rotation: DXGI_MODE_ROTATION_IDENTITY,
            Monitor: m.handle,
            BitsPerColor: m.bits,
            ColorSpace: space,
            RedPrimary: primaries[0],
            GreenPrimary: primaries[1],
            BluePrimary: primaries[2],
            WhitePoint: [0.3127, 0.3290],
            MinLuminance: 0.0,
            MaxLuminance: 0.0,
            MaxFullFrameLuminance: 0.0,
        })
    }
}

/// The monitors on the desktop, with the card each is on and its HDR state (Windows' display
/// configuration).
#[cfg(windows)]
fn monitors() -> Vec<Monitor> {
    use windows_sys::Win32::Devices::Display::*;
    use windows_sys::Win32::Foundation::{LPARAM, RECT as WRECT};
    use windows_sys::Win32::Graphics::Gdi::*;

    unsafe extern "system" fn each(
        m: HMONITOR,
        _: HDC,
        _: *mut WRECT,
        out: LPARAM,
    ) -> windows_sys::core::BOOL {
        let mut info = MONITORINFOEXW::default();
        info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
        // SAFETY: a monitor Windows gave, and a place of the size said.
        if unsafe { GetMonitorInfoW(m, (&raw mut info).cast()) } != 0 {
            // SAFETY: `out` is the vector `monitors` passed.
            let out = unsafe { &mut *(out as *mut Vec<(HMONITOR, MONITORINFOEXW)>) };
            out.push((m, info));
        }
        1
    }

    let mut found: Vec<(HMONITOR, MONITORINFOEXW)> = Vec::new();
    // SAFETY: the callback is given the vector, which outlives the call.
    unsafe {
        EnumDisplayMonitors(
            std::ptr::null_mut(),
            std::ptr::null(),
            Some(each),
            &raw mut found as LPARAM,
        )
    };

    // The display paths: each source's GDI name, its card, and its target's HDR state.
    let mut paths = Vec::new();
    let (mut np, mut nm) = (0u32, 0u32);
    // SAFETY: counts asked, then arrays of those counts given.
    unsafe {
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm) == 0 {
            let mut p = vec![DISPLAYCONFIG_PATH_INFO::default(); np as usize];
            let mut m = vec![DISPLAYCONFIG_MODE_INFO::default(); nm as usize];
            if QueryDisplayConfig(
                QDC_ONLY_ACTIVE_PATHS,
                &mut np,
                p.as_mut_ptr(),
                &mut nm,
                m.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
            {
                p.truncate(np as usize);
                paths = p;
            }
        }
    }
    let mut named = Vec::with_capacity(paths.len());
    for p in &paths {
        let mut source = DISPLAYCONFIG_SOURCE_DEVICE_NAME::default();
        source.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
        source.header.size = size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32;
        source.header.adapterId = p.sourceInfo.adapterId;
        source.header.id = p.sourceInfo.id;
        // SAFETY: a request of the size it says.
        if unsafe { DisplayConfigGetDeviceInfo(&mut source.header) } != 0 {
            continue;
        }
        let mut color = DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO::default();
        color.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO;
        color.header.size = size_of::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>() as u32;
        color.header.adapterId = p.targetInfo.adapterId;
        color.header.id = p.targetInfo.id;
        // SAFETY: as above.
        let (hdr, bits) = if unsafe { DisplayConfigGetDeviceInfo(&mut color.header) } == 0 {
            // SAFETY: the union's bits (bit 1: advanced color enabled).
            (
                unsafe { color.Anonymous.value } & 2 != 0,
                color.bitsPerColorChannel,
            )
        } else {
            (false, 8)
        };
        let a = p.sourceInfo.adapterId;
        named.push((
            source.viewGdiDeviceName,
            LUID {
                LowPart: a.LowPart,
                HighPart: a.HighPart,
            },
            hdr,
            bits,
        ));
    }

    found
        .into_iter()
        .map(|(handle, info)| {
            let path = named.iter().find(|n| n.0 == info.szDevice);
            let r = info.monitorInfo.rcMonitor;
            Monitor {
                name: info.szDevice,
                rect: RECT {
                    left: r.left,
                    top: r.top,
                    right: r.right,
                    bottom: r.bottom,
                },
                handle: HMONITOR(handle),
                luid: path.map_or(LUID::default(), |n| n.1),
                hdr: path.is_some_and(|n| n.2),
                bits: path.map_or(8, |n| n.3.max(8)),
            }
        })
        .collect()
}

#[cfg(not(windows))]
fn monitors() -> Vec<Monitor> {
    Vec::new()
}

// ---------------------------------------------------------------------------------------------
// Swap chain

pub struct SwapChain {
    common: Common,
    factory: IDXGIFactory,
    queue: ID3D12CommandQueue,
    window: HWND,
    native: Arc<larp_vk::Presenter>,
    /// What the application asked for, with the presenter's size, format and count; and the
    /// presenter's buffers as its resources (made again with them).
    chain: Mutex<(DXGI_SWAP_CHAIN_DESC1, Vec<ID3D12Resource>)>,
}

// SAFETY: the window's handle is a number; the rest is behind the mutex.
unsafe impl Send for SwapChain {}
// SAFETY: as above.
unsafe impl Sync for SwapChain {}

impl HasCommon for SwapChain {
    fn common(&self) -> &Common {
        &self.common
    }
}

#[cfg(windows)]
fn surface(device: &Arc<larp_vk::Device>, window: HWND) -> Result<larp_vk::Surface> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GWLP_HINSTANCE, GetWindowLongPtrW};
    let hwnd =
        std::num::NonZeroIsize::new(window.0 as isize).ok_or_else(|| invalid("no window"))?;
    // SAFETY: the caller's window, live while its swap chain lives.
    unsafe {
        let module = std::num::NonZeroIsize::new(GetWindowLongPtrW(window.0, GWLP_HINSTANCE));
        larp_vk::Surface::of_win32(device, hwnd, module)
    }
    .map_err(vk)
}

#[cfg(not(windows))]
fn surface(device: &Arc<larp_vk::Device>, _window: HWND) -> Result<larp_vk::Surface> {
    larp_vk::Surface::headless(device).map_err(vk)
}

impl SwapChain {
    fn make(
        factory: IDXGIFactory,
        queue: ID3D12CommandQueue,
        window: HWND,
        mut desc: DXGI_SWAP_CHAIN_DESC1,
    ) -> Result<IDXGISwapChain1> {
        let device = queue.0.device.clone();
        let surface = Arc::new(surface(&device.vk, window)?);
        let native = larp_vk::Presenter::new(
            &queue.0.lane,
            &surface,
            larp_vk::PresenterDesc {
                width: desc.Width,
                height: desc.Height,
                format: desc.Format.0 as u32,
                buffers: desc.BufferCount,
                unordered_access: desc.BufferUsage.0 & DXGI_USAGE_UNORDERED_ACCESS.0 != 0,
            },
        )
        .map_err(vk)?;
        let buffers = wrap_buffers(&device, &native, &mut desc);
        Ok(IDXGISwapChain(
            Arc::new(SwapChain {
                common: Common::default(),
                factory,
                queue,
                window,
                native,
                chain: Mutex::new((desc, buffers)),
            })
            .into(),
        ))
    }

    fn chain(&self) -> std::sync::MutexGuard<'_, (DXGI_SWAP_CHAIN_DESC1, Vec<ID3D12Resource>)> {
        self.chain.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The presenter's buffers as the application's resources, and its size, format and count in
/// `desc`.
fn wrap_buffers(
    device: &Arc<Device>,
    native: &larp_vk::Presenter,
    desc: &mut DXGI_SWAP_CHAIN_DESC1,
) -> Vec<ID3D12Resource> {
    let made = native.desc();
    desc.Width = made.width;
    desc.Height = made.height;
    desc.Format = DXGI_FORMAT(made.format as i32);
    desc.BufferCount = made.buffers.max(1);
    (0..desc.BufferCount)
        .filter_map(|i| native.buffer(i))
        .map(|r| ID3D12Resource(resource::wrap(device, r).into()))
        .collect()
}

impl IDXGISwapChain {
    /// `Present`: the current buffer shown, once the queue's work submitted before has run.
    pub unsafe fn Present(&self, interval: u32, flags: DXGI_PRESENT) -> HRESULT {
        if let Err(e) = self.0.queue.0.device.alive() {
            return e.code();
        }
        if flags.0 & DXGI_PRESENT_TEST.0 != 0 {
            return HRESULT(0);
        }
        match self.0.native.present(interval) {
            Ok(true) => HRESULT(0),
            // `DXGI_STATUS_OCCLUDED`, a success: the window shows nothing (minimized).
            Ok(false) => HRESULT(0x087A_0001),
            Err(e) => {
                tracing::error!(error = %e, "Present");
                vk(e).code()
            }
        }
    }

    pub unsafe fn GetCurrentBackBufferIndex(&self) -> u32 {
        self.0.native.current()
    }

    pub unsafe fn GetBuffer<T: Interface>(&self, index: u32) -> Result<T> {
        self.0
            .chain()
            .1
            .get(index as usize)
            .ok_or_else(|| invalid(format!("buffer {index}")))?
            .cast()
    }

    /// The presenter under the swap chain.
    pub fn native(&self) -> &Arc<larp_vk::Presenter> {
        &self.0.native
    }

    /// `ResizeBuffers`: the buffers made again (0 keeps a count or format, and a size of 0 is
    /// the window's), and the Vulkan swap chain for the window.
    pub unsafe fn ResizeBuffers(
        &self,
        count: u32,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        flags: DXGI_SWAP_CHAIN_FLAG,
    ) -> Result<()> {
        let device = self.0.queue.0.device.clone();
        let mut c = self.0.chain();
        c.1.clear();
        device.check(
            self.0
                .native
                .resize(count, width, height, format.0 as u32, None),
        )?;
        c.0.Flags = flags.0 as u32;
        let (desc, buffers) = &mut *c;
        *buffers = wrap_buffers(&device, &self.0.native, desc);
        Ok(())
    }

    pub unsafe fn GetDesc1(&self) -> Result<DXGI_SWAP_CHAIN_DESC1> {
        Ok(self.0.chain().0)
    }

    pub unsafe fn GetDesc(&self) -> Result<DXGI_SWAP_CHAIN_DESC> {
        let d = self.0.chain().0;
        Ok(DXGI_SWAP_CHAIN_DESC {
            BufferDesc: DXGI_MODE_DESC {
                Width: d.Width,
                Height: d.Height,
                Format: d.Format,
                ..Default::default()
            },
            SampleDesc: d.SampleDesc,
            BufferUsage: d.BufferUsage,
            BufferCount: d.BufferCount,
            OutputWindow: self.0.window,
            Windowed: BOOL(1),
            SwapEffect: d.SwapEffect,
            Flags: d.Flags,
        })
    }

    pub unsafe fn GetParent<T: Interface>(&self) -> Result<T> {
        self.0.factory.cast()
    }

    pub unsafe fn GetDevice<T: Interface>(&self) -> Result<T> {
        ID3D12Device(self.0.queue.0.device.clone().into()).cast()
    }

    /// HDR10 (ST 2084 over BT.2020) or not; the other color spaces are shown as sRGB.
    pub unsafe fn SetColorSpace1(&self, space: DXGI_COLOR_SPACE_TYPE) -> Result<()> {
        self.0
            .native
            .set_hdr10(space == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020)
            .map_err(vk)
    }

    /// Every color space is presentable (it is converted where the screen has not it).
    pub unsafe fn CheckColorSpaceSupport(&self, _space: DXGI_COLOR_SPACE_TYPE) -> Result<u32> {
        Ok(1)
    }

    pub unsafe fn SetHDRMetaData(
        &self,
        ty: DXGI_HDR_METADATA_TYPE,
        data: Option<&[u8]>,
    ) -> Result<()> {
        if ty != DXGI_HDR_METADATA_TYPE_HDR10 {
            return Ok(());
        }
        let Some(bytes) = data else { return Ok(()) };
        if bytes.len() < size_of::<DXGI_HDR_METADATA_HDR10>() {
            return Err(invalid("HDR10 metadata too short"));
        }
        // SAFETY: as many bytes as the structure, read unaligned.
        let m = unsafe {
            bytes
                .as_ptr()
                .cast::<DXGI_HDR_METADATA_HDR10>()
                .read_unaligned()
        };
        self.0.native.set_hdr_metadata(&larp_vk::Hdr10Metadata {
            red: m.RedPrimary,
            green: m.GreenPrimary,
            blue: m.BluePrimary,
            white: m.WhitePoint,
            max_mastering_luminance: m.MaxMasteringLuminance,
            min_mastering_luminance: m.MinMasteringLuminance,
            max_content_light_level: m.MaxContentLightLevel,
            max_frame_average_light_level: m.MaxFrameAverageLightLevel,
        });
        Ok(())
    }

    /// Not known of a Vulkan swap chain (the compositor's mode is DXGI's).
    pub unsafe fn GetFrameStatisticsMedia(
        &self,
        _stats: *mut DXGI_FRAME_STATISTICS_MEDIA,
    ) -> Result<()> {
        Err(Error::from_hresult(DXGI_ERROR_UNSUPPORTED))
    }

    /// The frame latency: Vulkan's acquire holds the application back as DXGI's does.
    pub unsafe fn SetMaximumFrameLatency(&self, _frames: u32) -> Result<()> {
        Ok(())
    }
}
