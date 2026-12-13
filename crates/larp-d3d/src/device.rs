//! `ID3D12Device`: a `larp-vk` device, with what D3D12 keeps device-wide (buffers by address,
//! descriptor heaps by handle, textures to be put in their layout).

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use larp_vk::vk;

use crate::com::*;
use crate::own::*;
use crate::resource::{self, Addresses, Inits, Place};
use crate::types::*;

pub struct Device {
    common: Common,
    pub vk: Arc<larp_vk::Device>,
    pub(crate) addresses: Addresses,
    pub(crate) inits: Inits,
    /// What every submission waits for: the layouts of the textures made before it.
    pub(crate) init_fence: larp_vk::Fence,
    pub(crate) init_value: Mutex<u64>,
    /// The descriptor heaps' set layouts (every heap's are alike).
    pub(crate) layouts: larp_vk::DescriptorHeaps,
    /// Static samplers, by their description's bits.
    pub(crate) samplers: Mutex<HashMap<Vec<u32>, vk::Sampler>>,
    removed: Mutex<Option<String>>,
    pub(crate) luid: LUID,
    /// Fence events waiting (`SetEventOnCompletion`).
    pub(crate) waiter: crate::queue::Waiter,
    /// The pooled heaps of textures placed by the thousand ([`ID3D12Device::CreatePooledTexture`]),
    /// made at the first.
    textures: std::sync::OnceLock<larp_vk::TextureHeaps>,
    /// The queues made, for what is retired ([`Device::retire`]).
    pub(crate) queues: Mutex<Vec<std::sync::Weak<crate::queue::Queue>>>,
    /// Views no slot holds any more, each batch with the value of every queue then: kept until
    /// the queues are past them.
    #[allow(clippy::type_complexity)]
    retired: Mutex<
        std::collections::VecDeque<(
            Vec<(std::sync::Weak<crate::queue::Queue>, u64)>,
            Vec<Arc<larp_vk::BufferView>>,
        )>,
    >,
}

impl HasCommon for Device {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.waiter.close();
        let samplers = self.samplers.get_mut().unwrap_or_else(|e| e.into_inner());
        for (_, s) in samplers.drain() {
            // SAFETY: made on this device, and nothing uses it once the device goes.
            unsafe { self.vk.raw.destroy_sampler(s, None) };
        }
    }
}

/// The bytes of each heap of the texture pools.
pub const POOL_BLOCK: u64 = 64 << 20;

impl Device {
    /// Destroys `views` once every queue has run what was sent to it so far: the programs that
    /// may read them through the heaps (`larp-gpu` writes slots while programs read them, as the
    /// console's heaps are). Lists hold the views they push until they are reset.
    pub(crate) fn retire(&self, views: Vec<Arc<larp_vk::BufferView>>) {
        let at: Vec<_> = {
            let mut queues = self.queues.lock().unwrap_or_else(|e| e.into_inner());
            queues.retain(|q| q.strong_count() > 0);
            queues
                .iter()
                .filter_map(|w| Some((w.clone(), w.upgrade()?.sent())))
                .collect()
        };
        let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
        if !views.is_empty() {
            retired.push_back((at, views));
        }
        // (each batch's values are at least the one's before it)
        while retired.front().is_some_and(|(at, _)| {
            at.iter().all(|(q, v)| {
                q.upgrade()
                    .is_none_or(|q| q.timeline.completed().is_ok_and(|c| c >= *v))
            })
        }) {
            retired.pop_front();
        }
    }

    pub(crate) fn textures(&self) -> &larp_vk::TextureHeaps {
        self.textures
            .get_or_init(|| larp_vk::TextureHeaps::new(&self.vk, POOL_BLOCK))
    }

    /// `Ok` unless the device was removed.
    pub(crate) fn alive(&self) -> Result<()> {
        match &*self.removed.lock().unwrap_or_else(|e| e.into_inner()) {
            None => Ok(()),
            Some(why) => Err(removed(why)),
        }
    }

    /// Takes a Vulkan error: a lost device removes this one.
    pub(crate) fn check<T>(&self, r: larp_vk::Result<T>) -> Result<T> {
        r.map_err(|e| {
            let e = vk(e);
            if e.code() == HRESULT(0x887A_0005_u32 as i32) {
                self.remove(&e.message());
            }
            e
        })
    }

    pub(crate) fn remove(&self, why: &str) {
        let mut r = self.removed.lock().unwrap_or_else(|e| e.into_inner());
        if r.is_none() {
            // (what the driver tells of the fault: its description, the faulting addresses)
            let fault = self.vk.fault_report();
            tracing::error!(
                why,
                fault = fault.as_deref().unwrap_or("none (no VK_EXT_device_fault report)"),
                "the Vulkan device is lost: D3D12's device is removed"
            );
            // (with breadcrumbs on: the lists the loss caught, and how far each ran)
            for (i, b) in self.vk.lost_lists().iter().enumerate() {
                tracing::error!("device lost: list {i} in flight: {b}");
            }
            // (with breadcrumbs as NVIDIA's checkpoints: how far each queue's work ran)
            for q in self.vk.lost_checkpoints() {
                tracing::error!("device lost: {q}");
            }
            if !self.vk.caps.breadcrumbs {
                tracing::error!(
                    "device lost: breadcrumbs were off, so what ran is not known \
                     (series-s-debug.cmd, or LARP_VK_BREADCRUMBS=1, turns them on)"
                );
            }
            *r = Some(match fault {
                Some(f) => format!("{why}; fault: {f}"),
                None => why.to_owned(),
            });
        }
    }

    /// The buffer that holds GPU virtual address `address`, and the address's offset in it.
    pub fn buffer_at(&self, address: u64) -> Option<(Arc<resource::Resource>, u64)> {
        self.addresses.find(address)
    }

    /// A static sampler of `desc` (made once per description).
    pub(crate) fn static_sampler(&self, desc: &larp_vk::SamplerDesc) -> Result<vk::Sampler> {
        let key: Vec<u32> = [
            desc.filter,
            desc.address[0],
            desc.address[1],
            desc.address[2],
            desc.mip_lod_bias.to_bits(),
            desc.max_anisotropy,
            desc.comparison,
            desc.min_lod.to_bits(),
            desc.max_lod.to_bits(),
        ]
        .into_iter()
        .chain(desc.border.iter().map(|b| b.to_bits()))
        .collect();
        let mut cache = self.samplers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&s) = cache.get(&key) {
            return Ok(s);
        }
        let s = self.check(self.vk.sampler(desc))?;
        cache.insert(key, s);
        Ok(s)
    }
}

/// A view of a file mapping, unmapped when it goes (a heap opened from one).
pub struct MappedView {
    pub(crate) at: *mut u8,
}

// SAFETY: plain memory.
unsafe impl Send for MappedView {}
// SAFETY: as above.
unsafe impl Sync for MappedView {}

impl Drop for MappedView {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: the view `map_view` made.
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.at.cast(),
                },
            );
        }
    }
}

/// The whole of file mapping `mapping`, mapped, and its bytes.
#[cfg(windows)]
fn map_view(mapping: HANDLE) -> Result<(MappedView, u64)> {
    use windows_sys::Win32::System::Memory::*;
    // SAFETY: the caller's mapping; a view of all of it.
    let view = unsafe { MapViewOfFile(mapping.0, FILE_MAP_ALL_ACCESS, 0, 0, 0) };
    if view.Value.is_null() {
        return Err(Error::from_thread());
    }
    let view = MappedView {
        at: view.Value.cast(),
    };
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a mapped address.
    let got = unsafe {
        VirtualQuery(
            view.at.cast(),
            &mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if got == 0 {
        return Err(Error::from_thread());
    }
    Ok((view, info.RegionSize as u64))
}

#[cfg(not(windows))]
fn map_view(_mapping: HANDLE) -> Result<(MappedView, u64)> {
    Err(invalid("file mappings are Windows'"))
}

/// The adapter a device is asked on (`D3D12CreateDevice`'s first parameter).
pub trait AdapterParam {
    fn adapter(&self) -> Option<IDXGIAdapter>;
}

impl AdapterParam for Option<&IDXGIAdapter> {
    fn adapter(&self) -> Option<IDXGIAdapter> {
        self.cloned()
    }
}

impl AdapterParam for &IDXGIAdapter {
    fn adapter(&self) -> Option<IDXGIAdapter> {
        Some((*self).clone())
    }
}

/// The device options every device is made with here: surfaces where there are windows,
/// validation and breadcrumbs where they were asked for.
/// Instance and device extensions a vendor's library needs on the devices made from here on
/// ([`ask_extensions`]).
static ASKED: std::sync::Mutex<(Vec<std::ffi::CString>, Vec<std::ffi::CString>)> =
    std::sync::Mutex::new((Vec::new(), Vec::new()));

/// Asks for `instance` and `device` extensions on the devices made from here on, each where the
/// system has it: what NGX lists for DLSS, `VK_NV_device_diagnostics_config` for Aftermath
/// (which `larp-vk` then configures). Call before `D3D12CreateDevice`.
pub fn ask_extensions(instance: &[&std::ffi::CStr], device: &[&std::ffi::CStr]) {
    let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    let (instances, devices) = &mut *asked;
    for (list, names) in [(instances, instance), (devices, device)] {
        for &n in names {
            if !list.iter().any(|e| e.as_c_str() == n) {
                list.push(n.to_owned());
            }
        }
    }
}

/// The pipeline cache's data the next device made starts from ([`use_pipeline_cache`]).
static PIPELINE_CACHE: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

/// Has the next device made start its pipeline cache from `data` (what
/// `larp_vk::Device::pipeline_cache_data` gave in an earlier run; the driver takes nothing of
/// another card's or driver's). Call before `D3D12CreateDevice`.
pub fn use_pipeline_cache(data: Vec<u8>) {
    *PIPELINE_CACHE.lock().unwrap_or_else(|e| e.into_inner()) = data;
}

/// Vulkan queues opened beside each kind's first, for the D3D12 queues made past the first of
/// their kind: an NVIDIA card's graphics family has 16, its compute family 8.
const SPARE_QUEUES: u32 = 4;

pub fn device_options() -> larp_vk::DeviceOptions {
    #[cfg(windows)]
    let mut o = larp_vk::DeviceOptions::for_display(raw_window_handle::RawDisplayHandle::Windows(
        raw_window_handle::WindowsDisplayHandle::new(),
    ))
    .unwrap_or_else(|_| larp_vk::DeviceOptions::headless());
    #[cfg(not(windows))]
    let mut o = larp_vk::DeviceOptions::headless();
    o.validation |= crate::debug::VALIDATION.load(Ordering::Relaxed);
    // Each D3D12 queue past the first of its kind runs on a Vulkan queue of its own where the
    // family has one (`CreateCommandQueue`).
    o.spare_queues = larp_vk::SpareQueues {
        graphics: SPARE_QUEUES,
        compute: SPARE_QUEUES,
    };
    o.breadcrumbs |= crate::debug::BREADCRUMBS.load(Ordering::Relaxed);
    let asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
    o.extra_instance_extensions.extend(asked.0.iter().cloned());
    o.extra_device_extensions.extend(asked.1.iter().cloned());
    o
}

/// The library the next device made loads Vulkan from ([`use_loader`]).
static LOADER: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);

/// Has every device made from now load Vulkan from `path` in place of the system's loader
/// (`None`: the system's again): Streamline's `sl.interposer.dll`, which hooks the device and
/// swap chain made through it (`larp_vk::DeviceOptions::loader`). DXGI's adapter list keeps the
/// system's. Call before `D3D12CreateDevice`.
pub fn use_loader(path: Option<std::path::PathBuf>) {
    *LOADER.lock().unwrap_or_else(|e| e.into_inner()) = path;
}

/// `D3D12CreateDevice`: a device on `adapter` (the first, discrete first, with `None`). The
/// feature level is not looked at: every device made has 12_2's features or is refused.
pub unsafe fn D3D12CreateDevice<P: AdapterParam, T: Interface>(
    adapter: P,
    _level: D3D_FEATURE_LEVEL,
    out: *mut Option<T>,
) -> Result<()> {
    let mut options = device_options();
    // (the device's own: not the adapter list's, which also starts from `device_options`)
    options.pipeline_cache = std::mem::take(&mut *PIPELINE_CACHE.lock().unwrap_or_else(|e| e.into_inner()));
    options.loader = LOADER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(a) = adapter.adapter() {
        options.uuid = Some(a.0.info.uuid);
    }
    let vk = larp_vk::Device::new(&options).map_err(vk)?;
    let device = make_device(vk)?;
    if !out.is_null() {
        // SAFETY: the caller's place.
        unsafe { *out = Some(device.cast()?) };
    }
    Ok(())
}

/// `GetDevice`: `device` as `T` in `out`.
///
/// # Safety
/// `out` is null or a place for a `T`.
pub(crate) unsafe fn give_device<T: Interface>(
    device: &Arc<Device>,
    out: *mut Option<T>,
) -> Result<()> {
    let d = ID3D12Device(device.clone().into()).cast::<T>()?;
    if let Some(out) = unsafe { out.as_mut() } {
        *out = Some(d);
    }
    Ok(())
}

/// A D3D12 device over Vulkan device `vk`.
pub fn make_device(vk: Arc<larp_vk::Device>) -> Result<ID3D12Device> {
    let (_, luid) = vk.adapter_ids();
    let luid = luid.map_or(LUID::default(), |l| LUID {
        LowPart: u32::from_le_bytes([l[0], l[1], l[2], l[3]]),
        HighPart: i32::from_le_bytes([l[4], l[5], l[6], l[7]]),
    });
    let layouts = larp_vk::DescriptorHeaps::new(&vk, 1, 1).map_err(crate::own::vk)?;
    let init_fence = larp_vk::Fence::new(&vk, 0).map_err(crate::own::vk)?;
    crate::dxgi::register(&vk);
    tracing::info!(device = %vk.name(), "D3D12 device on Vulkan");
    Ok(ID3D12Device(Arc::new(Device {
        common: Common::default(),
        addresses: Addresses::default(),
        inits: Inits::default(),
        init_fence,
        init_value: Mutex::new(0),
        layouts,
        samplers: Mutex::new(HashMap::new()),
        removed: Mutex::new(None),
        luid,
        waiter: Default::default(),
        textures: std::sync::OnceLock::new(),
        queues: Mutex::default(),
        retired: Mutex::default(),
        vk,
    }).into()))
}

/// Bytes of one texel (of one block) of `format`'s plane `plane`, and the block's width.
fn plane_texel(
    device: &larp_vk::Device,
    format: DXGI_FORMAT,
    depth: bool,
    plane: u32,
) -> Option<(u32, u32, DXGI_FORMAT)> {
    let dxgi = format.0 as u32;
    let f = if depth {
        larp_vk::format::depth(device, dxgi)
    } else {
        larp_vk::format::resource(dxgi).or_else(|| larp_vk::format::depth(device, dxgi))
    }?;
    if larp_vk::format::is_depth(f) {
        let aspect = if plane == 0 {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::STENCIL
        };
        let plane_format = match (f, plane) {
            (_, 1) => DXGI_FORMAT(60),                             // R8_TYPELESS
            (vk::Format::D16_UNORM, _) => DXGI_FORMAT(53),         // R16_TYPELESS
            (vk::Format::D24_UNORM_S8_UINT, _) => DXGI_FORMAT(44), // R24G8_TYPELESS
            _ => DXGI_FORMAT(39),                                  // R32_TYPELESS
        };
        let (bytes, block) = larp_vk::format::texel(f, aspect)?;
        return Some((bytes, block, plane_format));
    }
    let (bytes, block) = larp_vk::format::texel(f, vk::ImageAspectFlags::COLOR)?;
    Some((bytes, block, format))
}

/// The planes of a format (2 for depth with stencil).
pub(crate) fn plane_count(format: DXGI_FORMAT) -> u32 {
    match format.0 {
        19..=22 | 44..=47 => 2,
        _ => 1,
    }
}

impl ID3D12Device {
    /// The `larp-vk` device.
    pub fn vk(&self) -> &Arc<larp_vk::Device> {
        &self.0.vk
    }

    /// The buffer that holds GPU virtual address `address`, and the offset in it.
    pub fn buffer_at(&self, address: u64) -> Option<(ID3D12Resource, u64)> {
        self.0
            .buffer_at(address)
            .map(|(r, o)| (ID3D12Resource(r.into()), o))
    }

    /// Not D3D12's: a texture of `desc` in `COMMON` placed in a piece of a heap of the device's
    /// pools (`larp_vk::TextureHeaps`, which D3D12 Memory Allocator's pools were on D3D12),
    /// given back when the texture goes; with `grow`, a pool may make a heap for it. Also
    /// what was done.
    pub unsafe fn CreatePooledTexture(
        &self,
        desc: *const D3D12_RESOURCE_DESC,
        grow: bool,
    ) -> Result<(ID3D12Resource, larp_vk::Placement)> {
        // SAFETY: the caller's description.
        let desc = desc1(unsafe { desc.as_ref() }.ok_or_else(|| invalid("no description"))?);
        let done = std::cell::Cell::new(None);
        let r = resource::make(&self.0.lent(), &desc, Place::Pooled(grow, &done))?;
        let how = done
            .get()
            .ok_or_else(|| invalid("a pooled resource that is no texture"))?;
        Ok((ID3D12Resource(r.into()), how))
    }

    /// Not D3D12's: the bytes of the texture pools' heaps and of their pieces taken; `None`
    /// before the first pooled texture.
    pub fn pooled_bytes(&self) -> Option<larp_vk::HeapBytes> {
        self.0.textures.get().map(larp_vk::TextureHeaps::bytes)
    }

    pub unsafe fn GetAdapterLuid(&self) -> LUID {
        self.0.luid
    }

    pub unsafe fn GetDeviceRemovedReason(&self) -> Result<()> {
        self.0.alive()
    }

    pub unsafe fn SetBackgroundProcessingMode(
        &self,
        _mode: D3D12_BACKGROUND_PROCESSING_MODE,
        _action: D3D12_MEASUREMENTS_ACTION,
        _event: Option<HANDLE>,
        _further: Option<*mut BOOL>,
    ) -> Result<()> {
        Ok(())
    }

    pub unsafe fn CheckFeatureSupport(
        &self,
        feature: D3D12_FEATURE,
        data: *mut c_void,
        size: u32,
    ) -> Result<()> {
        let d = &self.0.vk;
        let caps = &d.caps;
        let b = |v: bool| BOOL::from(v);
        macro_rules! fill {
            ($t:ty, $v:expr) => {{
                if size as usize != size_of::<$t>() {
                    return Err(invalid("CheckFeatureSupport: the data's size"));
                }
                let p = data.cast::<$t>();
                // SAFETY: the caller's data of this type (its size checked).
                let v: $t = $v(unsafe { p.read_unaligned() });
                unsafe { p.write_unaligned(v) };
                Ok(())
            }};
        }
        match feature {
            D3D12_FEATURE_D3D12_OPTIONS => {
                fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS, |_| {
                    D3D12_FEATURE_DATA_D3D12_OPTIONS {
                DoublePrecisionFloatShaderOps: b(true),
                OutputMergerLogicOp: b(true),
                MinPrecisionSupport: D3D12_SHADER_MIN_PRECISION_SUPPORT(2),
                TiledResourcesTier: if caps.sparse_buffers {
                    D3D12_TILED_RESOURCES_TIER(1)
                } else {
                    D3D12_TILED_RESOURCES_TIER(0)
                },
                ResourceBindingTier: D3D12_RESOURCE_BINDING_TIER(3),
                PSSpecifiedStencilRefSupported: b(caps.stencil_export),
                TypedUAVLoadAdditionalFormats: b(true),
                ROVsSupported: b(caps.pixel_interlock),
                ConservativeRasterizationTier: D3D12_CONSERVATIVE_RASTERIZATION_TIER(i32::from(caps.conservative)),
                MaxGPUVirtualAddressBitsPerResource: 40,
                StandardSwizzle64KBSupported: b(false),
                CrossNodeSharingTier: D3D12_CROSS_NODE_SHARING_TIER(0),
                CrossAdapterRowMajorTextureSupported: b(false),
                VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation: b(true),
                ResourceHeapTier: D3D12_RESOURCE_HEAP_TIER(2),
            }
                })
            }
            D3D12_FEATURE_D3D12_OPTIONS1 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS1, |_| {
                let (min, max) = caps.subgroup_sizes;
                D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
                    WaveOps: b(true),
                    WaveLaneCountMin: min,
                    WaveLaneCountMax: max,
                    TotalLaneCount: max * 32,
                    ExpandedComputeResourceStates: b(true),
                    Int64ShaderOps: b(true),
                }
            }),
            D3D12_FEATURE_D3D12_OPTIONS2 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS2, |_| {
                D3D12_FEATURE_DATA_D3D12_OPTIONS2 {
                    DepthBoundsTestSupported: b(caps.depth_bounds),
                    ProgrammableSamplePositionsTier: D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER(0),
                }
            }),
            D3D12_FEATURE_D3D12_OPTIONS5 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS5, |_| {
                D3D12_FEATURE_DATA_D3D12_OPTIONS5 {
                    SRVOnlyTiledResourceTier3: b(false),
                    RenderPassesTier: D3D12_RENDER_PASS_TIER(0),
                    // ray queries only (inline ray tracing, 1.1's): no state objects
                    RaytracingTier: if caps.ray_query {
                        D3D12_RAYTRACING_TIER(11)
                    } else {
                        D3D12_RAYTRACING_TIER(0)
                    },
                }
            }),
            D3D12_FEATURE_D3D12_OPTIONS7 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS7, |_| {
                D3D12_FEATURE_DATA_D3D12_OPTIONS7 {
                    MeshShaderTier: if caps.mesh_shader {
                        D3D12_MESH_SHADER_TIER(10)
                    } else {
                        D3D12_MESH_SHADER_TIER(0)
                    },
                    SamplerFeedbackTier: D3D12_SAMPLER_FEEDBACK_TIER(0),
                }
            }),
            D3D12_FEATURE_D3D12_OPTIONS8 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS8, |_| {
                D3D12_FEATURE_DATA_D3D12_OPTIONS8 {
                    UnalignedBlockTexturesSupported: b(true),
                }
            }),
            D3D12_FEATURE_D3D12_OPTIONS12 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS12, |_| {
                D3D12_FEATURE_DATA_D3D12_OPTIONS12 {
                    MSPrimitivesPipelineStatisticIncludesCulledPrimitives: D3D12_TRI_STATE(0),
                    EnhancedBarriersSupported: b(true),
                    RelaxedFormatCastingSupported: b(true),
                }
            }),
            D3D12_FEATURE_D3D12_OPTIONS16 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS16, |_| {
                D3D12_FEATURE_DATA_D3D12_OPTIONS16 {
                    DynamicDepthBiasSupported: b(false),
                    GPUUploadHeapSupported: b(card_upload(d)),
                }
            }),
            // D3D12_OPTIONS22: views of buffers by byte offset (`TryCreateShaderResourceView`):
            // Vulkan's views are by bytes already.
            D3D12_FEATURE(65) => {
                if (size as usize) < 8 {
                    return Err(invalid("CheckFeatureSupport: the data's size"));
                }
                // SAFETY: the caller's data, of at least two BOOLs.
                unsafe {
                    let p = data.cast::<i32>();
                    *p = 0;
                    *p.add(1) = 1;
                }
                Ok(())
            }
            D3D12_FEATURE_ARCHITECTURE => fill!(
                D3D12_FEATURE_DATA_ARCHITECTURE,
                |a: D3D12_FEATURE_DATA_ARCHITECTURE| {
                    let uma = d.props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
                    D3D12_FEATURE_DATA_ARCHITECTURE {
                        NodeIndex: a.NodeIndex,
                        TileBasedRenderer: b(false),
                        UMA: b(uma),
                        CacheCoherentUMA: b(uma),
                    }
                }
            ),
            D3D12_FEATURE_SHADER_MODEL => fill!(
                D3D12_FEATURE_DATA_SHADER_MODEL,
                |m: D3D12_FEATURE_DATA_SHADER_MODEL| {
                    // SM 6.6 and its directly indexed heaps (mutable descriptors), wave sizes
                    D3D12_FEATURE_DATA_SHADER_MODEL {
                        HighestShaderModel: D3D_SHADER_MODEL(m.HighestShaderModel.0.min(0x66)),
                    }
                }
            ),
            D3D12_FEATURE_FORMAT_INFO => fill!(
                D3D12_FEATURE_DATA_FORMAT_INFO,
                |f: D3D12_FEATURE_DATA_FORMAT_INFO| {
                    D3D12_FEATURE_DATA_FORMAT_INFO {
                        Format: f.Format,
                        PlaneCount: plane_count(f.Format) as u8,
                    }
                }
            ),
            D3D12_FEATURE_FORMAT_SUPPORT => {
                fill!(
                    D3D12_FEATURE_DATA_FORMAT_SUPPORT,
                    |f: D3D12_FEATURE_DATA_FORMAT_SUPPORT| format_support(d, f.Format)
                )
            }
            other => Err(invalid(format!(
                "CheckFeatureSupport of feature {} is not answered on Vulkan",
                other.0
            ))),
        }
    }

    pub unsafe fn CreateCommittedResource<T: Interface>(
        &self,
        heap: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: *const D3D12_RESOURCE_DESC,
        _state: D3D12_RESOURCE_STATES,
        _clear: Option<*const D3D12_CLEAR_VALUE>,
        out: *mut Option<T>,
    ) -> Result<()> {
        // SAFETY: the caller's descriptions.
        let (heap, desc) = unsafe { (&*heap, desc1(&*desc)) };
        let r = resource::make(&self.0.lent(), &desc, Place::Committed(heap, flags))?;
        // SAFETY: the caller's place.
        unsafe { put(out, ID3D12Resource(r.into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn CreateCommittedResource3<
        P: Param<ID3D12ProtectedResourceSession>,
        T: Interface,
    >(
        &self,
        heap: *const D3D12_HEAP_PROPERTIES,
        flags: D3D12_HEAP_FLAGS,
        desc: *const D3D12_RESOURCE_DESC1,
        _layout: D3D12_BARRIER_LAYOUT,
        _clear: Option<*const D3D12_CLEAR_VALUE>,
        _session: P,
        _castable: Option<&[DXGI_FORMAT]>,
        out: *mut Option<T>,
    ) -> Result<()> {
        // SAFETY: the caller's descriptions.
        let (heap, desc) = unsafe { (&*heap, &*desc) };
        let r = resource::make(&self.0.lent(), desc, Place::Committed(heap, flags))?;
        // SAFETY: the caller's place.
        unsafe { put(out, ID3D12Resource(r.into())) }
    }

    pub unsafe fn CreatePlacedResource<P: Param<ID3D12Heap>, T: Interface>(
        &self,
        heap: P,
        offset: u64,
        desc: *const D3D12_RESOURCE_DESC,
        _state: D3D12_RESOURCE_STATES,
        _clear: Option<*const D3D12_CLEAR_VALUE>,
        out: *mut Option<T>,
    ) -> Result<()> {
        let heap = heap
            .param()
            .ok_or_else(|| invalid("CreatePlacedResource without a heap"))?;
        // SAFETY: the caller's description.
        let desc = desc1(unsafe { &*desc });
        let r = resource::make(&self.0.lent(), &desc, Place::Placed(heap, offset))?;
        // SAFETY: the caller's place.
        unsafe { put(out, ID3D12Resource(r.into())) }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn CreatePlacedResource2<P: Param<ID3D12Heap>, T: Interface>(
        &self,
        heap: P,
        offset: u64,
        desc: *const D3D12_RESOURCE_DESC1,
        _layout: D3D12_BARRIER_LAYOUT,
        _clear: Option<*const D3D12_CLEAR_VALUE>,
        _castable: Option<&[DXGI_FORMAT]>,
        out: *mut Option<T>,
    ) -> Result<()> {
        let heap = heap
            .param()
            .ok_or_else(|| invalid("CreatePlacedResource2 without a heap"))?;
        // SAFETY: the caller's description.
        let desc = unsafe { &*desc };
        let r = resource::make(&self.0.lent(), desc, Place::Placed(heap, offset))?;
        // SAFETY: the caller's place.
        unsafe { put(out, ID3D12Resource(r.into())) }
    }

    pub unsafe fn CreateReservedResource<T: Interface>(
        &self,
        desc: *const D3D12_RESOURCE_DESC,
        _state: D3D12_RESOURCE_STATES,
        _clear: Option<*const D3D12_CLEAR_VALUE>,
        out: *mut Option<T>,
    ) -> Result<()> {
        // SAFETY: the caller's description.
        let desc = desc1(unsafe { &*desc });
        let r = resource::make(&self.0.lent(), &desc, Place::Reserved)?;
        // SAFETY: the caller's place.
        unsafe { put(out, ID3D12Resource(r.into())) }
    }

    pub unsafe fn CreateHeap<T: Interface>(
        &self,
        desc: *const D3D12_HEAP_DESC,
        out: *mut Option<T>,
    ) -> Result<()> {
        self.0.alive()?;
        // SAFETY: the caller's description.
        let mut desc = unsafe { *desc };
        let kind = resource::heap_kind(&desc.Properties);
        let heap = self.0.check(larp_vk::Heap::new(
            &self.0.vk,
            kind,
            desc.SizeInBytes.max(1),
        ))?;
        if desc.Alignment == 0 {
            desc.Alignment = 65536;
        }
        let heap = ID3D12Heap(Arc::new(resource::Heap::new(&self.0.lent(), desc, heap, None)).into());
        // SAFETY: the caller's place.
        unsafe { put(out, heap) }
    }

    /// `OpenExistingHeapFromFileMapping`: the mapping's memory imported as a heap (mapped once
    /// more here, the same pages).
    pub unsafe fn OpenExistingHeapFromFileMapping<T: Interface>(
        &self,
        mapping: HANDLE,
    ) -> Result<T> {
        self.0.alive()?;
        let (view, bytes) = map_view(mapping)?;
        // SAFETY: the view is mapped, and lives as long as the heap.
        let heap = self
            .0
            .check(unsafe { larp_vk::Heap::from_host(&self.0.vk, view.at, bytes) })?;
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: bytes,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
            },
            Alignment: 65536,
            Flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
        };
        ID3D12Heap(Arc::new(resource::Heap::new(
            &self.0.lent(),
            desc,
            heap,
            Some(view),
        )).into())
        .cast()
    }

    pub unsafe fn GetResourceAllocationInfo(
        &self,
        _mask: u32,
        descs: &[D3D12_RESOURCE_DESC],
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        let descs: Vec<_> = descs.iter().map(desc1).collect();
        self.allocation(&descs)
    }

    pub unsafe fn GetResourceAllocationInfo3(
        &self,
        _mask: u32,
        count: u32,
        descs: *const D3D12_RESOURCE_DESC1,
        _castable_counts: Option<*const u32>,
        _castable: Option<*const *const DXGI_FORMAT>,
        each: Option<*mut D3D12_RESOURCE_ALLOCATION_INFO1>,
    ) -> D3D12_RESOURCE_ALLOCATION_INFO {
        // SAFETY: the caller's descriptions.
        let descs = unsafe { std::slice::from_raw_parts(descs, count as usize) };
        if let Some(each) = each {
            let mut at = 0u64;
            for (i, d) in descs.iter().enumerate() {
                let one = self.allocation(std::slice::from_ref(d));
                at = at.next_multiple_of(one.Alignment.max(1));
                // SAFETY: the caller's array of `count`.
                unsafe {
                    *each.add(i) = D3D12_RESOURCE_ALLOCATION_INFO1 {
                        Offset: at,
                        Alignment: one.Alignment,
                        SizeInBytes: one.SizeInBytes,
                    }
                };
                at += one.SizeInBytes;
            }
        }
        self.allocation(descs)
    }

    fn allocation(&self, descs: &[D3D12_RESOURCE_DESC1]) -> D3D12_RESOURCE_ALLOCATION_INFO {
        let mut size = 0u64;
        let mut alignment = 0u64;
        for d in descs {
            let (bytes, align) = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                (d.Width.next_multiple_of(65536), 65536)
            } else {
                match resource::image_desc(&self.0.vk, d) {
                    Ok(image) => {
                        let (bytes, vk_align) = larp_vk::Image::allocation(&self.0.vk, &image);
                        let align = if d.Alignment == 4096 && vk_align <= 4096 && bytes <= 65536 {
                            4096
                        } else {
                            vk_align.max(65536)
                        };
                        (bytes.next_multiple_of(align), align)
                    }
                    // D3D12's answer to a description it refuses
                    Err(_) => {
                        return D3D12_RESOURCE_ALLOCATION_INFO {
                            SizeInBytes: u64::MAX,
                            Alignment: 0,
                        };
                    }
                }
            };
            size = size.next_multiple_of(align) + bytes;
            alignment = alignment.max(align);
        }
        D3D12_RESOURCE_ALLOCATION_INFO {
            SizeInBytes: size,
            Alignment: alignment,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn GetCopyableFootprints(
        &self,
        desc: *const D3D12_RESOURCE_DESC,
        first: u32,
        count: u32,
        base: u64,
        layouts: Option<*mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
        rows: Option<*mut u32>,
        row_bytes: Option<*mut u64>,
        total: Option<*mut u64>,
    ) {
        // SAFETY: the caller's description.
        let d = unsafe { &*desc };
        let mut offset = base;
        let mut end = base;
        let fail = || {
            // SAFETY: the caller's places, `count` long.
            unsafe {
                for i in 0..count as usize {
                    if let Some(l) = layouts {
                        *l.add(i) = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                    }
                    if let Some(r) = rows {
                        *r.add(i) = u32::MAX;
                    }
                    if let Some(r) = row_bytes {
                        *r.add(i) = u64::MAX;
                    }
                }
                if let Some(t) = total {
                    *t = u64::MAX;
                }
            }
        };
        if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            if first != 0 || count > 1 {
                return fail();
            }
            // SAFETY: the caller's places.
            unsafe {
                if count == 1 {
                    if let Some(l) = layouts {
                        *l = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: base,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT(0),
                                Width: d.Width as u32,
                                Height: 1,
                                Depth: 1,
                                RowPitch: d.Width.next_multiple_of(256) as u32,
                            },
                        };
                    }
                    if let Some(r) = rows {
                        *r = 1;
                    }
                    if let Some(r) = row_bytes {
                        *r = d.Width;
                    }
                }
                if let Some(t) = total {
                    *t = d.Width;
                }
            }
            return;
        }
        let depth_stencil = d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let three = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let mips = if d.MipLevels == 0 {
            64 - d
                .Width
                .max(u64::from(d.Height))
                .max(if three {
                    u64::from(d.DepthOrArraySize)
                } else {
                    1
                })
                .leading_zeros()
        } else {
            u32::from(d.MipLevels)
        };
        let layers = if three {
            1
        } else {
            u32::from(d.DepthOrArraySize).max(1)
        };
        for i in 0..count {
            let sub = first + i;
            let mip = sub % mips;
            let plane = sub / (mips * layers);
            let Some((bytes, block, plane_format)) =
                plane_texel(&self.0.vk, d.Format, depth_stencil, plane)
            else {
                return fail();
            };
            let width = ((d.Width >> mip) as u32).max(1);
            let height = (d.Height >> mip).max(1);
            let depth = if three {
                (u32::from(d.DepthOrArraySize) >> mip).max(1)
            } else {
                1
            };
            let row = width.div_ceil(block) * bytes;
            let pitch = row.next_multiple_of(256);
            let row_count = height.div_ceil(block);
            offset = offset.next_multiple_of(512);
            // SAFETY: the caller's places, `count` long.
            unsafe {
                if let Some(l) = layouts {
                    *l.add(i as usize) = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: offset,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: plane_format,
                            // (block-compressed: whole blocks)
                            Width: if block > 1 {
                                width.next_multiple_of(block)
                            } else {
                                width
                            },
                            Height: if block > 1 {
                                height.next_multiple_of(block)
                            } else {
                                height
                            },
                            Depth: depth,
                            RowPitch: pitch,
                        },
                    };
                }
                if let Some(r) = rows {
                    *r.add(i as usize) = row_count;
                }
                if let Some(r) = row_bytes {
                    *r.add(i as usize) = u64::from(row);
                }
            }
            // the last row of the last slice need not be padded
            let bytes_here = u64::from(pitch) * u64::from(row_count) * u64::from(depth - 1)
                + u64::from(pitch) * u64::from(row_count - 1)
                + u64::from(row);
            end = offset + bytes_here;
            offset += u64::from(pitch) * u64::from(row_count) * u64::from(depth);
        }
        if let Some(t) = total {
            // SAFETY: the caller's place.
            unsafe { *t = end - base };
        }
    }
}

/// Whether the device has card memory the processor writes (resizable BAR).
fn card_upload(d: &larp_vk::Device) -> bool {
    let memory = unsafe { d.instance.get_physical_device_memory_properties(d.physical) };
    let all = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    let big = memory.memory_types[..memory.memory_type_count as usize]
        .iter()
        .any(|t| {
            t.property_flags.contains(all)
                && memory.memory_heaps[t.heap_index as usize].size > 256 << 20
        });
    big && d.props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
}

/// `D3D12_FEATURE_FORMAT_SUPPORT` of `format` from the Vulkan format's features.
fn format_support(d: &larp_vk::Device, format: DXGI_FORMAT) -> D3D12_FEATURE_DATA_FORMAT_SUPPORT {
    use vk::FormatFeatureFlags as F;
    let dxgi = format.0 as u32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    if let Some(f) = larp_vk::format::resource(dxgi) {
        let p = d.format_features(f);
        let t = p.optimal_tiling_features;
        let b = p.buffer_features;
        let mut set = |on: bool, bits: D3D12_FORMAT_SUPPORT1| {
            if on {
                s1 |= bits.0;
            }
        };
        set(
            b.contains(F::UNIFORM_TEXEL_BUFFER),
            D3D12_FORMAT_SUPPORT1_BUFFER,
        );
        set(
            b.contains(F::VERTEX_BUFFER),
            D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER,
        );
        set(
            matches!(dxgi, 42 | 57),
            D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER,
        );
        let sampled = t.contains(F::SAMPLED_IMAGE);
        for bits in [
            D3D12_FORMAT_SUPPORT1_TEXTURE1D,
            D3D12_FORMAT_SUPPORT1_TEXTURE2D,
            D3D12_FORMAT_SUPPORT1_TEXTURE3D,
            D3D12_FORMAT_SUPPORT1_TEXTURECUBE,
            D3D12_FORMAT_SUPPORT1_SHADER_LOAD,
            D3D12_FORMAT_SUPPORT1_MIP,
            D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT,
            D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD,
        ] {
            set(sampled, bits);
        }
        let filtered = t.contains(F::SAMPLED_IMAGE_FILTER_LINEAR);
        set(filtered, D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE);
        set(filtered, D3D12_FORMAT_SUPPORT1_SHADER_GATHER);
        let target = t.contains(F::COLOR_ATTACHMENT);
        set(target, D3D12_FORMAT_SUPPORT1_RENDER_TARGET);
        set(target, D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET);
        set(target, D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE);
        set(target, D3D12_FORMAT_SUPPORT1_DISPLAY);
        set(
            t.contains(F::COLOR_ATTACHMENT_BLEND),
            D3D12_FORMAT_SUPPORT1_BLENDABLE,
        );
        let storage = t.contains(F::STORAGE_IMAGE);
        set(storage, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW);
        if storage {
            s2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 | D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0;
        }
        if t.contains(F::STORAGE_IMAGE_ATOMIC) {
            s2 |= D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD.0
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS.0
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE.0
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE.0
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX.0
                | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX.0;
        }
    }
    if let Some(f) = larp_vk::format::depth(d, dxgi)
        && d.format_features(f)
            .optimal_tiling_features
            .contains(F::DEPTH_STENCIL_ATTACHMENT)
        && matches!(dxgi, 20 | 40 | 45 | 55)
    {
        s1 |= D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL.0 | D3D12_FORMAT_SUPPORT1_TEXTURE2D.0;
    }
    D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        Support1: D3D12_FORMAT_SUPPORT1(s1),
        Support2: D3D12_FORMAT_SUPPORT2(s2),
    }
}

/// A `D3D12_RESOURCE_DESC` as `D3D12_RESOURCE_DESC1`.
pub(crate) fn desc1(d: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC1 {
    D3D12_RESOURCE_DESC1 {
        Dimension: d.Dimension,
        Alignment: d.Alignment,
        Width: d.Width,
        Height: d.Height,
        DepthOrArraySize: d.DepthOrArraySize,
        MipLevels: d.MipLevels,
        Format: d.Format,
        SampleDesc: d.SampleDesc,
        Layout: d.Layout,
        Flags: d.Flags,
        SamplerFeedbackMipRegion: Default::default(),
    }
}

/// `object` as `T` into the caller's place.
pub(crate) unsafe fn put<O: Interface, T: Interface>(out: *mut Option<T>, object: O) -> Result<()> {
    let t = object.cast::<T>()?;
    if !out.is_null() {
        // SAFETY: the caller's place.
        unsafe { *out = Some(t) };
    }
    Ok(())
}
