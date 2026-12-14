//! The host's device: a `larp-vk` device with what the host keeps beside it (its queues' order
//! and whether it is lost, the descriptor heaps' layouts), made with the options the SDKs asked
//! for before it (extensions, the loader, the saved pipeline cache); and the questions the host
//! asks of it in D3D12's terms (copyable footprints, allocation sizes, format support), answered
//! from the device.

use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::d3d12::*;
use larp_vk::vk;

/// Vulkan's validation layer on the device (`LARP_D3D12_DEBUG`).
pub(crate) static VALIDATION: AtomicBool = AtomicBool::new(false);
/// Breadcrumbs on the device (device-removed data, `crate::host::dred_on`).
pub(crate) static BREADCRUMBS: AtomicBool = AtomicBool::new(false);

/// Instance and device extensions a vendor's library needs ([`ask_extensions`]).
static ASKED: Mutex<(Vec<CString>, Vec<CString>)> = Mutex::new((Vec::new(), Vec::new()));
/// The pipeline cache's data the device starts from ([`use_pipeline_cache`]).
static PIPELINE_CACHE: Mutex<Vec<u8>> = Mutex::new(Vec::new());
/// The library the device loads Vulkan from ([`use_loader`]).
static LOADER: Mutex<Option<PathBuf>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Asks for `instance` and `device` extensions on the device, each where the system has it:
/// what NGX lists for DLSS, `VK_NV_device_diagnostics_config` for Aftermath (which `larp-vk`
/// then configures). Call before the device is made.
pub(crate) fn ask_extensions(instance: &[&CStr], device: &[&CStr]) {
    let mut asked = lock(&ASKED);
    let (instances, devices) = &mut *asked;
    for (list, names) in [(instances, instance), (devices, device)] {
        for &n in names {
            if !list.iter().any(|e| e.as_c_str() == n) {
                list.push(n.to_owned());
            }
        }
    }
}

/// Has the device start its pipeline cache from `data` (what
/// `larp_vk::Device::pipeline_cache_data` gave in an earlier run; the driver takes nothing of
/// another card's or driver's). Call before the device is made.
pub(crate) fn use_pipeline_cache(data: Vec<u8>) {
    *lock(&PIPELINE_CACHE) = data;
}

/// Has the device load Vulkan from `path` in place of the system's loader (`None`: the
/// system's again): Streamline's `sl.interposer.dll`, which hooks the device and swap chain made
/// through it (`larp_vk::DeviceOptions::loader`). The card list keeps the system's. Call before
/// the device is made.
pub(crate) fn use_loader(path: Option<PathBuf>) {
    *lock(&LOADER) = path;
}

/// Vulkan queues opened beside each kind's first: an NVIDIA card's graphics family has 16, its
/// compute family 8.
const SPARE_QUEUES: u32 = 4;

/// The options a device is made with here (and the card list read with): surfaces where there
/// are windows, validation and breadcrumbs where they were asked for, the extensions asked.
pub(crate) fn options() -> larp_vk::DeviceOptions {
    #[cfg(windows)]
    let mut o = larp_vk::DeviceOptions::for_display(raw_window_handle::RawDisplayHandle::Windows(
        raw_window_handle::WindowsDisplayHandle::new(),
    ))
    .unwrap_or_else(|_| larp_vk::DeviceOptions::headless());
    #[cfg(not(windows))]
    let mut o = larp_vk::DeviceOptions::headless();
    o.validation |= VALIDATION.load(Relaxed);
    o.spare_queues = larp_vk::SpareQueues {
        graphics: SPARE_QUEUES,
        compute: SPARE_QUEUES,
    };
    o.breadcrumbs |= BREADCRUMBS.load(Relaxed);
    let asked = lock(&ASKED);
    o.extra_instance_extensions.extend(asked.0.iter().cloned());
    o.extra_device_extensions.extend(asked.1.iter().cloned());
    o
}

/// The cards of Vulkan 1.3, discrete first (the order the device prefers), listed once.
pub(crate) fn cards() -> &'static [larp_vk::Adapter] {
    static CARDS: std::sync::OnceLock<Vec<larp_vk::Adapter>> = std::sync::OnceLock::new();
    CARDS.get_or_init(|| {
        larp_vk::adapters(&options()).unwrap_or_else(|e| {
            tracing::warn!(error = %e, "the cards: not listed");
            Vec::new()
        })
    })
}

/// A `larp-vk` error as D3D12 would answer: out of memory as `E_OUTOFMEMORY`, a lost device as
/// `DXGI_ERROR_DEVICE_REMOVED`, anything else as `E_FAIL`.
pub(crate) fn error(e: larp_vk::Error) -> windows::core::Error {
    use vk::Result as R;
    let text = e.to_string();
    let memory = matches!(
        e,
        larp_vk::Error::Vk {
            result: R::ERROR_OUT_OF_DEVICE_MEMORY | R::ERROR_OUT_OF_HOST_MEMORY,
            ..
        }
    ) || text.contains("OUT_OF_DEVICE_MEMORY")
        || text.contains("OUT_OF_HOST_MEMORY");
    let code: u32 = if memory {
        0x8007_000E
    } else if e.is_lost() {
        0x887A_0005
    } else {
        0x8000_4005
    };
    windows::core::Error::new(windows::core::HRESULT(code as i32), text)
}

/// The host's device. Cloned, the same device.
#[derive(Clone)]
pub(crate) struct Device(Arc<Core>);

struct Core {
    vk: Arc<larp_vk::Device>,
    /// Its queues' order, fences' events and whether it is lost.
    lanes: Arc<larp_vk::Lanes>,
    /// The descriptor heaps' set layouts (every heap's are alike).
    layouts: Arc<larp_vk::DescriptorHeaps>,
}

impl Device {
    /// A device on the card of `uuid` (with `None`, the first that has every feature the layer
    /// needs, discrete cards first).
    pub(crate) fn new(uuid: Option<[u8; 16]>) -> windows::core::Result<Self> {
        let mut o = options();
        o.pipeline_cache = std::mem::take(&mut *lock(&PIPELINE_CACHE));
        o.loader = lock(&LOADER).clone();
        o.uuid = uuid;
        let vk = larp_vk::Device::new(&o).map_err(error)?;
        let layouts = Arc::new(larp_vk::DescriptorHeaps::new(&vk, 1, 1).map_err(error)?);
        let lanes = larp_vk::Lanes::new(&vk).map_err(error)?;
        tracing::info!(device = %vk.name(), "host device on Vulkan");
        Ok(Self(Arc::new(Core { vk, lanes, layouts })))
    }

    pub(crate) fn vk(&self) -> &Arc<larp_vk::Device> {
        &self.0.vk
    }

    /// Its queues' order, its fences' events and whether it is lost.
    pub(crate) fn lanes(&self) -> &Arc<larp_vk::Lanes> {
        &self.0.lanes
    }

    /// The descriptor heaps' layouts, which a list binds before any heap is set.
    pub(crate) fn heap_layouts(&self) -> &Arc<larp_vk::DescriptorHeaps> {
        &self.0.layouts
    }

    /// `r`, a failure of a lost device marking it removed.
    pub(crate) fn check<T>(&self, r: larp_vk::Result<T>) -> windows::core::Result<T> {
        self.0.lanes.check(r).map_err(error)
    }

    /// `GetDeviceRemovedReason`: `Ok` unless the device was lost.
    pub(crate) fn alive(&self) -> windows::core::Result<()> {
        self.0.lanes.alive().map_err(error)
    }

    /// `GetRaytracingAccelerationStructurePrebuildInfo`: the bytes a build of `inputs` needs
    /// (none where the device refuses it).
    ///
    /// # Safety
    /// The inputs' arrays hold `NumDescs` entries.
    pub(crate) unsafe fn prebuild(
        &self,
        inputs: *const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
        info: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    ) {
        // SAFETY: the caller's.
        let (Some(d), Some(out)) = (unsafe { inputs.as_ref() }, unsafe { info.as_mut() }) else {
            return;
        };
        let mut geometries = Vec::new();
        // SAFETY: as the caller says.
        let inputs = unsafe { crate::rec::build_inputs(d, &mut geometries) };
        *out = match self.0.vk.prebuild(&inputs) {
            Ok(p) => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO {
                ResultDataMaxSizeInBytes: p.result,
                ScratchDataSizeInBytes: p.scratch,
                UpdateScratchDataSizeInBytes: p.update_scratch,
            },
            Err(e) => {
                tracing::warn!(error = %e, "ray-tracing prebuild: refused");
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default()
            }
        };
    }

    /// The card's maker (PCI vendor ID).
    pub(crate) fn vendor(&self) -> u32 {
        self.0.vk.props.vendor_id
    }

    /// Whether the card has memory of its own the processor writes (resizable BAR):
    /// `D3D12_OPTIONS16`'s `GPUUploadHeapSupported`.
    pub(crate) fn card_upload(&self) -> bool {
        let d = &self.0.vk;
        // SAFETY: a plain query of the device's card.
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

    /// `D3D12_FEATURE_FORMAT_SUPPORT` of DXGI format `format`, from the Vulkan format's
    /// features: `(Support1, Support2)`.
    pub(crate) fn format_support(&self, format: DXGI_FORMAT) -> (i32, i32) {
        use vk::FormatFeatureFlags as F;
        let d = &self.0.vk;
        let dxgi = format.0 as u32;
        let (mut s1, mut s2) = (0i32, 0i32);
        if let Some(f) = larp_vk::format::resource(dxgi) {
            let p = d.format_features(f);
            let (t, b) = (p.optimal_tiling_features, p.buffer_features);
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
                s2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0
                    | D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0;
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
        (s1, s2)
    }

    /// Whether every bit of `one` (Support1) and `two` (Support2) is in `format`'s support.
    pub(crate) fn supports(&self, format: DXGI_FORMAT, one: i32, two: i32) -> bool {
        let (s1, s2) = self.format_support(format);
        s1 & one == one && s2 & two == two
    }

    /// `GetResourceAllocationInfo` of one description: its bytes and alignment (`u64::MAX`
    /// bytes for one the device refuses, as D3D12 answers).
    pub(crate) fn allocation(&self, desc: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_ALLOCATION_INFO {
        match crate::res::vk(desc).allocation(&self.0.vk) {
            Some((bytes, align)) => D3D12_RESOURCE_ALLOCATION_INFO {
                SizeInBytes: bytes,
                Alignment: align,
            },
            None => D3D12_RESOURCE_ALLOCATION_INFO {
                SizeInBytes: u64::MAX,
                Alignment: 0,
            },
        }
    }

    /// `GetCopyableFootprints` of subresources `first..first + count` of `desc`, the first at
    /// `base`: their footprints, rows, bytes of a row (where each place is given) and the bytes
    /// of all; `u32::MAX`/`u64::MAX` where the format has no copies.
    ///
    /// # Safety
    /// Each place given holds `count` (`total` one).
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn footprints(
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
        // SAFETY (each block): the caller's places, `count` long.
        let fail = || unsafe {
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
        };
        if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            if first != 0 || count > 1 {
                return fail();
            }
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

/// Bytes of one texel (of one block) of `format`'s plane `plane`, the block's width, and the
/// plane's format.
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
