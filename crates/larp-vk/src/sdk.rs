//! The vendors' Vulkan interfaces for upscaling and frame generation: NVIDIA's NGX (DLSS, its
//! ray reconstruction and its frame generation) and AMD's FidelityFX API (FSR's upscaling and
//! frame generation). As on D3D12, `larp-gpu` loads their libraries and calls them by function
//! pointer (`dlss.rs`, `ffx.rs`): nothing of theirs is linked. What differs on Vulkan is here:
//! how the device is named to them ([`Device::handles`](crate::Device::handles)), how a
//! resource is (VkImage and VkImageView in place of `ID3D12Resource`), and the layouts they take
//! resources in. They record into a list through
//! [`List::record_external`](crate::List::record_external).
//!
//! NVIDIA Streamline is not here: on Vulkan it is the loader itself
//! ([`DeviceOptions::loader`](crate::DeviceOptions) naming `sl.interposer.dll`), and hooks the
//! instance, the device, the swap chain and presentation made through it; it exists for Windows
//! alone. Where it is not loaded, frame generation is NGX's, as by default on D3D12.

use ash::vk;

use crate::device::Handles;
use crate::list::{List, State};
use crate::memory::{Buffer, Texture};
use crate::view::ImageView;

/// NGX on Vulkan (`nvsdk_ngx_vk.h`): its exports are the D3D12 ones' with `VULKAN` for `D3D12`,
/// taking the device's handles at initialization and command buffers in place of lists. Its
/// parameter maps are the same objects; the resources set in them are pointers to
/// [`Resource`](ngx::Resource)s, which must live until the evaluation's list has been recorded.
pub mod ngx {
    use std::ffi::{c_char, c_void};

    use super::*;

    /// NGX's `wchar_t` (paths): UTF-16 on Windows, UTF-32 on other systems.
    #[cfg(windows)]
    pub type WideChar = u16;
    #[cfg(not(windows))]
    pub type WideChar = u32;

    /// A path or string as NGX's `wchar_t` strings, terminated.
    pub fn wide(s: &str) -> Vec<WideChar> {
        #[cfg(windows)]
        return s.encode_utf16().chain(Some(0)).collect();
        #[cfg(not(windows))]
        return s.chars().map(u32::from).chain(Some(0)).collect();
    }

    /// The exports used, by name: what `dlss.rs` takes of the D3D12 ones.
    pub const INIT: &std::ffi::CStr = c"NVSDK_NGX_VULKAN_Init_ProjectID";
    pub const GET_CAPABILITY_PARAMETERS: &std::ffi::CStr =
        c"NVSDK_NGX_VULKAN_GetCapabilityParameters";
    pub const ALLOCATE_PARAMETERS: &std::ffi::CStr = c"NVSDK_NGX_VULKAN_AllocateParameters";
    pub const DESTROY_PARAMETERS: &std::ffi::CStr = c"NVSDK_NGX_VULKAN_DestroyParameters";
    pub const CREATE_FEATURE: &std::ffi::CStr = c"NVSDK_NGX_VULKAN_CreateFeature1";
    pub const EVALUATE_FEATURE: &std::ffi::CStr = c"NVSDK_NGX_VULKAN_EvaluateFeature";
    pub const RELEASE_FEATURE: &std::ffi::CStr = c"NVSDK_NGX_VULKAN_ReleaseFeature";
    pub const SHUTDOWN: &std::ffi::CStr = c"NVSDK_NGX_VULKAN_Shutdown1";
    pub const REQUIRED_EXTENSIONS: &std::ffi::CStr = c"NVSDK_NGX_VULKAN_RequiredExtensions";

    /// `NVSDK_NGX_VULKAN_Init_ProjectID` as the core (`_nvngx.dll`) exports it: the D3D12
    /// export's arguments with the device's handles in place of the device ([`Handles`]), the
    /// version before the information block. It takes no `vkGet*ProcAddr` (the SDK header's
    /// wrapper does, and leaves them out of this call): NGX finds them through the system's
    /// loader, which made the device.
    pub type Init = unsafe extern "C" fn(
        project: *const c_char,
        engine: i32,
        engine_version: *const c_char,
        data_path: *const WideChar,
        instance: vk::Instance,
        physical: vk::PhysicalDevice,
        device: vk::Device,
        version: u32,
        info: *const c_void,
    ) -> u32;
    /// `NVSDK_NGX_VULKAN_CreateFeature1`: made with the device and recorded into `list`.
    pub type CreateFeature = unsafe extern "C" fn(
        device: vk::Device,
        list: vk::CommandBuffer,
        feature: i32,
        params: *mut c_void,
        handle: *mut *mut c_void,
    ) -> u32;
    /// `NVSDK_NGX_VULKAN_EvaluateFeature`.
    pub type EvaluateFeature = unsafe extern "C" fn(
        list: vk::CommandBuffer,
        handle: *const c_void,
        params: *const c_void,
        progress: *const c_void,
    ) -> u32;
    /// `NVSDK_NGX_VULKAN_Shutdown1`.
    pub type Shutdown = unsafe extern "C" fn(device: vk::Device) -> u32;
    /// `NVSDK_NGX_VULKAN_RequiredExtensions`: the instance's and the device's extensions NGX
    /// needs, for [`DeviceOptions::extra_instance_extensions`](crate::DeviceOptions) and
    /// `extra_device_extensions`, asked before the device is made.
    pub type RequiredExtensions = unsafe extern "C" fn(
        instance_count: *mut u32,
        instance: *mut *const *const c_char,
        device_count: *mut u32,
        device: *mut *const *const c_char,
    ) -> u32;

    /// `NVSDK_NGX_ImageViewInfo_VK`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct ImageViewInfo {
        pub view: vk::ImageView,
        pub image: vk::Image,
        pub range: vk::ImageSubresourceRange,
        pub format: vk::Format,
        pub width: u32,
        pub height: u32,
    }

    /// `NVSDK_NGX_BufferInfo_VK`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct BufferInfo {
        pub buffer: vk::Buffer,
        pub bytes: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub union ResourceInfo {
        pub image: ImageViewInfo,
        pub buffer: BufferInfo,
    }

    /// `NVSDK_NGX_Resource_VK_Type`.
    pub const KIND_IMAGE_VIEW: u32 = 0;
    pub const KIND_BUFFER: u32 = 1;

    /// `NVSDK_NGX_Resource_VK`: what a parameter map names a resource by.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Resource {
        pub info: ResourceInfo,
        pub kind: u32,
        /// Written by the feature (its output): the view is a storage one.
        pub read_write: bool,
    }

    impl Resource {
        /// A view of an image: read (a sampled view, its image in
        /// [`State::ShaderResource`]), or written (a storage view, in
        /// [`State::UnorderedAccess`]).
        pub fn image(view: &ImageView, read_write: bool) -> Self {
            Self {
                info: ResourceInfo {
                    image: ImageViewInfo {
                        view: view.raw,
                        image: view.image,
                        range: vk::ImageSubresourceRange {
                            aspect_mask: view.aspect,
                            base_mip_level: view.mip,
                            level_count: view.mip_count,
                            base_array_layer: view.base_layer,
                            layer_count: view.layers,
                        },
                        format: view.format,
                        width: view.extent.width,
                        height: view.extent.height,
                    },
                },
                kind: KIND_IMAGE_VIEW,
                read_write,
            }
        }

        /// A buffer, whole (NGX takes no offset: at most 4 GiB less a byte).
        pub fn buffer(buffer: &Buffer, read_write: bool) -> Self {
            Self {
                info: ResourceInfo {
                    buffer: BufferInfo {
                        buffer: buffer.raw,
                        bytes: buffer.size.min(u64::from(u32::MAX)) as u32,
                    },
                },
                kind: KIND_BUFFER,
                read_write,
            }
        }
    }
}

/// AMD's FidelityFX API on Vulkan (`ffx_api_vk.h`): the same five calls and descriptions as on
/// D3D12, with the Vulkan backend's description chained to a context's creation and VkImages
/// named as resources. The runtime is AMD's Vulkan build of it (`amd_fidelityfx_vk.dll`; on
/// other systems a build of the SDK's sources). It records its own barriers: each resource's
/// state says the layout the image is in, and is left in.
pub mod ffx {
    use std::ffi::c_void;

    use super::*;

    /// `FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK`.
    pub const CREATE_BACKEND_VK: u64 = 0x0000_0003;

    /// `ffxApiHeader`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Header {
        pub kind: u64,
        pub next: *mut Header,
    }

    impl Header {
        pub const fn new(kind: u64) -> Self {
            Self {
                kind,
                next: std::ptr::null_mut(),
            }
        }
    }

    /// `ffxCreateBackendVKDesc`: chained to an effect's creation, the device it runs on.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct BackendVk {
        pub header: Header,
        pub device: vk::Device,
        pub physical: vk::PhysicalDevice,
        pub get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
    }

    impl BackendVk {
        pub fn new(handles: &Handles) -> Self {
            Self {
                header: Header {
                    kind: CREATE_BACKEND_VK,
                    next: std::ptr::null_mut(),
                },
                device: handles.device,
                physical: handles.physical,
                get_device_proc_addr: handles.get_device_proc_addr,
            }
        }
    }

    /// `FfxApiResourceDescription`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct ResourceDescription {
        pub kind: u32,
        pub format: u32,
        pub width: u32,
        pub height: u32,
        pub depth: u32,
        pub mip_count: u32,
        pub flags: u32,
        pub usage: u32,
    }

    /// `FfxApiResource`: on Vulkan, the VkImage's handle.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct Resource {
        pub resource: *mut c_void,
        pub description: ResourceDescription,
        pub state: u32,
    }

    impl Resource {
        /// None named.
        pub const NONE: Resource = Resource {
            resource: std::ptr::null_mut(),
            description: ResourceDescription {
                kind: 0,
                format: 0,
                width: 0,
                height: 0,
                depth: 0,
                mip_count: 0,
                flags: 0,
                usage: 0,
            },
            state: 0,
        };
    }

    /// `FfxApiResourceState`.
    pub const STATE_COMMON: u32 = 1 << 0;
    pub const STATE_UNORDERED_ACCESS: u32 = 1 << 1;
    pub const STATE_COMPUTE_READ: u32 = 1 << 2;
    pub const STATE_PIXEL_READ: u32 = 1 << 3;
    pub const STATE_PIXEL_COMPUTE_READ: u32 = STATE_PIXEL_READ | STATE_COMPUTE_READ;
    pub const STATE_COPY_SRC: u32 = 1 << 4;
    pub const STATE_COPY_DEST: u32 = 1 << 5;
    pub const STATE_INDIRECT_ARGUMENT: u32 = 1 << 6;
    pub const STATE_PRESENT: u32 = 1 << 7;
    pub const STATE_RENDER_TARGET: u32 = 1 << 8;

    /// `FfxApiResourceUsage`.
    pub const USAGE_RENDER_TARGET: u32 = 1 << 0;
    pub const USAGE_UAV: u32 = 1 << 1;
    pub const USAGE_DEPTH_TARGET: u32 = 1 << 2;
    pub const USAGE_ARRAY_VIEW: u32 = 1 << 4;
    pub const USAGE_STENCIL_TARGET: u32 = 1 << 5;

    /// The layout the runtime's Vulkan backend takes an image named in `state` (one of the
    /// runtime's) to be in, and leaves it in (`getVKImageLayoutFromResourceState`): hand the
    /// image over in it ([`List::hand_over`]).
    pub fn layout(state: u32) -> vk::ImageLayout {
        use vk::ImageLayout as L;
        if state & (STATE_COMPUTE_READ | STATE_PIXEL_READ) != 0 {
            L::SHADER_READ_ONLY_OPTIMAL
        } else if state & STATE_COPY_SRC != 0 {
            L::TRANSFER_SRC_OPTIMAL
        } else if state & STATE_COPY_DEST != 0 {
            L::TRANSFER_DST_OPTIMAL
        } else if state & STATE_RENDER_TARGET != 0 {
            L::COLOR_ATTACHMENT_OPTIMAL
        } else if state & STATE_PRESENT != 0 {
            L::PRESENT_SRC_KHR
        } else {
            L::GENERAL
        }
    }

    /// This crate's state for an image the runtime names in `state` (one of the runtime's).
    pub fn crate_state(state: u32) -> State {
        if state & STATE_UNORDERED_ACCESS != 0 {
            State::UnorderedAccess
        } else if state & (STATE_COMPUTE_READ | STATE_PIXEL_READ) != 0 {
            State::ShaderResource
        } else if state & STATE_COPY_SRC != 0 {
            State::CopySource
        } else if state & STATE_COPY_DEST != 0 {
            State::CopyDest
        } else if state & STATE_RENDER_TARGET != 0 {
            State::RenderTarget
        } else if state & STATE_INDIRECT_ARGUMENT != 0 {
            State::IndirectArgument
        } else {
            State::Common
        }
    }

    /// The runtime's state for an image of this crate's in `state`: the one whose layout is the
    /// image's. None where it has none: hand the image over in [`State::Common`] then (images
    /// with depth read by programs are in a read-only depth layout, which the runtime's states
    /// do not name).
    pub fn state(state: State, image: &dyn Texture) -> Option<u32> {
        let depth = image.aspects().contains(vk::ImageAspectFlags::DEPTH);
        Some(match state {
            State::Common => STATE_COMMON,
            State::UnorderedAccess => STATE_UNORDERED_ACCESS,
            State::ShaderResource if !depth => STATE_PIXEL_COMPUTE_READ,
            State::CopySource => STATE_COPY_SRC,
            State::CopyDest => STATE_COPY_DEST,
            State::RenderTarget if !depth => STATE_RENDER_TARGET,
            State::Present => STATE_PRESENT,
            _ => return None,
        })
    }

    /// `ffxApiGetSurfaceFormatVK`: a format as the runtime names it (0, unknown, for the ones
    /// it has none for). The numbers are those `larp-gpu`'s DXGI table gives the same formats.
    pub fn surface_format(format: vk::Format) -> u32 {
        use vk::Format as F;
        match format {
            F::R32G32B32A32_UINT => 2,
            F::R32G32B32A32_SFLOAT => 3,
            F::R16G16B16A16_SFLOAT => 4,
            F::R32G32_SFLOAT => 6,
            F::R8_UINT => 7,
            F::R32_UINT | F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 => 8,
            F::R8G8B8A8_UNORM => 10,
            F::R8G8B8A8_SNORM => 11,
            F::R8G8B8A8_SRGB => 12,
            F::B8G8R8A8_UNORM => 14,
            F::B8G8R8A8_SRGB => 15,
            F::B10G11R11_UFLOAT_PACK32 => 16,
            F::A2B10G10R10_UNORM_PACK32 => 17,
            F::R16G16_SFLOAT => 18,
            F::R16G16_UINT => 19,
            F::R16_SFLOAT => 21,
            F::R16_UINT => 22,
            F::R16_UNORM | F::D16_UNORM => 23,
            F::R16_SNORM => 24,
            F::R8_UNORM => 25,
            F::R8G8_UNORM => 26,
            F::R8G8_UINT => 27,
            F::R32_SFLOAT | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => 28,
            F::E5B9G9R9_UFLOAT_PACK32 => 29,
            F::R8_SNORM => 39,
            _ => 0,
        }
    }

    /// `ffxApiGetResourceVK` with `ffxApiGetImageResourceDescriptionVK`: an image in `state`
    /// (one of the runtime's, [`state`]).
    pub fn image(image: &dyn Texture, state: u32) -> Resource {
        let d = image.desc();
        let aspects = image.aspects();
        let mut usage = 0;
        if aspects.contains(vk::ImageAspectFlags::DEPTH) {
            usage |= USAGE_DEPTH_TARGET;
        }
        if aspects.contains(vk::ImageAspectFlags::STENCIL) {
            usage |= USAGE_STENCIL_TARGET;
        }
        if d.unordered_access {
            usage |= USAGE_UAV;
        }
        if d.render_target {
            usage |= USAGE_RENDER_TARGET;
        }
        let layers = d.depth_or_layers.max(1);
        if d.dim != vk::ImageType::TYPE_3D && layers > 1 {
            usage |= USAGE_ARRAY_VIEW;
        }
        // `FfxApiResourceType`: 1D 1, 2D 2, 3D 4.
        let kind = match d.dim {
            vk::ImageType::TYPE_1D => 1,
            vk::ImageType::TYPE_3D => 4,
            _ => 2,
        };
        Resource {
            resource: vk::Handle::as_raw(image.image()) as *mut c_void,
            description: ResourceDescription {
                kind,
                format: surface_format(d.format),
                width: d.width,
                height: d.height,
                depth: layers,
                mip_count: d.mips.max(1),
                flags: 0,
                usage,
            },
            state,
        }
    }
}

impl List {
    /// Hands `image`, in `state`, over to a vendor's library that takes it in `layout` (an exact
    /// Vulkan layout, where the library's is not the one this crate keeps for a state): the
    /// library's own commands after this may use it in any way.
    pub fn hand_over(&mut self, image: &dyn Texture, state: State, layout: vk::ImageLayout) {
        self.flush_barriers();
        let (stage, access, old) = state.usage();
        self.handover_barrier(image, (stage, access, old), self.external_use(layout));
    }

    /// Takes `image` back from a vendor's library that left it in `layout`, into `state`.
    pub fn take_back(&mut self, image: &dyn Texture, layout: vk::ImageLayout, state: State) {
        self.flush_barriers();
        let (stage, access, new) = state.usage();
        self.handover_barrier(image, self.external_use(layout), (stage, access, new));
    }

    fn external_use(
        &self,
        layout: vk::ImageLayout,
    ) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
        (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            layout,
        )
    }

    fn handover_barrier(
        &mut self,
        image: &dyn Texture,
        from: (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout),
        to: (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout),
    ) {
        self.end_pass();
        let d = image.desc();
        let layers = if d.dim == vk::ImageType::TYPE_3D {
            1
        } else {
            d.depth_or_layers.max(1)
        };
        let strip = |(s, a, l): (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout)| {
            let (s, a) = self.supported(s, a);
            (s, a, l)
        };
        let (ss, sa, old) = strip(from);
        let (ds, da, new) = strip(to);
        let barrier = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(ds)
            .dst_access_mask(da)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.image())
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: image.aspects(),
                base_mip_level: 0,
                level_count: d.mips.max(1),
                base_array_layer: 0,
                layer_count: layers,
            })];
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().image_memory_barriers(&barrier),
            )
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn the_structures_have_the_headers_layouts() {
        // `NVSDK_NGX_Resource_VK` (64-bit): a view's information (two handles, a range of five
        // words, the format and two sizes: 48 bytes), the kind, the flag.
        assert_eq!(size_of::<ngx::ImageViewInfo>(), 48);
        assert_eq!(offset_of!(ngx::ImageViewInfo, range), 16);
        assert_eq!(offset_of!(ngx::ImageViewInfo, format), 36);
        assert_eq!(size_of::<ngx::BufferInfo>(), 16);
        assert_eq!(offset_of!(ngx::Resource, kind), 48);
        assert_eq!(offset_of!(ngx::Resource, read_write), 52);
        assert_eq!(size_of::<ngx::Resource>(), 56);
        // `FfxApiResource`: 0x30 bytes, as on D3D12; `ffxCreateBackendVKDesc`: the header and
        // three pointers.
        assert_eq!(size_of::<ffx::Resource>(), 0x30);
        assert_eq!(offset_of!(ffx::Resource, state), 40);
        assert_eq!(size_of::<ffx::BackendVk>(), 40);
        assert_eq!(offset_of!(ffx::BackendVk, get_device_proc_addr), 32);
    }

    #[test]
    fn wide_strings_are_ngxs_wchar_t() {
        let w = ngx::wide("a/é");
        assert_eq!(w.len(), 4);
        assert_eq!(w[2], 0xE9 as ngx::WideChar);
        assert_eq!(w[3], 0);
    }
}
