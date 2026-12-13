//! `VK_EXT_descriptor_heap`, by hand: ash 0.38 has no bindings for it. The types, values and
//! functions are those of the Khronos headers (`vulkan_core.h`, header version 371).
//!
//! Only what [`crate::descriptor`] and [`crate::root`] use is here: writing descriptors into
//! memory, binding heaps by address, push data, and the set and binding mappings that let the
//! translated programs keep their bindings.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::c_void;

use ash::vk;

pub const NAME: &std::ffi::CStr = c"VK_EXT_descriptor_heap";

/// `VkStructureType` values.
pub mod st {
    use ash::vk::StructureType as S;
    pub const TEXEL_BUFFER_DESCRIPTOR_INFO: S = S::from_raw(1_000_135_000);
    pub const IMAGE_DESCRIPTOR_INFO: S = S::from_raw(1_000_135_001);
    pub const RESOURCE_DESCRIPTOR_INFO: S = S::from_raw(1_000_135_002);
    pub const BIND_HEAP_INFO: S = S::from_raw(1_000_135_003);
    pub const PUSH_DATA_INFO: S = S::from_raw(1_000_135_004);
    pub const DESCRIPTOR_SET_AND_BINDING_MAPPING: S = S::from_raw(1_000_135_005);
    pub const SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO: S = S::from_raw(1_000_135_006);
    pub const PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES: S = S::from_raw(1_000_135_008);
    pub const PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES: S = S::from_raw(1_000_135_009);
    pub const SAMPLER_CUSTOM_BORDER_COLOR_INDEX_CREATE_INFO: S = S::from_raw(1_000_135_011);
}

/// `VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT`.
pub const BUFFER_USAGE_DESCRIPTOR_HEAP: vk::BufferUsageFlags =
    vk::BufferUsageFlags::from_raw(0x1000_0000);
/// `VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT`.
pub const PIPELINE_CREATE_2_DESCRIPTOR_HEAP: vk::PipelineCreateFlags2KHR =
    vk::PipelineCreateFlags2KHR::from_raw(0x10_0000_0000);
/// `VK_ACCESS_2_SAMPLER_HEAP_READ_BIT_EXT`, `VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT`.
pub const ACCESS_2_SAMPLER_HEAP_READ: vk::AccessFlags2 =
    vk::AccessFlags2::from_raw(0x0200_0000_0000_0000);
pub const ACCESS_2_RESOURCE_HEAP_READ: vk::AccessFlags2 =
    vk::AccessFlags2::from_raw(0x0400_0000_0000_0000);

/// `VkDescriptorMappingSourceEXT`.
pub const SOURCE_HEAP_WITH_CONSTANT_OFFSET: i32 = 0;
pub const SOURCE_HEAP_WITH_PUSH_INDEX: i32 = 1;
pub const SOURCE_PUSH_DATA: i32 = 5;
pub const SOURCE_PUSH_ADDRESS: i32 = 6;

/// `VK_SPIRV_RESOURCE_TYPE_ALL_EXT`.
pub const RESOURCE_TYPE_ALL: u32 = 0x7FFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostAddressRange {
    pub address: *mut c_void,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostAddressRangeConst {
    pub address: *const c_void,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DeviceAddressRange {
    pub address: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TexelBufferDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub format: vk::Format,
    pub address_range: DeviceAddressRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub p_view: *const vk::ImageViewCreateInfo<'static>,
    pub layout: vk::ImageLayout,
}

/// `VkResourceDescriptorDataEXT`: a union of pointers, any of which may be null for a null
/// descriptor.
#[repr(C)]
#[derive(Clone, Copy)]
pub union ResourceDescriptorData {
    pub image: *const ImageDescriptorInfo,
    pub texel_buffer: *const TexelBufferDescriptorInfo,
    pub address_range: *const DeviceAddressRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ResourceDescriptorInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub ty: vk::DescriptorType,
    pub data: ResourceDescriptorData,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BindHeapInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub heap_range: DeviceAddressRange,
    pub reserved_range_offset: u64,
    pub reserved_range_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PushDataInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub offset: u32,
    pub data: HostAddressRangeConst,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MappingConstantOffset {
    pub heap_offset: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub sampler_heap_offset: u32,
    pub sampler_heap_array_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MappingPushIndex {
    pub heap_offset: u32,
    pub push_offset: u32,
    pub heap_index_stride: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub use_combined_image_sampler_index: vk::Bool32,
    pub sampler_heap_offset: u32,
    pub sampler_push_offset: u32,
    pub sampler_heap_index_stride: u32,
    pub sampler_heap_array_stride: u32,
}

/// `VkDescriptorMappingSourceIndirectIndexEXT`, the union's largest member (sized here so the
/// union is as large as the header's).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MappingIndirectIndex {
    pub heap_offset: u32,
    pub push_offset: u32,
    pub address_offset: u32,
    pub heap_index_stride: u32,
    pub heap_array_stride: u32,
    pub p_embedded_sampler: *const vk::SamplerCreateInfo<'static>,
    pub use_combined_image_sampler_index: vk::Bool32,
    pub sampler_heap_offset: u32,
    pub sampler_push_offset: u32,
    pub sampler_address_offset: u32,
    pub sampler_heap_index_stride: u32,
    pub sampler_heap_array_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union MappingSourceData {
    pub constant_offset: MappingConstantOffset,
    pub push_index: MappingPushIndex,
    pub indirect_index: MappingIndirectIndex,
    pub push_data_offset: u32,
    pub push_address_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SetAndBindingMapping {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub descriptor_set: u32,
    pub first_binding: u32,
    pub binding_count: u32,
    pub resource_mask: u32,
    pub source: i32,
    pub source_data: MappingSourceData,
}

// SAFETY: plain data; the sampler pointers point at the root layout's own create infos, which
// live as long as it does.
unsafe impl Send for SetAndBindingMapping {}
// SAFETY: as above.
unsafe impl Sync for SetAndBindingMapping {}

impl SetAndBindingMapping {
    fn new(set: u32, binding: u32, source: i32, data: MappingSourceData) -> Self {
        Self {
            s_type: st::DESCRIPTOR_SET_AND_BINDING_MAPPING,
            p_next: std::ptr::null(),
            descriptor_set: set,
            first_binding: binding,
            binding_count: 1,
            resource_mask: RESOURCE_TYPE_ALL,
            source,
            source_data: data,
        }
    }

    /// `set`, `binding` read from the heap at `offset`, each array element `stride` on;
    /// a sampler embedded in the program where `embedded` is given.
    pub fn constant(
        set: u32,
        binding: u32,
        offset: u32,
        stride: u32,
        embedded: Option<&vk::SamplerCreateInfo<'static>>,
    ) -> Self {
        Self::new(
            set,
            binding,
            SOURCE_HEAP_WITH_CONSTANT_OFFSET,
            MappingSourceData {
                constant_offset: MappingConstantOffset {
                    heap_offset: offset,
                    heap_array_stride: stride,
                    p_embedded_sampler: embedded.map_or(std::ptr::null(), |s| s as *const _),
                    sampler_heap_offset: offset,
                    sampler_heap_array_stride: stride,
                },
            },
        )
    }

    /// `set`, `binding` read from the heap at the slot whose index is the 4 bytes at `push`
    /// in push data, slots `stride` apart.
    pub fn push_index(set: u32, binding: u32, push: u32, stride: u32) -> Self {
        Self::new(
            set,
            binding,
            SOURCE_HEAP_WITH_PUSH_INDEX,
            MappingSourceData {
                push_index: MappingPushIndex {
                    heap_offset: 0,
                    push_offset: push,
                    heap_index_stride: stride,
                    heap_array_stride: stride,
                    p_embedded_sampler: std::ptr::null(),
                    use_combined_image_sampler_index: vk::FALSE,
                    sampler_heap_offset: 0,
                    sampler_push_offset: push,
                    sampler_heap_index_stride: stride,
                    sampler_heap_array_stride: stride,
                },
            },
        )
    }

    /// `set`, `binding` (a buffer or a ray-tracing structure) read at the device address in the
    /// 8 bytes at `push` in push data.
    pub fn push_address(set: u32, binding: u32, push: u32) -> Self {
        Self::new(
            set,
            binding,
            SOURCE_PUSH_ADDRESS,
            MappingSourceData {
                push_address_offset: push,
            },
        )
    }
}

#[repr(C)]
pub struct ShaderMappingInfo {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub mapping_count: u32,
    pub p_mappings: *const SetAndBindingMapping,
}

// SAFETY: a structure of the `VkPipelineShaderStageCreateInfo` chain, which starts as every one.
unsafe impl vk::ExtendsPipelineShaderStageCreateInfo for ShaderMappingInfo {}

impl ShaderMappingInfo {
    pub fn new(mappings: &[SetAndBindingMapping]) -> Self {
        Self {
            s_type: st::SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO,
            p_next: std::ptr::null(),
            mapping_count: mappings.len() as u32,
            p_mappings: mappings.as_ptr(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Features {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub descriptor_heap: vk::Bool32,
    pub descriptor_heap_capture_replay: vk::Bool32,
}

impl Default for Features {
    fn default() -> Self {
        Self {
            s_type: st::PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES,
            p_next: std::ptr::null_mut(),
            descriptor_heap: vk::FALSE,
            descriptor_heap_capture_replay: vk::FALSE,
        }
    }
}

// SAFETY: as `ShaderMappingInfo`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Features {}
// SAFETY: as above.
unsafe impl vk::ExtendsDeviceCreateInfo for Features {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Properties {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub sampler_heap_alignment: u64,
    pub resource_heap_alignment: u64,
    pub max_sampler_heap_size: u64,
    pub max_resource_heap_size: u64,
    pub min_sampler_heap_reserved_range: u64,
    pub min_sampler_heap_reserved_range_with_embedded: u64,
    pub min_resource_heap_reserved_range: u64,
    pub sampler_descriptor_size: u64,
    pub image_descriptor_size: u64,
    pub buffer_descriptor_size: u64,
    pub sampler_descriptor_alignment: u64,
    pub image_descriptor_alignment: u64,
    pub buffer_descriptor_alignment: u64,
    pub max_push_data_size: u64,
    pub image_capture_replay_opaque_data_size: usize,
    pub max_descriptor_heap_embedded_samplers: u32,
    pub sampler_ycbcr_conversion_count: u32,
    pub sparse_descriptor_heaps: vk::Bool32,
    pub protected_descriptor_heaps: vk::Bool32,
}

impl Default for Properties {
    fn default() -> Self {
        // SAFETY: plain data, zeros valid for every field.
        let mut p: Self = unsafe { std::mem::zeroed() };
        p.s_type = st::PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES;
        p
    }
}

// SAFETY: as `ShaderMappingInfo`.
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for Properties {}

#[repr(C)]
pub struct CustomBorderColorIndex {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub index: u32,
}

// SAFETY: as `ShaderMappingInfo`.
unsafe impl vk::ExtendsSamplerCreateInfo for CustomBorderColorIndex {}

type WriteSamplers = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::SamplerCreateInfo<'_>,
    *const HostAddressRange,
) -> vk::Result;
type WriteResources = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const ResourceDescriptorInfo,
    *const HostAddressRange,
) -> vk::Result;
type BindHeap = unsafe extern "system" fn(vk::CommandBuffer, *const BindHeapInfo);
type PushData = unsafe extern "system" fn(vk::CommandBuffer, *const PushDataInfo);
type RegisterBorder = unsafe extern "system" fn(
    vk::Device,
    *const vk::SamplerCustomBorderColorCreateInfoEXT<'_>,
    vk::Bool32,
    *mut u32,
) -> vk::Result;

/// The extension's functions.
#[derive(Clone, Copy)]
pub struct Fns {
    pub write_samplers: WriteSamplers,
    pub write_resources: WriteResources,
    pub bind_sampler_heap: BindHeap,
    pub bind_resource_heap: BindHeap,
    pub push_data: PushData,
    pub register_border: RegisterBorder,
}

impl Fns {
    /// The functions of `device`, or none where any is missing.
    pub fn load(instance: &ash::Instance, device: vk::Device) -> Option<Self> {
        let get = |name: &std::ffi::CStr| unsafe {
            (instance.fp_v1_0().get_device_proc_addr)(device, name.as_ptr())
        };
        // SAFETY: each pointer is the driver's function of that name, whose type the header gives.
        unsafe {
            Some(Self {
                write_samplers: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<WriteSamplers>>(
                    get(c"vkWriteSamplerDescriptorsEXT"),
                )?,
                write_resources: std::mem::transmute::<
                    vk::PFN_vkVoidFunction,
                    Option<WriteResources>,
                >(get(c"vkWriteResourceDescriptorsEXT"))?,
                bind_sampler_heap: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<BindHeap>>(
                    get(c"vkCmdBindSamplerHeapEXT"),
                )?,
                bind_resource_heap: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<BindHeap>>(
                    get(c"vkCmdBindResourceHeapEXT"),
                )?,
                push_data: std::mem::transmute::<vk::PFN_vkVoidFunction, Option<PushData>>(get(
                    c"vkCmdPushDataEXT",
                ))?,
                register_border: std::mem::transmute::<
                    vk::PFN_vkVoidFunction,
                    Option<RegisterBorder>,
                >(get(c"vkRegisterCustomBorderColorEXT"))?,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sizes of the header's structures on a 64-bit target.
    #[test]
    fn layouts_match_the_header() {
        assert_eq!(size_of::<HostAddressRange>(), 16);
        assert_eq!(size_of::<DeviceAddressRange>(), 16);
        assert_eq!(size_of::<TexelBufferDescriptorInfo>(), 40);
        assert_eq!(size_of::<ImageDescriptorInfo>(), 32);
        assert_eq!(size_of::<ResourceDescriptorInfo>(), 32);
        assert_eq!(size_of::<BindHeapInfo>(), 48);
        assert_eq!(size_of::<PushDataInfo>(), 40);
        assert_eq!(size_of::<MappingConstantOffset>(), 24);
        assert_eq!(size_of::<MappingIndirectIndex>(), 56);
        assert_eq!(size_of::<MappingSourceData>(), 56);
        assert_eq!(size_of::<SetAndBindingMapping>(), 96);
        assert_eq!(size_of::<Properties>(), 152);
        assert_eq!(std::mem::offset_of!(SetAndBindingMapping, source_data), 40);
    }
}

/// A device's descriptor heaps, where it has the extension on ([`crate::Caps::descriptor_heap`]).
pub(crate) struct HeapMode {
    pub fns: Fns,
    pub props: Properties,
    /// Bytes from one view slot to the next: the larger of an image's and a buffer's descriptor
    /// (each a power of two, at least its alignment), so any view fits any slot.
    pub view_stride: u32,
    /// Bytes from one sampler slot to the next.
    pub sampler_stride: u32,
    /// Custom border colors registered, by their bits: each once, with its index.
    pub borders: std::sync::Mutex<std::collections::HashMap<[u32; 4], u32>>,
    /// The samplers embedded in programs so far (static samplers, one handle a description),
    /// each with the one create info every mapping of it points at: the device takes
    /// `maxDescriptorHeapEmbeddedSamplers` distinct ones.
    pub(crate) embedded:
        std::sync::Mutex<std::collections::HashMap<vk::Sampler, Box<crate::sampler::SamplerInfo>>>,
}

impl HeapMode {
    /// The heap functions and limits of `physical`, or none where a function is missing.
    pub fn load(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: vk::Device,
    ) -> Option<Self> {
        let fns = Fns::load(instance, device)?;
        let mut props = Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
        props.p_next = std::ptr::null_mut();
        let view_stride = props
            .image_descriptor_size
            .max(props.buffer_descriptor_size)
            .max(props.image_descriptor_alignment)
            .max(props.buffer_descriptor_alignment) as u32;
        let sampler_stride = props
            .sampler_descriptor_size
            .max(props.sampler_descriptor_alignment) as u32;
        if view_stride == 0 || sampler_stride == 0 {
            return None;
        }
        Some(Self {
            fns,
            props,
            view_stride,
            sampler_stride,
            borders: std::sync::Mutex::default(),
            embedded: std::sync::Mutex::default(),
        })
    }

    /// The most view slots a heap may have, past its reserved range and the spare slots
    /// ([`crate::descriptor`]).
    pub fn most_views(&self) -> u32 {
        let usable = self
            .props
            .max_resource_heap_size
            .saturating_sub(self.props.min_resource_heap_reserved_range);
        (usable / u64::from(self.view_stride)).min(u64::from(u32::MAX / 2)) as u32
    }

    /// The most sampler slots a heap may have, past its reserved range.
    pub fn most_samplers(&self) -> u32 {
        let usable = self
            .props
            .max_sampler_heap_size
            .saturating_sub(self.props.min_sampler_heap_reserved_range_with_embedded);
        (usable / u64::from(self.sampler_stride)).min(u64::from(u32::MAX / 2)) as u32
    }
}

// SAFETY: plain data; its chain pointer is null once queried (`HeapMode::load`).
unsafe impl Send for Properties {}
// SAFETY: as above.
unsafe impl Sync for Properties {}
