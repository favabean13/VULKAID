//! The instance, the device and its queues.
//!
//! A device is taken only if it has everything the title's programs and the layer's D3D12 use
//! of the host need ([`required`]); what only some features need ([`Caps`]) is enabled where
//! the device has it, and the parts that need it are refused at their own creation.

use std::ffi::{CStr, CString, c_char};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::error::{Error, Result, vk_err};

/// What a device has beyond what is required.
#[derive(Debug, Clone, Copy, Default)]
pub struct Caps {
    /// `VK_EXT_mesh_shader`: the title's mesh programs.
    pub mesh_shader: bool,
    /// `VK_KHR_ray_query` and `VK_KHR_acceleration_structure`: the ray-query sites, and
    /// structures in the view heap (`crate::structure`).
    pub ray_query: bool,
    /// `VK_EXT_external_memory_host`: the title's memory seen by the card in place.
    pub external_memory_host: bool,
    /// `VK_EXT_shader_image_atomic_int64`.
    pub image_atomic_int64: bool,
    /// `VK_KHR_fragment_shader_barycentric` (`GetAttributeAtVertex`).
    pub barycentrics: bool,
    /// `VK_EXT_shader_stencil_export` (`SV_StencilRef`).
    pub stencil_export: bool,
    /// `VK_EXT_fragment_shader_interlock` (rasterizer-ordered views).
    pub pixel_interlock: bool,
    /// `depthBounds`: the depth bounds test (`OMSetDepthBounds`). Without it a pipeline's
    /// bounds test is left out.
    pub depth_bounds: bool,
    /// `VK_EXT_depth_clip_enable`: depth clipping apart from clamping, as D3D12 has it. Without
    /// it a pipeline without depth clipping clamps instead (`depthClamp`).
    pub depth_clip: bool,
    /// `VK_EXT_depth_bias_control` with `depthBiasExact`: a pipeline's constant depth bias is
    /// counted in its depth format's least step and added as is, as D3D12 has it. Without it the
    /// driver's step for fixed-point formats and its scaling stand.
    pub depth_bias_exact: bool,
    /// `VK_EXT_vertex_attribute_divisor`: instance data stepped by more than one instance, or
    /// by none (`InstanceDataStepRate`).
    pub instance_step_rate: bool,
    /// `VK_EXT_conservative_rasterization`.
    pub conservative: bool,
    /// `VK_EXT_custom_border_color` without formats: border colors other than Vulkan's three.
    pub border_colors: bool,
    /// `VK_EXT_image_view_min_lod`: a view's least level of detail (D3D12's
    /// `ResourceMinLODClamp`, which streamed textures are viewed with).
    pub min_lod: bool,
    /// Crash breadcrumbs: lists mark each command they run ([`DeviceOptions::breadcrumbs`]).
    pub breadcrumbs: bool,
    /// `VK_AMD_buffer_marker`: breadcrumbs written by the pipeline's stages, inside rendering
    /// passes too (without it they are buffer writes, which close passes and wait).
    pub buffer_marker: bool,
    /// `VK_NV_device_diagnostic_checkpoints`: breadcrumbs as the driver's checkpoints, read
    /// from each queue after a loss ([`Device::lost_checkpoints`]); with breadcrumbs, where the
    /// device has no AMD marker.
    pub checkpoints: bool,
    /// `VK_EXT_device_fault`: what the driver tells of a lost device ([`Device::fault_report`]).
    pub device_fault: bool,
    /// 16-bit floats in programs.
    pub float16: bool,
    /// `VK_EXT_memory_budget`: the system's budget of memory for the process
    /// ([`Device::memory_budget`]).
    pub memory_budget: bool,
    /// `VK_EXT_debug_utils`: lists' markers and objects' names reach captures.
    pub debug_labels: bool,
    /// Reserved buffers (`sparseBinding`, `sparseResidencyBuffer`, and a graphics queue that
    /// binds sparse memory): D3D12's tiled resources tier 1 for buffers.
    pub sparse_buffers: bool,
    /// Reads of a reserved buffer's tiles with no memory read zeros (`residencyNonResidentStrict`):
    /// D3D12's tier 2.
    pub sparse_strict: bool,
    /// `VK_KHR_swapchain` (only with `VK_KHR_surface` among the surface extensions).
    pub swapchain: bool,
    /// `VK_EXT_swapchain_colorspace`: swap chains in HDR10's color space (and others than
    /// sRGB's).
    pub color_spaces: bool,
    /// `VK_EXT_hdr_metadata`: a swap chain's HDR10 mastering metadata.
    pub hdr_metadata: bool,
    /// `VK_NV_low_latency2` with `VK_KHR_present_id`: Reflex's sleep and markers on swap chains
    /// (`crate::latency`).
    pub low_latency: bool,
    /// `VK_EXT_descriptor_heap` (unless `LARP_VK_HEAPS=0`): the view and sampler heaps are
    /// memory the programs read through, and root signatures map onto them
    /// ([`crate::descriptor`]), lifting the limit of one descriptor set (NVIDIA's 1,048,576
    /// views, less what a mutable slot counts against every kind).
    pub descriptor_heap: bool,
    /// `VK_KHR_pipeline_binary`, with `LARP_VK_BINARIES=1`: a pipeline's compiled code is given
    /// out and taken back pipeline by pipeline ([`crate::binaries`]), not held in one pipeline
    /// cache for the whole process. Off by default: on NVIDIA (621.47) a translated pipeline's
    /// binaries were some 1.8 MB compressed, and capturing them bypassed the driver's own disk
    /// cache, so every pipeline was compiled cold (6 to 10 s each, against some 40 ms from it).
    pub pipeline_binary: bool,
    /// The smallest and largest subgroups the device runs (`VK_EXT_subgroup_size_control`).
    pub subgroup_sizes: (u32, u32),
    /// The stages whose programs may ask for a subgroup size.
    pub subgroup_size_stages: vk::ShaderStageFlags,
    /// Subgroup operations in vertex programs (every NVIDIA and AMD device the port is for has
    /// them; Mesa's lavapipe does not). A vertex program that uses them needs it.
    pub vertex_subgroups: bool,
    /// `VK_KHR_shader_maximal_reconvergence`: programs may ask that a subgroup's lanes regroup
    /// where their branches and loops end, before the next subgroup operation, as NVIDIA's D3D12
    /// compiler regroups them (`MaximallyReconvergesKHR`).
    pub maximal_reconvergence: bool,
    /// `shaderSignedZeroInfNanPreserveFloat32`: programs may ask that 32-bit floats keep NaNs,
    /// infinities and signed zeros, so the compiler keeps the console code's NaN guards.
    pub nan_preserve32: bool,
    /// `VK_EXT_primitive_topology_list_restart`, turned on with `LARP_LIST_RESTART=1`: an index
    /// of all ones cuts list draws too when the pipeline has a strip cut value.
    pub list_restart: bool,
}

/// How to make a [`Device`].
#[derive(Debug, Clone, Default)]
pub struct DeviceOptions {
    /// The Khronos validation layer, where installed (also with `LARP_VK_VALIDATION=1`).
    pub validation: bool,
    /// Crash breadcrumbs (also with `LARP_VK_BREADCRUMBS=1`): each list marks every command it
    /// runs in memory the CPU reads after a loss of the device (`List::breadcrumbs`), as D3D12's
    /// device-removed data's automatic breadcrumbs do.
    pub breadcrumbs: bool,
    /// A device whose name contains this (also `LARP_VK_DEVICE`); else the first discrete one.
    pub device: Option<String>,
    /// The device of this `deviceUUID` ([`crate::Adapter::uuid`]), before [`Self::device`].
    pub uuid: Option<[u8; 16]>,
    /// Instance extensions for a window surface (`VK_KHR_surface`, `VK_KHR_win32_surface`).
    pub surface_extensions: Vec<CString>,
    /// What [`Device::pipeline_cache_data`] gave last run, for the pipelines to be made from
    /// (the driver ignores data of another device or driver version).
    pub pipeline_cache: Vec<u8>,
    /// The library to load Vulkan from in place of the system's loader (also
    /// `LARP_VK_LOADER`): Streamline's `sl.interposer.dll`, which hooks the instance, the device
    /// and the swap chain made through it.
    pub loader: Option<std::path::PathBuf>,
    /// Instance and device extensions a vendor's library asks for (NGX's lists, for DLSS):
    /// each enabled where the system has it ([`Device::instance_extensions`],
    /// [`Device::device_extensions`] say which were).
    pub extra_instance_extensions: Vec<CString>,
    pub extra_device_extensions: Vec<CString>,
    /// Queues made beside the three, for a vendor's library to submit to on its own (Streamline's
    /// frame generation asks for some): as many as the families have left ([`Device::spare`]).
    pub spare_queues: SpareQueues,
}

/// How many queues of each kind [`DeviceOptions::spare_queues`] asks for.
#[derive(Debug, Default, Clone, Copy)]
pub struct SpareQueues {
    /// Of the graphics family.
    pub graphics: u32,
    /// Of the compute-only family, else of the graphics one.
    pub compute: u32,
}

/// The memory the system lets the process use, and what it uses ([`Device::memory_budget`]),
/// in bytes: `(budget, usage)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryBudget {
    /// The card's own memory (D3D12's local segment group).
    pub local: (u64, u64),
    /// The PC's memory the card reads (the non-local group).
    pub shared: (u64, u64),
}

/// What a vendor's library is given of the device to work on it (NGX's, AMD's FidelityFX's
/// and Streamline's Vulkan initialization).
#[derive(Clone, Copy)]
pub struct Handles {
    pub instance: vk::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: vk::Device,
    pub get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pub get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

impl DeviceOptions {
    /// Options for a device that presents to windows of `display` (the instance extensions
    /// its surfaces need).
    pub fn for_display(display: raw_window_handle::RawDisplayHandle) -> Result<Self> {
        let names = ash_window::enumerate_required_extensions(display)
            .map_err(vk_err("the surface extensions of the display"))?;
        Ok(Self {
            surface_extensions: names
                .iter()
                .map(|&n| unsafe { CStr::from_ptr(n) }.to_owned())
                .collect(),
            ..Default::default()
        })
    }

    /// Options for a device that presents to surfaces of no window (`VK_EXT_headless_surface`:
    /// tests, and runs with nothing shown).
    pub fn headless() -> Self {
        Self {
            surface_extensions: vec![
                ash::khr::surface::NAME.to_owned(),
                ash::ext::headless_surface::NAME.to_owned(),
            ],
            ..Default::default()
        }
    }
}

/// One of the device's three queues, as `larp-gpu` has them on D3D12.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueKind {
    /// The title's graphics queue and the layer's own work.
    Graphics,
    /// The title's compute queues: a compute-only family where the device has one.
    Compute,
    /// Copies: a transfer-only family where the device has one.
    Transfer,
}

/// A queue. Several kinds may share one Vulkan queue; they then share its lock (Vulkan has a
/// queue used by one thread at a time).
#[derive(Clone)]
pub struct Queue {
    pub raw: vk::Queue,
    pub family: u32,
    /// Its index in the family.
    pub index: u32,
    /// What its family does (graphics, compute, transfer).
    pub flags: vk::QueueFlags,
    pub(crate) lock: Arc<Mutex<()>>,
}

impl Queue {
    /// The queue's lock, for a vendor's library that submits to it or presents on it: nothing
    /// of this crate's uses the queue while it is held.
    pub fn hold(&self) -> std::sync::MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub struct Device {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub raw: ash::Device,
    pub(crate) push: ash::khr::push_descriptor::Device,
    /// `vkCmdDrawMeshTasksEXT` and its kin, where the device has mesh programs.
    pub(crate) mesh: Option<ash::ext::mesh_shader::Device>,
    /// `vkCmdBindIndexBuffer2KHR` (an index buffer bound with its size: indices past it
    /// read 0, as D3D12's do).
    pub(crate) maintenance5: ash::khr::maintenance5::Device,
    /// Acceleration structures' commands, where the device has ray queries.
    pub(crate) accel: Option<ash::khr::acceleration_structure::Device>,
    /// `vkCmdWriteBufferMarker2AMD` (loaded with `VK_KHR_synchronization2`'s functions), with
    /// breadcrumbs where the device has `VK_AMD_buffer_marker`.
    pub(crate) marker: Option<ash::khr::synchronization2::Device>,
    /// `vkCmdSetCheckpointNV`, with breadcrumbs where the device has
    /// `VK_NV_device_diagnostic_checkpoints` and no AMD marker.
    pub(crate) checkpoints: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    /// `vkGetDeviceFaultInfoEXT`, where the device has it.
    pub(crate) fault: Option<ash::ext::device_fault::Device>,
    /// Calibrated timestamps ([`Device::clock_calibration`]), where the device has them.
    pub(crate) clock: Option<crate::query::Clock>,
    /// `minAccelerationStructureScratchOffsetAlignment` (1 without ray queries).
    pub(crate) scratch_align: u64,
    /// `maxPushDescriptors`: the bindings set 1 may have.
    pub(crate) max_push_descriptors: u32,
    pub caps: Caps,
    pub props: vk::PhysicalDeviceProperties,
    pub(crate) memory: vk::PhysicalDeviceMemoryProperties,
    pub(crate) queues: [Queue; 3],
    /// [`DeviceOptions::spare_queues`] made: graphics, then compute.
    pub(crate) spare: (Vec<Queue>, Vec<Queue>),
    /// The families of the queues, where there are more than one: resources are shared by
    /// them all ([`Device::shared_buffer`]), as D3D12's are by its queues, with no transfers
    /// of ownership.
    families: Vec<u32>,
    instance_extensions: Vec<CString>,
    device_extensions: Vec<CString>,
    /// The pipelines' cache (D3D12's cached pipeline blobs, kept for the whole device).
    pub pipeline_cache: vk::PipelineCache,
    /// Samplers made, by their description (`crate::sampler`).
    pub(crate) samplers: Mutex<std::collections::HashMap<[u32; 14], vk::Sampler>>,
    /// The description of each sampler made, by its handle (descriptors in a heap are written
    /// from descriptions).
    pub(crate) sampler_descs: Mutex<std::collections::HashMap<vk::Sampler, crate::SamplerDesc>>,
    /// Buffers by address and textures not yet in their layout (`crate::resource`).
    pub(crate) resources: crate::resource::Registry,
    pub(crate) count_dispatch: Mutex<Option<crate::indirect::CountDispatch>>,
    debug: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// With breadcrumbs: the messenger told each range of addresses bound and unbound
    /// (`crate::addresses`).
    bindings: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    /// Debug labels and object names, where the instance has `VK_EXT_debug_utils`.
    pub(crate) labels: Option<ash::ext::debug_utils::Device>,
    /// Validation messages of error severity so far (with validation on).
    validation_errors: Box<AtomicU32>,
    /// Every list's breadcrumbs, with breadcrumbs on ([`Device::lost_lists`]).
    pub(crate) crumb_lists: Mutex<Vec<std::sync::Weak<crate::breadcrumbs::Shared>>>,
    /// With breadcrumbs on: pipelines' names by raw handle ([`Device::name_pipeline`]).
    pub(crate) pipeline_names: Mutex<std::collections::HashMap<u64, String>>,
    /// The root layouts whose user data sets read each ring buffer ([`Device::ring_gone`]).
    rings: Mutex<RingReaders>,
    /// `VK_EXT_descriptor_heap`'s functions and limits, where it is on.
    pub(crate) heap: Option<crate::heapapi::HeapMode>,
    /// `VK_KHR_pipeline_binary`'s functions, where it is on.
    pub(crate) binary: Option<crate::binary::Fns>,
}

/// Each ring buffer's readers: the user data sets of the root layouts that read it.
type RingReaders =
    std::collections::HashMap<vk::Buffer, Vec<std::sync::Weak<Mutex<crate::root::UserSets>>>>;

/// A device opened ([`Device::open`]).
struct Opened {
    physical: vk::PhysicalDevice,
    raw: ash::Device,
    caps: Caps,
    props: vk::PhysicalDeviceProperties,
    memory: vk::PhysicalDeviceMemoryProperties,
    queues: [Queue; 3],
    spare: (Vec<Queue>, Vec<Queue>),
    device_extensions: Vec<CString>,
}

/// A device made ([`Device::create`]).
struct Created {
    raw: ash::Device,
    queues: [Queue; 3],
    spare: (Vec<Queue>, Vec<Queue>),
    extensions: Vec<CString>,
}

/// The device extensions every device must have.
const REQUIRED_EXTENSIONS: [&CStr; 4] = [
    ash::ext::mutable_descriptor_type::NAME,
    ash::ext::robustness2::NAME,
    ash::khr::push_descriptor::NAME,
    // (each typed buffer view says what it is used for: buffers are made for every use)
    ash::khr::maintenance5::NAME,
];

/// Subgroup operations the translated programs use, in every stage they run in.
const SUBGROUP_OPS: vk::SubgroupFeatureFlags = vk::SubgroupFeatureFlags::from_raw(
    vk::SubgroupFeatureFlags::BASIC.as_raw()
        | vk::SubgroupFeatureFlags::VOTE.as_raw()
        | vk::SubgroupFeatureFlags::ARITHMETIC.as_raw()
        | vk::SubgroupFeatureFlags::BALLOT.as_raw()
        | vk::SubgroupFeatureFlags::SHUFFLE.as_raw()
        | vk::SubgroupFeatureFlags::QUAD.as_raw(),
);

/// A physical device's features as queried, kept to enable them again.
/// `VK_KHR_compute_shader_derivatives` (newer than ash's registry).
const KHR_COMPUTE_SHADER_DERIVATIVES: &CStr = c"VK_KHR_compute_shader_derivatives";

#[derive(Clone, Copy, Default)]
struct Features {
    core: vk::PhysicalDeviceFeatures,
    v11: vk::PhysicalDeviceVulkan11Features<'static>,
    v12: vk::PhysicalDeviceVulkan12Features<'static>,
    v13: vk::PhysicalDeviceVulkan13Features<'static>,
    mutable: vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT<'static>,
    robustness2: vk::PhysicalDeviceRobustness2FeaturesEXT<'static>,
    mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>,
    ray_query: vk::PhysicalDeviceRayQueryFeaturesKHR<'static>,
    accel: vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'static>,
    int64_image: vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT<'static>,
    bary: vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR<'static>,
    interlock: vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT<'static>,
    depth_clip: vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'static>,
    bias: vk::PhysicalDeviceDepthBiasControlFeaturesEXT<'static>,
    divisor: vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT<'static>,
    maintenance5: vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>,
    /// (`VK_KHR_compute_shader_derivatives`' structure is NV's, promoted: one type, one layout)
    derivatives: vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'static>,
    border: vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'static>,
    min_lod: vk::PhysicalDeviceImageViewMinLodFeaturesEXT<'static>,
    fault: vk::PhysicalDeviceFaultFeaturesEXT<'static>,
    present_id: vk::PhysicalDevicePresentIdFeaturesKHR<'static>,
    reconvergence: vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static>,
    list_restart: vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'static>,
    heap: crate::heapapi::Features,
    binary: crate::binary::Features,
}

/// The optional extensions, each with what else it needs.
struct Optional {
    mesh: bool,
    ray_query: bool,
    external_memory_host: bool,
    int64_image: bool,
    bary: bool,
    stencil_export: bool,
    interlock: bool,
    depth_clip: bool,
    bias: bool,
    divisor: bool,
    conservative: bool,
    border: bool,
    min_lod: bool,
    /// (required: its features are read only where the device has it)
    maintenance5: bool,
    /// `VK_KHR_compute_shader_derivatives`, else NV's: derivatives in compute programs (the
    /// replacement programs DXC compiled ask for them).
    derivatives: Option<&'static CStr>,
    swapchain: bool,
    hdr_metadata: bool,
    /// `VK_NV_low_latency2` and the `VK_KHR_present_id` it needs.
    low_latency: bool,
    /// (enabled with breadcrumbs alone)
    marker: bool,
    /// (enabled with breadcrumbs alone, where there is no AMD marker)
    checkpoints: bool,
    fault: bool,
    memory_budget: bool,
    /// `VK_KHR_calibrated_timestamps`, else `EXT`'s.
    calibrated: Option<&'static CStr>,
    /// (off with `LARP_VK_HEAPS=0`)
    descriptor_heap: bool,
    /// (on with `LARP_VK_BINARIES=1`)
    binary: bool,
    /// `VK_EXT_device_address_binding_report` (with breadcrumbs alone): `crate::addresses`.
    address_report: bool,
    /// `VK_KHR_shader_maximal_reconvergence`.
    reconvergence: bool,
    /// `VK_EXT_primitive_topology_list_restart`.
    list_restart: bool,
}

impl Optional {
    fn of(has: &dyn Fn(&CStr) -> bool) -> Self {
        Self {
            mesh: has(ash::ext::mesh_shader::NAME),
            ray_query: has(ash::khr::ray_query::NAME)
                && has(ash::khr::acceleration_structure::NAME)
                && has(ash::khr::deferred_host_operations::NAME),
            external_memory_host: has(ash::ext::external_memory_host::NAME),
            int64_image: has(ash::ext::shader_image_atomic_int64::NAME),
            bary: has(ash::khr::fragment_shader_barycentric::NAME),
            stencil_export: has(ash::ext::shader_stencil_export::NAME),
            interlock: has(ash::ext::fragment_shader_interlock::NAME),
            depth_clip: has(ash::ext::depth_clip_enable::NAME),
            bias: has(ash::ext::depth_bias_control::NAME),
            divisor: has(ash::ext::vertex_attribute_divisor::NAME),
            conservative: has(ash::ext::conservative_rasterization::NAME),
            border: has(ash::ext::custom_border_color::NAME),
            min_lod: has(ash::ext::image_view_min_lod::NAME),
            maintenance5: has(ash::khr::maintenance5::NAME),
            derivatives: [
                KHR_COMPUTE_SHADER_DERIVATIVES,
                ash::nv::compute_shader_derivatives::NAME,
            ]
            .into_iter()
            .find(|n| has(n)),
            swapchain: has(ash::khr::swapchain::NAME),
            hdr_metadata: has(ash::ext::hdr_metadata::NAME),
            low_latency: has(ash::nv::low_latency2::NAME) && has(ash::khr::present_id::NAME),
            marker: has(ash::amd::buffer_marker::NAME),
            checkpoints: has(ash::nv::device_diagnostic_checkpoints::NAME),
            fault: has(ash::ext::device_fault::NAME),
            memory_budget: has(ash::ext::memory_budget::NAME),
            calibrated: [
                ash::khr::calibrated_timestamps::NAME,
                ash::ext::calibrated_timestamps::NAME,
            ]
            .into_iter()
            .find(|n| has(n)),
            descriptor_heap: has(crate::heapapi::NAME)
                && std::env::var_os("LARP_VK_HEAPS").is_none_or(|v| v != "0"),
            binary: has(crate::binary::NAME)
                && std::env::var_os("LARP_VK_BINARIES").is_some_and(|v| v == "1"),
            address_report: has(ash::ext::device_address_binding_report::NAME),
            reconvergence: has(ash::khr::shader_maximal_reconvergence::NAME),
            list_restart: has(ash::ext::primitive_topology_list_restart::NAME),
        }
    }

    fn extensions(&self) -> Vec<&'static CStr> {
        let mut v = Vec::new();
        let mut add = |on: bool, names: &[&'static CStr]| {
            if on {
                v.extend_from_slice(names);
            }
        };
        add(self.mesh, &[ash::ext::mesh_shader::NAME]);
        add(
            self.ray_query,
            &[
                ash::khr::ray_query::NAME,
                ash::khr::acceleration_structure::NAME,
                ash::khr::deferred_host_operations::NAME,
            ],
        );
        add(
            self.external_memory_host,
            &[ash::ext::external_memory_host::NAME],
        );
        add(
            self.int64_image,
            &[ash::ext::shader_image_atomic_int64::NAME],
        );
        add(self.bary, &[ash::khr::fragment_shader_barycentric::NAME]);
        add(
            self.stencil_export,
            &[ash::ext::shader_stencil_export::NAME],
        );
        add(self.interlock, &[ash::ext::fragment_shader_interlock::NAME]);
        add(self.depth_clip, &[ash::ext::depth_clip_enable::NAME]);
        add(self.bias, &[ash::ext::depth_bias_control::NAME]);
        add(self.divisor, &[ash::ext::vertex_attribute_divisor::NAME]);
        add(
            self.conservative,
            &[ash::ext::conservative_rasterization::NAME],
        );
        add(self.border, &[ash::ext::custom_border_color::NAME]);
        add(self.min_lod, &[ash::ext::image_view_min_lod::NAME]);
        add(self.derivatives.is_some(), self.derivatives.as_slice());
        add(self.swapchain, &[ash::khr::swapchain::NAME]);
        add(self.marker, &[ash::amd::buffer_marker::NAME]);
        add(
            self.checkpoints,
            &[ash::nv::device_diagnostic_checkpoints::NAME],
        );
        add(self.fault, &[ash::ext::device_fault::NAME]);
        add(self.memory_budget, &[ash::ext::memory_budget::NAME]);
        add(self.calibrated.is_some(), self.calibrated.as_slice());
        add(self.descriptor_heap, &[crate::heapapi::NAME]);
        add(self.binary, &[crate::binary::NAME]);
        add(
            self.address_report,
            &[ash::ext::device_address_binding_report::NAME],
        );
        add(
            self.swapchain && self.hdr_metadata,
            &[ash::ext::hdr_metadata::NAME],
        );
        add(
            self.swapchain && self.low_latency,
            &[ash::nv::low_latency2::NAME, ash::khr::present_id::NAME],
        );
        add(
            self.reconvergence,
            &[ash::khr::shader_maximal_reconvergence::NAME],
        );
        add(
            self.list_restart,
            &[ash::ext::primitive_topology_list_restart::NAME],
        );
        v
    }
}

/// Queries the features of `pd`, with the structures of the optional extensions it has.
fn query(instance: &ash::Instance, pd: vk::PhysicalDevice, opt: &Optional) -> Features {
    let mut f = Features::default();
    let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
    let mut robustness2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut int64_image = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
    let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
    let mut interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
    let mut depth_clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
    let mut bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
    let mut divisor = vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT::default();
    let mut maintenance5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
    let mut derivatives = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
    let mut border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
    let mut min_lod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
    let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
    let mut present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
    let mut reconvergence = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut list_restart = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default();
    let mut heap = crate::heapapi::Features::default();
    let mut binary = crate::binary::Features::default();
    {
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut mutable)
            .push_next(&mut robustness2);
        if opt.mesh {
            f2 = f2.push_next(&mut mesh);
        }
        if opt.ray_query {
            f2 = f2.push_next(&mut ray_query).push_next(&mut accel);
        }
        if opt.int64_image {
            f2 = f2.push_next(&mut int64_image);
        }
        if opt.bary {
            f2 = f2.push_next(&mut bary);
        }
        if opt.interlock {
            f2 = f2.push_next(&mut interlock);
        }
        if opt.depth_clip {
            f2 = f2.push_next(&mut depth_clip);
        }
        if opt.bias {
            f2 = f2.push_next(&mut bias);
        }
        if opt.divisor {
            f2 = f2.push_next(&mut divisor);
        }
        if opt.maintenance5 {
            f2 = f2.push_next(&mut maintenance5);
        }
        if opt.derivatives.is_some() {
            f2 = f2.push_next(&mut derivatives);
        }
        if opt.border {
            f2 = f2.push_next(&mut border);
        }
        if opt.min_lod {
            f2 = f2.push_next(&mut min_lod);
        }
        if opt.fault {
            f2 = f2.push_next(&mut fault);
        }
        if opt.swapchain && opt.low_latency {
            f2 = f2.push_next(&mut present_id);
        }
        if opt.descriptor_heap {
            f2 = f2.push_next(&mut heap);
        }
        if opt.binary {
            f2 = f2.push_next(&mut binary);
        }
        if opt.reconvergence {
            f2 = f2.push_next(&mut reconvergence);
        }
        if opt.list_restart {
            f2 = f2.push_next(&mut list_restart);
        }
        unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        f.core = f2.features;
    }
    fn unlinked<T: Copy>(mut t: T, next: impl FnOnce(&mut T)) -> T {
        next(&mut t);
        t
    }
    let null = std::ptr::null_mut();
    f.v11 = unlinked(v11, |t| t.p_next = null);
    f.v12 = unlinked(v12, |t| t.p_next = null);
    f.v13 = unlinked(v13, |t| t.p_next = null);
    f.mutable = unlinked(mutable, |t| t.p_next = null);
    f.robustness2 = unlinked(robustness2, |t| t.p_next = null);
    f.mesh = unlinked(mesh, |t| t.p_next = null);
    f.ray_query = unlinked(ray_query, |t| t.p_next = null);
    f.accel = unlinked(accel, |t| t.p_next = null);
    f.int64_image = unlinked(int64_image, |t| t.p_next = null);
    f.bary = unlinked(bary, |t| t.p_next = null);
    f.interlock = unlinked(interlock, |t| t.p_next = null);
    f.depth_clip = unlinked(depth_clip, |t| t.p_next = null);
    f.bias = unlinked(bias, |t| t.p_next = null);
    f.divisor = unlinked(divisor, |t| t.p_next = null);
    f.maintenance5 = unlinked(maintenance5, |t| t.p_next = null);
    f.derivatives = unlinked(derivatives, |t| t.p_next = null);
    f.border = unlinked(border, |t| t.p_next = null);
    f.min_lod = unlinked(min_lod, |t| t.p_next = null);
    f.fault = unlinked(fault, |t| t.p_next = null);
    f.present_id = unlinked(present_id, |t| t.p_next = null);
    f.heap = unlinked(heap, |t| t.p_next = null);
    f.binary = unlinked(binary, |t| t.p_next = null);
    f.reconvergence = unlinked(reconvergence, |t| t.p_next = null);
    f.list_restart = unlinked(list_restart, |t| t.p_next = null);
    f
}

/// What the port cannot run without, by name, and whether `f` has it.
fn required(f: &Features) -> Vec<(&'static str, bool)> {
    let on = |b: vk::Bool32| b == vk::TRUE;
    let (c, v11, v12, v13) = (&f.core, &f.v11, &f.v12, &f.v13);
    vec![
        ("robustBufferAccess", on(c.robust_buffer_access)),
        ("imageCubeArray", on(c.image_cube_array)),
        ("independentBlend", on(c.independent_blend)),
        ("dualSrcBlend", on(c.dual_src_blend)),
        ("logicOp", on(c.logic_op)),
        ("fillModeNonSolid", on(c.fill_mode_non_solid)),
        ("multiViewport", on(c.multi_viewport)),
        ("geometryShader (rectangle lists)", on(c.geometry_shader)),
        ("sampleRateShading", on(c.sample_rate_shading)),
        ("multiDrawIndirect", on(c.multi_draw_indirect)),
        (
            "drawIndirectFirstInstance",
            on(c.draw_indirect_first_instance),
        ),
        ("depthClamp", on(c.depth_clamp)),
        ("depthBiasClamp", on(c.depth_bias_clamp)),
        ("samplerAnisotropy", on(c.sampler_anisotropy)),
        ("textureCompressionBC", on(c.texture_compression_bc)),
        (
            "fragmentStoresAndAtomics",
            on(c.fragment_stores_and_atomics),
        ),
        (
            "vertexPipelineStoresAndAtomics",
            on(c.vertex_pipeline_stores_and_atomics),
        ),
        (
            "shaderImageGatherExtended",
            on(c.shader_image_gather_extended),
        ),
        (
            "shaderStorageImageExtendedFormats",
            on(c.shader_storage_image_extended_formats),
        ),
        (
            "shaderStorageImageReadWithoutFormat",
            on(c.shader_storage_image_read_without_format),
        ),
        (
            "shaderStorageImageWriteWithoutFormat",
            on(c.shader_storage_image_write_without_format),
        ),
        ("shaderClipDistance", on(c.shader_clip_distance)),
        ("shaderCullDistance", on(c.shader_cull_distance)),
        ("shaderFloat64", on(c.shader_float64)),
        ("shaderInt64", on(c.shader_int64)),
        ("shaderInt16", on(c.shader_int16)),
        ("shaderResourceMinLod", on(c.shader_resource_min_lod)),
        (
            "shaderBufferInt64Atomics",
            on(v12.shader_buffer_int64_atomics),
        ),
        ("shaderDrawParameters", on(v11.shader_draw_parameters)),
        ("runtimeDescriptorArray", on(v12.runtime_descriptor_array)),
        (
            "descriptorBindingPartiallyBound",
            on(v12.descriptor_binding_partially_bound),
        ),
        (
            "descriptorBindingUpdateUnusedWhilePending",
            on(v12.descriptor_binding_update_unused_while_pending),
        ),
        (
            "descriptorBindingVariableDescriptorCount",
            on(v12.descriptor_binding_variable_descriptor_count),
        ),
        (
            "descriptorBindingSampledImageUpdateAfterBind",
            on(v12.descriptor_binding_sampled_image_update_after_bind),
        ),
        (
            "descriptorBindingStorageImageUpdateAfterBind",
            on(v12.descriptor_binding_storage_image_update_after_bind),
        ),
        (
            "descriptorBindingStorageBufferUpdateAfterBind",
            on(v12.descriptor_binding_storage_buffer_update_after_bind),
        ),
        (
            "descriptorBindingUniformTexelBufferUpdateAfterBind",
            on(v12.descriptor_binding_uniform_texel_buffer_update_after_bind),
        ),
        (
            "descriptorBindingStorageTexelBufferUpdateAfterBind",
            on(v12.descriptor_binding_storage_texel_buffer_update_after_bind),
        ),
        (
            "shaderSampledImageArrayNonUniformIndexing",
            on(v12.shader_sampled_image_array_non_uniform_indexing),
        ),
        (
            "shaderStorageImageArrayNonUniformIndexing",
            on(v12.shader_storage_image_array_non_uniform_indexing),
        ),
        (
            "shaderStorageBufferArrayNonUniformIndexing",
            on(v12.shader_storage_buffer_array_non_uniform_indexing),
        ),
        (
            "shaderUniformTexelBufferArrayNonUniformIndexing",
            on(v12.shader_uniform_texel_buffer_array_non_uniform_indexing),
        ),
        (
            "shaderStorageTexelBufferArrayNonUniformIndexing",
            on(v12.shader_storage_texel_buffer_array_non_uniform_indexing),
        ),
        ("timelineSemaphore", on(v12.timeline_semaphore)),
        ("bufferDeviceAddress", on(v12.buffer_device_address)),
        ("scalarBlockLayout", on(v12.scalar_block_layout)),
        ("hostQueryReset", on(v12.host_query_reset)),
        ("drawIndirectCount", on(v12.draw_indirect_count)),
        ("shaderOutputLayer", on(v12.shader_output_layer)),
        (
            "shaderOutputViewportIndex",
            on(v12.shader_output_viewport_index),
        ),
        (
            "samplerMirrorClampToEdge",
            on(v12.sampler_mirror_clamp_to_edge),
        ),
        ("synchronization2", on(v13.synchronization2)),
        ("dynamicRendering", on(v13.dynamic_rendering)),
        ("maintenance4", on(v13.maintenance4)),
        (
            "shaderDemoteToHelperInvocation",
            on(v13.shader_demote_to_helper_invocation),
        ),
        ("subgroupSizeControl", on(v13.subgroup_size_control)),
        ("computeFullSubgroups", on(v13.compute_full_subgroups)),
        (
            "mutableDescriptorType",
            on(f.mutable.mutable_descriptor_type),
        ),
        (
            "robustBufferAccess2",
            on(f.robustness2.robust_buffer_access2),
        ),
        ("robustImageAccess2", on(f.robustness2.robust_image_access2)),
        ("nullDescriptor", on(f.robustness2.null_descriptor)),
        ("maintenance5", on(f.maintenance5.maintenance5)),
        ("samplerFilterMinmax", on(v12.sampler_filter_minmax)),
    ]
}

impl Device {
    /// The instance and the first device (by [`DeviceOptions::device`], else discrete first)
    /// that has everything required, with everything it has of the rest enabled.
    pub fn new(options: &DeviceOptions) -> Result<Arc<Self>> {
        let loader = options
            .loader
            .clone()
            .or_else(|| std::env::var_os("LARP_VK_LOADER").map(Into::into));
        let entry = match &loader {
            Some(path) => unsafe { ash::Entry::load_from(path) }
                .map_err(|e| Error::Load(format!("{}: {e}", path.display())))?,
            None => unsafe { ash::Entry::load() }.map_err(|e| Error::Load(e.to_string()))?,
        };
        let version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(vk_err("vkEnumerateInstanceVersion"))?
            .unwrap_or(vk::API_VERSION_1_0);
        if version < vk::API_VERSION_1_3 {
            return Err(Error::Load(format!(
                "the Vulkan loader is {}.{}; 1.3 is needed",
                vk::api_version_major(version),
                vk::api_version_minor(version)
            )));
        }
        let validation =
            options.validation || std::env::var_os("LARP_VK_VALIDATION").is_some_and(|v| v != "0");
        let layer = c"VK_LAYER_KHRONOS_validation";
        let has_layer = validation
            && unsafe { entry.enumerate_instance_layer_properties() }
                .unwrap_or_default()
                .iter()
                .any(|l| l.layer_name_as_c_str() == Ok(layer));
        if validation && !has_layer {
            tracing::warn!(
                "Vulkan validation asked for, but the Khronos validation layer is not installed"
            );
        }
        let mut layers: Vec<*const c_char> = Vec::new();
        let mut instance_exts: Vec<*const c_char> = options
            .surface_extensions
            .iter()
            .map(|e| e.as_ptr())
            .collect();
        if has_layer {
            layers.push(layer.as_ptr());
        }
        // Color spaces beyond sRGB's (HDR10) for swap chains, where there are surfaces.
        let available =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let has_instance = |n: &CStr| {
            available
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(n))
        };
        // Debug labels and names (PIX's markers on D3D12; captures show them), and validation's
        // messages: wherever the loader has them (the validation layer brings its own).
        let labels = has_layer || has_instance(ash::ext::debug_utils::NAME);
        if labels {
            instance_exts.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let color_spaces = !options.surface_extensions.is_empty()
            && has_instance(ash::ext::swapchain_colorspace::NAME);
        if color_spaces {
            instance_exts.push(ash::ext::swapchain_colorspace::NAME.as_ptr());
        }
        for e in &options.extra_instance_extensions {
            let named = instance_exts
                .iter()
                .any(|&n| unsafe { CStr::from_ptr(n) } == e.as_c_str());
            if !named {
                if has_instance(e) {
                    instance_exts.push(e.as_ptr());
                } else {
                    tracing::warn!("instance extension {e:?} asked for, but not there");
                }
            }
        }
        let instance_extensions: Vec<CString> = instance_exts
            .iter()
            .map(|&n| unsafe { CStr::from_ptr(n) }.to_owned())
            .collect();
        let app = vk::ApplicationInfo::default()
            .application_name(c"bandaid")
            .engine_name(c"larp")
            .api_version(vk::API_VERSION_1_3);
        let validation_errors = Box::new(AtomicU32::new(0));
        let mut messenger = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .pfn_user_callback(Some(debug_message))
            .user_data(&*validation_errors as *const AtomicU32 as *mut _);
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&instance_exts);
        if has_layer {
            // (the instance's creation and destruction are validated too)
            info = info.push_next(&mut messenger);
        }
        let instance =
            unsafe { entry.create_instance(&info, None) }.map_err(vk_err("vkCreateInstance"))?;
        let debug = if has_layer {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
            match unsafe { du.create_debug_utils_messenger(&messenger, None) } {
                Ok(m) => Some((du, m)),
                Err(e) => {
                    tracing::warn!("no validation messages: {e}");
                    None
                }
            }
        } else {
            None
        };
        // With breadcrumbs: each range of the card's addresses bound and unbound, told to
        // `crate::addresses` (the device asks for the report where it has it, `Self::open`).
        let bindings = (labels && breadcrumbs_asked(options))
            .then(|| {
                let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
                let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                    .message_severity(
                        vk::DebugUtilsMessageSeverityFlagsEXT::INFO
                            | vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE
                            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                            | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR,
                    )
                    .message_type(vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING)
                    .pfn_user_callback(Some(crate::addresses::report));
                match unsafe { du.create_debug_utils_messenger(&info, None) } {
                    Ok(m) => {
                        crate::addresses::start();
                        Some((du, m))
                    }
                    Err(e) => {
                        tracing::warn!("no address binding reports: {e}");
                        None
                    }
                }
            })
            .flatten();
        match Self::open(&entry, &instance, options) {
            Ok(Opened {
                physical,
                raw,
                mut caps,
                props,
                memory,
                queues,
                spare,
                device_extensions,
            }) => {
                // Raw buffer views and root views begin on 16 bytes, as D3D12's raw views must
                // (`larp-gpu` aligns them down and the programs add the rest): a device that
                // asks more of storage buffers' offsets reads them from elsewhere.
                let align = props.limits.min_storage_buffer_offset_alignment;
                if align > 16 {
                    tracing::warn!(
                        align,
                        "the device's storage buffers begin on {align} bytes, buffer views on 16: \
                         programs may read buffers wrongly"
                    );
                }
                caps.color_spaces = color_spaces && caps.swapchain;
                caps.debug_labels = labels;
                // (mappings go to the graphics queue, as `larp-gpu` sends them)
                let families =
                    unsafe { instance.get_physical_device_queue_family_properties(physical) };
                caps.sparse_buffers &= families[queues[0].family as usize]
                    .queue_flags
                    .contains(vk::QueueFlags::SPARSE_BINDING);
                caps.sparse_strict &= caps.sparse_buffers;
                let push = ash::khr::push_descriptor::Device::new(&instance, &raw);
                let maintenance5 = ash::khr::maintenance5::Device::new(&instance, &raw);
                let heap = caps
                    .descriptor_heap
                    .then(|| crate::heapapi::HeapMode::load(&instance, physical, raw.handle()))
                    .flatten();
                caps.descriptor_heap = heap.is_some();
                let binary = caps
                    .pipeline_binary
                    .then(|| crate::binary::Fns::load(&instance, physical, raw.handle()))
                    .flatten();
                caps.pipeline_binary = binary.is_some();
                if let Some(h) = &heap {
                    let p = &h.props;
                    tracing::info!(
                        view_stride = h.view_stride,
                        sampler_stride = h.sampler_stride,
                        views = h.most_views(),
                        samplers = h.most_samplers(),
                        max_resource_heap = p.max_resource_heap_size,
                        max_sampler_heap = p.max_sampler_heap_size,
                        resource_reserved = p.min_resource_heap_reserved_range,
                        sampler_reserved = p.min_sampler_heap_reserved_range_with_embedded,
                        image = p.image_descriptor_size,
                        buffer = p.buffer_descriptor_size,
                        sampler = p.sampler_descriptor_size,
                        push_data = p.max_push_data_size,
                        embedded_samplers = p.max_descriptor_heap_embedded_samplers,
                        "descriptor heaps (VK_EXT_descriptor_heap; LARP_VK_HEAPS=0 for sets)"
                    );
                }
                let mesh = caps
                    .mesh_shader
                    .then(|| ash::ext::mesh_shader::Device::new(&instance, &raw));
                let accel = caps
                    .ray_query
                    .then(|| ash::khr::acceleration_structure::Device::new(&instance, &raw));
                let marker = caps
                    .buffer_marker
                    .then(|| ash::khr::synchronization2::Device::new(&instance, &raw));
                let checkpoints = caps
                    .checkpoints
                    .then(|| ash::nv::device_diagnostic_checkpoints::Device::new(&instance, &raw));
                let fault = caps
                    .device_fault
                    .then(|| ash::ext::device_fault::Device::new(&instance, &raw));
                let clock = [
                    ash::khr::calibrated_timestamps::NAME,
                    ash::ext::calibrated_timestamps::NAME,
                ]
                .into_iter()
                .find(|n| device_extensions.iter().any(|e| e.as_c_str() == *n))
                .and_then(|n| crate::query::Clock::load(&entry, &instance, physical, &raw, n));
                let max_push_descriptors = {
                    let mut p = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p);
                    unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
                    p.max_push_descriptors
                };
                let scratch_align = if caps.ray_query {
                    let mut a = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut a);
                    unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
                    u64::from(a.min_acceleration_structure_scratch_offset_alignment).max(1)
                } else {
                    1
                };
                let cache = |data: &[u8]| unsafe {
                    raw.create_pipeline_cache(
                        &vk::PipelineCacheCreateInfo::default().initial_data(data),
                        None,
                    )
                };
                let pipeline_cache = cache(&options.pipeline_cache)
                    .or_else(|_| cache(&[]))
                    .unwrap_or_default();
                let labels = labels.then(|| ash::ext::debug_utils::Device::new(&instance, &raw));
                let mut families: Vec<u32> = queues
                    .iter()
                    .chain(spare.0.iter())
                    .chain(spare.1.iter())
                    .map(|q| q.family)
                    .collect();
                families.sort_unstable();
                families.dedup();
                if families.len() < 2 {
                    families.clear();
                }
                Ok(Arc::new(Self {
                    entry,
                    instance,
                    physical,
                    raw,
                    push,
                    maintenance5,
                    mesh,
                    accel,
                    marker,
                    checkpoints,
                    fault,
                    clock,
                    scratch_align,
                    max_push_descriptors,
                    caps,
                    props,
                    memory,
                    queues,
                    spare,
                    families,
                    instance_extensions,
                    device_extensions,
                    pipeline_cache,
                    samplers: Mutex::default(),
                    sampler_descs: Mutex::default(),
                    resources: Default::default(),
                    count_dispatch: Mutex::default(),
                    debug,
                    bindings,
                    labels,
                    validation_errors,
                    crumb_lists: Mutex::default(),
                    pipeline_names: Mutex::default(),
                    rings: Mutex::default(),
                    heap,
                    binary,
                }))
            }
            Err(e) => {
                unsafe {
                    for (du, m) in [debug, bindings].into_iter().flatten() {
                        du.destroy_debug_utils_messenger(m, None);
                    }
                    instance.destroy_instance(None);
                }
                Err(e)
            }
        }
    }

    fn open(
        _entry: &ash::Entry,
        instance: &ash::Instance,
        options: &DeviceOptions,
    ) -> Result<Opened> {
        let wanted = options
            .device
            .clone()
            .or_else(|| std::env::var("LARP_VK_DEVICE").ok());
        let mut devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(vk_err("vkEnumeratePhysicalDevices"))?;
        let rank = |t: vk::PhysicalDeviceType| match t {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
            _ => 3,
        };
        devices.sort_by_key(|&pd| {
            rank(unsafe { instance.get_physical_device_properties(pd) }.device_type)
        });
        let mut refused = Vec::new();
        for pd in devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = props
                .device_name_as_c_str()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            if let Some(w) = &wanted
                && options.uuid.is_none()
                && !name.to_lowercase().contains(&w.to_lowercase())
            {
                continue;
            }
            if let Some(uuid) = options.uuid
                && crate::adapter::ids(instance, pd).0 != uuid
            {
                continue;
            }
            let mut lacks = Vec::new();
            if props.api_version < vk::API_VERSION_1_3 {
                lacks.push("Vulkan 1.3".to_owned());
                refused.push((name, lacks));
                continue;
            }
            let exts =
                unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
            let has = |n: &CStr| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
            lacks.extend(
                REQUIRED_EXTENSIONS
                    .iter()
                    .filter(|n| !has(n))
                    .map(|n| n.to_string_lossy().into_owned()),
            );
            let mut opt = Optional::of(&has);
            // A swap chain needs the instance's surface extension.
            opt.swapchain &= options
                .surface_extensions
                .iter()
                .any(|e| e.as_c_str() == ash::khr::surface::NAME);
            let breadcrumbs = breadcrumbs_asked(options);
            opt.marker &= breadcrumbs;
            opt.checkpoints &= breadcrumbs && !opt.marker;
            opt.address_report &= breadcrumbs && crate::addresses::on();
            if opt.address_report {
                let mut report = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut report);
                unsafe { instance.get_physical_device_features2(pd, &mut f2) };
                opt.address_report = report.report_address_binding == vk::TRUE;
            }
            let f = query(instance, pd, &opt);
            opt.descriptor_heap &= f.heap.descriptor_heap == vk::TRUE;
            opt.binary &= f.binary.pipeline_binaries == vk::TRUE;
            lacks.extend(
                required(&f)
                    .into_iter()
                    .filter(|r| !r.1)
                    .map(|r| r.0.to_owned()),
            );
            let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
            let mut size = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut float = vk::PhysicalDeviceFloatControlsProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut sub)
                .push_next(&mut size)
                .push_next(&mut float);
            unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
            if !sub.supported_operations.contains(SUBGROUP_OPS) {
                lacks.push(format!(
                    "subgroup operations {:?}",
                    SUBGROUP_OPS & !sub.supported_operations
                ));
            }
            let stages = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT;
            if !sub.supported_stages.contains(stages) {
                lacks.push("subgroup operations in pixel and compute programs".to_owned());
            }
            if !lacks.is_empty() {
                refused.push((name, lacks));
                continue;
            }
            let caps = Caps {
                mesh_shader: opt.mesh && f.mesh.mesh_shader == vk::TRUE,
                ray_query: opt.ray_query
                    && f.ray_query.ray_query == vk::TRUE
                    && f.accel.acceleration_structure == vk::TRUE
                    && f.accel
                        .descriptor_binding_acceleration_structure_update_after_bind
                        == vk::TRUE,
                external_memory_host: opt.external_memory_host,
                image_atomic_int64: opt.int64_image
                    && f.int64_image.shader_image_int64_atomics == vk::TRUE,
                barycentrics: opt.bary && f.bary.fragment_shader_barycentric == vk::TRUE,
                stencil_export: opt.stencil_export,
                pixel_interlock: opt.interlock
                    && f.interlock.fragment_shader_pixel_interlock == vk::TRUE,
                depth_bounds: f.core.depth_bounds == vk::TRUE,
                depth_clip: opt.depth_clip && f.depth_clip.depth_clip_enable == vk::TRUE,
                depth_bias_exact: opt.bias
                    && f.bias.depth_bias_control == vk::TRUE
                    && f.bias.depth_bias_exact == vk::TRUE,
                instance_step_rate: opt.divisor
                    && f.divisor.vertex_attribute_instance_rate_divisor == vk::TRUE
                    && f.divisor.vertex_attribute_instance_rate_zero_divisor == vk::TRUE,
                conservative: opt.conservative,
                border_colors: opt.border
                    && f.border.custom_border_colors == vk::TRUE
                    && f.border.custom_border_color_without_format == vk::TRUE,
                min_lod: opt.min_lod && f.min_lod.min_lod == vk::TRUE,
                breadcrumbs,
                buffer_marker: opt.marker,
                checkpoints: opt.checkpoints,
                device_fault: opt.fault && f.fault.device_fault == vk::TRUE,
                memory_budget: opt.memory_budget,
                debug_labels: false,
                sparse_buffers: f.core.sparse_binding == vk::TRUE
                    && f.core.sparse_residency_buffer == vk::TRUE,
                sparse_strict: props.sparse_properties.residency_non_resident_strict == vk::TRUE,
                float16: f.v12.shader_float16 == vk::TRUE,
                swapchain: opt.swapchain,
                color_spaces: false,
                hdr_metadata: opt.swapchain && opt.hdr_metadata,
                low_latency: opt.swapchain
                    && opt.low_latency
                    && f.present_id.present_id == vk::TRUE,
                subgroup_sizes: (size.min_subgroup_size, size.max_subgroup_size),
                subgroup_size_stages: size.required_subgroup_size_stages,
                vertex_subgroups: sub.supported_stages.contains(vk::ShaderStageFlags::VERTEX),
                descriptor_heap: opt.descriptor_heap,
                pipeline_binary: opt.binary,
                maximal_reconvergence: opt.reconvergence
                    && f.reconvergence.shader_maximal_reconvergence == vk::TRUE,
                nan_preserve32: float.shader_signed_zero_inf_nan_preserve_float32 == vk::TRUE,
                list_restart: opt.list_restart
                    && f.list_restart.primitive_topology_list_restart == vk::TRUE
                    && std::env::var("LARP_LIST_RESTART").is_ok_and(|v| v.trim() == "1"),
            };
            let extra: Vec<&CStr> = options
                .extra_device_extensions
                .iter()
                .map(CString::as_c_str)
                .filter(|e| {
                    let there = has(e);
                    if !there {
                        tracing::warn!("device extension {e:?} asked for, but not there");
                    }
                    there
                })
                .collect();
            let made = Self::create(instance, pd, &opt, f, &extra, options.spare_queues)?;
            let memory = unsafe { instance.get_physical_device_memory_properties(pd) };
            tracing::info!("Vulkan device: {name} ({caps:?})");
            {
                // (what the heaps could use: a view heap past the device's 1,000,000 or so
                // views in one set needs VK_EXT_descriptor_heap)
                let mut driver = vk::PhysicalDeviceDriverProperties::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
                unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
                let info = driver.driver_info_as_c_str().unwrap_or_default();
                tracing::info!(
                    driver = ?info,
                    api = %format!(
                        "{}.{}.{}",
                        vk::api_version_major(props.api_version),
                        vk::api_version_minor(props.api_version),
                        vk::api_version_patch(props.api_version)
                    ),
                    descriptor_heap = has(c"VK_EXT_descriptor_heap"),
                    untyped_pointers = has(c"VK_KHR_shader_untyped_pointers"),
                    descriptor_buffer = has(c"VK_EXT_descriptor_buffer"),
                    "Vulkan driver"
                );
            }
            return Ok(Opened {
                physical: pd,
                raw: made.raw,
                caps,
                props,
                memory,
                queues: made.queues,
                spare: made.spare,
                device_extensions: made.extensions,
            });
        }
        Err(Error::NoDevice(refused))
    }

    /// The device with every feature `f` has (the queried structures enabled as they came) and
    /// its queues.
    fn create(
        instance: &ash::Instance,
        pd: vk::PhysicalDevice,
        opt: &Optional,
        f: Features,
        extra: &[&CStr],
        spare: SpareQueues,
    ) -> Result<Created> {
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let QueuePlan {
            picks,
            spare: spare_picks,
            counts,
        } = plan_queues(&families, spare)?;
        let most = counts.iter().map(|c| c.1).max().unwrap_or(1) as usize;
        let priorities = vec![1.0f32; most];
        let queue_infos: Vec<_> = counts
            .iter()
            .map(|&(family, n)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities[..n as usize])
            })
            .collect();
        let mut names: Vec<*const c_char> =
            REQUIRED_EXTENSIONS.iter().map(|n| n.as_ptr()).collect();
        names.extend(opt.extensions().iter().map(|n| n.as_ptr()));
        for e in extra {
            if !names.iter().any(|&n| unsafe { CStr::from_ptr(n) } == *e) {
                names.push(e.as_ptr());
            }
        }
        let (mut v11, mut v12, mut v13) = (f.v11, f.v12, f.v13);
        let (mut mutable, mut robustness2) = (f.mutable, f.robustness2);
        let (mut mesh, mut ray_query, mut accel, mut int64_image) =
            (f.mesh, f.ray_query, f.accel, f.int64_image);
        let (mut bary, mut interlock) = (f.bary, f.interlock);
        let (mut depth_clip, mut divisor) = (f.depth_clip, f.divisor);
        let mut bias = f.bias;
        // (only the format's own representation is asked for)
        bias.least_representable_value_force_unorm_representation = vk::FALSE;
        bias.float_representation = vk::FALSE;
        let (mut maintenance5, mut border, mut fault) = (f.maintenance5, f.border, f.fault);
        let mut min_lod = f.min_lod;
        let mut derivatives = f.derivatives;
        let mut present_id = f.present_id;
        let (mut reconvergence, mut list_restart) = (f.reconvergence, f.list_restart);
        // (patch lists are not drawn with cuts)
        list_restart.primitive_topology_patch_list_restart = vk::FALSE;
        let mut heap = f.heap;
        heap.descriptor_heap_capture_replay = vk::FALSE;
        let mut binary = f.binary;
        // (the vendor's binary dump is for its own tools)
        fault.device_fault_vendor_binary = vk::FALSE;
        // (border colors captured for replay are for capture tools)
        border.custom_border_color_without_format &= border.custom_border_colors;
        // Task programs are not translated; their pipeline statistics would cost the mesh
        // pipelines for nothing.
        mesh.task_shader = vk::FALSE;
        mesh.mesh_shader_queries = vk::FALSE;
        mesh.multiview_mesh_shader = vk::FALSE;
        mesh.primitive_fragment_shading_rate_mesh_shader = vk::FALSE;
        // (a host-side build of acceleration structures is not used)
        accel.acceleration_structure_host_commands = vk::FALSE;
        accel.acceleration_structure_capture_replay = vk::FALSE;
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .features(f.core)
            .push_next(&mut v11)
            .push_next(&mut v12)
            .push_next(&mut v13)
            .push_next(&mut mutable)
            .push_next(&mut robustness2);
        if opt.mesh {
            f2 = f2.push_next(&mut mesh);
        }
        if opt.ray_query {
            f2 = f2.push_next(&mut ray_query).push_next(&mut accel);
        }
        if opt.int64_image {
            f2 = f2.push_next(&mut int64_image);
        }
        if opt.bary {
            f2 = f2.push_next(&mut bary);
        }
        if opt.interlock {
            f2 = f2.push_next(&mut interlock);
        }
        if opt.depth_clip {
            f2 = f2.push_next(&mut depth_clip);
        }
        if opt.bias {
            f2 = f2.push_next(&mut bias);
        }
        if opt.divisor {
            f2 = f2.push_next(&mut divisor);
        }
        if opt.maintenance5 {
            f2 = f2.push_next(&mut maintenance5);
        }
        if opt.derivatives.is_some() {
            f2 = f2.push_next(&mut derivatives);
        }
        if opt.border {
            f2 = f2.push_next(&mut border);
        }
        if opt.min_lod {
            f2 = f2.push_next(&mut min_lod);
        }
        if opt.fault {
            f2 = f2.push_next(&mut fault);
        }
        if opt.swapchain && opt.low_latency {
            f2 = f2.push_next(&mut present_id);
        }
        if opt.descriptor_heap {
            f2 = f2.push_next(&mut heap);
        }
        if opt.binary {
            f2 = f2.push_next(&mut binary);
        }
        if opt.reconvergence {
            f2 = f2.push_next(&mut reconvergence);
        }
        if opt.list_restart {
            f2 = f2.push_next(&mut list_restart);
        }
        let mut report = vk::PhysicalDeviceAddressBindingReportFeaturesEXT::default()
            .report_address_binding(true);
        if opt.address_report {
            f2 = f2.push_next(&mut report);
        }
        // NVIDIA's Aftermath (asked for by its extension among the extra ones): the driver keeps
        // the shaders' debug information, tracks resources and sets checkpoints itself.
        let diagnostics = extra.contains(&ash::nv::device_diagnostics_config::NAME);
        let mut diagnostics_features =
            vk::PhysicalDeviceDiagnosticsConfigFeaturesNV::default().diagnostics_config(true);
        let mut diagnostics_config = vk::DeviceDiagnosticsConfigCreateInfoNV::default().flags(
            vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_SHADER_DEBUG_INFO
                | vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_RESOURCE_TRACKING
                | vk::DeviceDiagnosticsConfigFlagsNV::ENABLE_AUTOMATIC_CHECKPOINTS,
        );
        if diagnostics {
            f2 = f2.push_next(&mut diagnostics_features);
        }
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&names)
            .push_next(&mut f2);
        if diagnostics {
            info = info.push_next(&mut diagnostics_config);
        }
        let raw =
            unsafe { instance.create_device(pd, &info, None) }.map_err(vk_err("vkCreateDevice"))?;
        let mut made: Vec<((u32, u32), Queue)> = Vec::new();
        let mut get = |(family, index): (u32, u32)| {
            if let Some((_, q)) = made.iter().find(|m| m.0 == (family, index)) {
                return q.clone();
            }
            let q = Queue {
                raw: unsafe { raw.get_device_queue(family, index) },
                family,
                index,
                flags: families[family as usize].queue_flags,
                lock: Arc::new(Mutex::new(())),
            };
            made.push(((family, index), q.clone()));
            q
        };
        let queues = picks.map(&mut get);
        let spare = (
            spare_picks.0.into_iter().map(&mut get).collect(),
            spare_picks.1.into_iter().map(&mut get).collect(),
        );
        let extensions = names
            .iter()
            .map(|&n| unsafe { CStr::from_ptr(n) }.to_owned())
            .collect();
        Ok(Created {
            raw,
            queues,
            spare,
            extensions,
        })
    }

    /// `VK_EXT_descriptor_heap`'s functions and limits (with [`Caps::descriptor_heap`] alone).
    pub(crate) fn heap_mode(&self) -> &crate::heapapi::HeapMode {
        self.heap
            .as_ref()
            .expect("descriptor heap functions, with descriptor heaps on")
    }

    pub fn queue(&self, kind: QueueKind) -> &Queue {
        &self.queues[kind as usize]
    }

    /// `info` shared by the queues' families (concurrently, where there are several).
    pub(crate) fn shared_buffer<'a>(
        &'a self,
        info: vk::BufferCreateInfo<'a>,
    ) -> vk::BufferCreateInfo<'a> {
        if self.families.is_empty() {
            info
        } else {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&self.families)
        }
    }

    /// [`Device::shared_buffer`] for an image.
    pub(crate) fn shared_image<'a>(
        &'a self,
        info: vk::ImageCreateInfo<'a>,
    ) -> vk::ImageCreateInfo<'a> {
        if self.families.is_empty() {
            info
        } else {
            info.sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&self.families)
        }
    }

    /// The spare queues of a kind made ([`DeviceOptions::spare_queues`]; graphics or compute):
    /// fewer than asked for where the family has no more.
    pub fn spare(&self, kind: QueueKind) -> &[Queue] {
        match kind {
            QueueKind::Graphics => &self.spare.0,
            QueueKind::Compute => &self.spare.1,
            QueueKind::Transfer => &[],
        }
    }

    /// The instance's extensions, as enabled.
    pub fn instance_extensions(&self) -> &[CString] {
        &self.instance_extensions
    }

    /// The device's extensions, as enabled.
    pub fn device_extensions(&self) -> &[CString] {
        &self.device_extensions
    }

    /// The system's budget of memory for the process and its use now, as DXGI's
    /// `QueryVideoMemoryInfo` gives them: for the card's own memory (the device-local heaps), and
    /// for the PC's memory the card reads (the others). None without `VK_EXT_memory_budget`.
    pub fn memory_budget(&self) -> Option<MemoryBudget> {
        if !self.caps.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical, &mut p2)
        };
        let heaps = p2.memory_properties.memory_heap_count as usize;
        let flags: Vec<_> = p2.memory_properties.memory_heaps[..heaps]
            .iter()
            .map(|h| h.flags)
            .collect();
        let mut b = MemoryBudget::default();
        for (i, f) in flags.iter().enumerate() {
            let group = if f.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                &mut b.local
            } else {
                &mut b.shared
            };
            group.0 += budget.heap_budget[i];
            group.1 += budget.heap_usage[i];
        }
        Some(b)
    }

    /// Names a Vulkan object for captures and validation's messages (`ID3D12Object::SetName`);
    /// nothing without `VK_EXT_debug_utils`.
    /// Names `pipeline` for a debugger and, with breadcrumbs on, for the breadcrumbs: each
    /// draw or dispatch it runs is told with its name after a loss of the device.
    pub fn name_pipeline(&self, pipeline: vk::Pipeline, name: &str) {
        use vk::Handle;
        self.set_name(pipeline, name);
        if self.caps.breadcrumbs {
            self.pipeline_names
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(pipeline.as_raw(), name.to_owned());
        }
    }

    /// A root layout's user data sets have one for `ring` ([`crate::RootLayout::user_set`]).
    pub(crate) fn ring_used(&self, ring: vk::Buffer, sets: &Arc<Mutex<crate::root::UserSets>>) {
        let mut rings = self.rings.lock().unwrap_or_else(|e| e.into_inner());
        let readers = rings.entry(ring).or_default();
        readers.retain(|r| r.strong_count() > 0);
        readers.push(Arc::downgrade(sets));
    }

    /// Buffer `ring` is destroyed: the sets that read it are spare (its handle may name another
    /// buffer next, which they must not be found for).
    pub(crate) fn ring_gone(&self, ring: vk::Buffer) {
        let readers = self
            .rings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ring);
        for sets in readers.into_iter().flatten().filter_map(|r| r.upgrade()) {
            sets.lock().unwrap_or_else(|e| e.into_inner()).forget(ring);
        }
    }

    /// The pipeline is destroyed: its handle may name another one next.
    pub(crate) fn unname_pipeline(&self, pipeline: vk::Pipeline) {
        use vk::Handle;
        if self.caps.breadcrumbs {
            self.pipeline_names
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&pipeline.as_raw());
        }
    }

    pub fn set_name<H: vk::Handle>(&self, object: H, name: &str) {
        let Some(labels) = &self.labels else { return };
        let Ok(name) = CString::new(name.replace('\0', " ")) else {
            return;
        };
        let info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(object)
            .object_name(&name);
        let _ = unsafe { labels.set_debug_utils_object_name(&info) };
    }

    /// The handles a vendor's library is initialized with.
    pub fn handles(&self) -> Handles {
        Handles {
            instance: self.instance.handle(),
            physical: self.physical,
            device: self.raw.handle(),
            get_instance_proc_addr: self.entry.static_fn().get_instance_proc_addr,
            get_device_proc_addr: self.instance.fp_v1_0().get_device_proc_addr,
        }
    }

    /// Validation errors reported so far (0 without validation).
    pub fn validation_errors(&self) -> u32 {
        self.validation_errors.load(Ordering::Relaxed)
    }

    /// Whether the validation layer is on.
    pub fn validating(&self) -> bool {
        self.debug.is_some()
    }

    /// The device's name.
    pub fn name(&self) -> String {
        self.props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// Waits until the device is idle.
    pub fn wait_idle(&self) -> Result<()> {
        // (every queue's lock: vkDeviceWaitIdle uses them all)
        let _locks: Vec<_> = self
            .queues
            .iter()
            .map(|q| q.lock.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        unsafe { self.raw.device_wait_idle() }.map_err(vk_err("vkDeviceWaitIdle"))
    }

    /// The pipeline cache's data, to give [`DeviceOptions::pipeline_cache`] next run.
    pub fn pipeline_cache_data(&self) -> Result<Vec<u8>> {
        unsafe { self.raw.get_pipeline_cache_data(self.pipeline_cache) }
            .map_err(vk_err("vkGetPipelineCacheData"))
    }

    /// What the device does with images (optimal tiling) and buffers of format `f`.
    pub fn format_features(&self, f: vk::Format) -> vk::FormatProperties {
        unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, f)
        }
    }

    /// Whether images of depth format `f` can be depth-stencil targets and be sampled.
    pub fn supports_depth(&self, f: vk::Format) -> bool {
        use vk::FormatFeatureFlags as F;
        self.format_features(f)
            .optimal_tiling_features
            .contains(F::DEPTH_STENCIL_ATTACHMENT | F::SAMPLED_IMAGE)
    }

    /// A memory type with `flags` among `bits`, the first that has them.
    pub(crate) fn memory_type(&self, bits: u32, flags: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|&i| {
            bits >> i & 1 != 0
                && self.memory.memory_types[i as usize]
                    .property_flags
                    .contains(flags)
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            let _ = self.raw.device_wait_idle();
            self.raw.destroy_pipeline_cache(self.pipeline_cache, None);
            if let Some(c) = self
                .count_dispatch
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
            {
                c.destroy(&self.raw);
            }
            for (_, s) in self
                .samplers
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .drain()
            {
                self.raw.destroy_sampler(s, None);
            }
            self.raw.destroy_device(None);
            for (du, m) in [self.debug.take(), self.bindings.take()]
                .into_iter()
                .flatten()
            {
                du.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

/// Which queues are made: of which family, and their index in it.
#[derive(Debug, PartialEq, Eq)]
struct QueuePlan {
    /// Graphics, compute and transfer (several may be one queue).
    picks: [(u32, u32); 3],
    /// Spare graphics and compute queues: queues of their own.
    spare: (Vec<(u32, u32)>, Vec<(u32, u32)>),
    /// Per family made, how many queues.
    counts: Vec<(u32, u32)>,
}

fn plan_queues(families: &[vk::QueueFamilyProperties], spare: SpareQueues) -> Result<QueuePlan> {
    let find = |want: vk::QueueFlags, not: vk::QueueFlags| {
        families
            .iter()
            .position(|q| {
                q.queue_count > 0 && q.queue_flags.contains(want) && !q.queue_flags.intersects(not)
            })
            .map(|i| i as u32)
    };
    let graphics = find(
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
        vk::QueueFlags::empty(),
    )
    .ok_or_else(|| Error::Other("no queue family does graphics and compute".into()))?;
    let compute = find(vk::QueueFlags::COMPUTE, vk::QueueFlags::GRAPHICS).unwrap_or(graphics);
    let transfer = find(
        vk::QueueFlags::TRANSFER,
        vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE,
    )
    .unwrap_or(compute);
    // The compute queue is a second queue of the graphics family where there is no
    // compute-only family but the graphics one has two.
    let mut counts: Vec<(u32, u32)> = Vec::new();
    let mut take = |family: u32| -> u32 {
        let available = families[family as usize].queue_count;
        match counts.iter_mut().find(|c| c.0 == family) {
            Some(c) if c.1 < available => {
                c.1 += 1;
                c.1 - 1
            }
            Some(_) => available - 1,
            None => {
                counts.push((family, 1));
                0
            }
        }
    };
    let picks = [
        (graphics, take(graphics)),
        (compute, take(compute)),
        (transfer, take(transfer)),
    ];
    // Spare queues are queues of their own, or none.
    let mut take_spare = |family: u32, n: u32| -> Vec<(u32, u32)> {
        let available = families[family as usize].queue_count;
        let i = match counts.iter().position(|c| c.0 == family) {
            Some(i) => i,
            None => {
                counts.push((family, 0));
                counts.len() - 1
            }
        };
        let first = counts[i].1;
        counts[i].1 = (first + n).min(available);
        (first..counts[i].1).map(|q| (family, q)).collect()
    };
    let spare = (
        take_spare(graphics, spare.graphics),
        take_spare(compute, spare.compute),
    );
    counts.retain(|c| c.1 > 0);
    Ok(QueuePlan {
        picks,
        spare,
        counts,
    })
}

/// Whether crash breadcrumbs are asked for ([`DeviceOptions::breadcrumbs`], `LARP_VK_BREADCRUMBS`).
fn breadcrumbs_asked(options: &DeviceOptions) -> bool {
    options.breadcrumbs || std::env::var_os("LARP_VK_BREADCRUMBS").is_some_and(|v| v != "0")
}

unsafe extern "system" fn debug_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    let text = unsafe { data.as_ref() }
        .and_then(|d| unsafe { d.message_as_c_str() })
        .map(|m| m.to_string_lossy().into_owned())
        .unwrap_or_default();
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        if let Some(count) = unsafe { (user as *const AtomicU32).as_ref() } {
            count.fetch_add(1, Ordering::Relaxed);
        }
        tracing::error!("Vulkan: {text}");
        eprintln!("Vulkan validation: {text}");
    } else {
        tracing::warn!("Vulkan: {text}");
    }
    vk::FALSE
}

#[cfg(test)]
mod tests {
    use super::*;

    fn family(flags: vk::QueueFlags, count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties {
            queue_flags: flags,
            queue_count: count,
            ..Default::default()
        }
    }

    const ALL: vk::QueueFlags = vk::QueueFlags::from_raw(
        vk::QueueFlags::GRAPHICS.as_raw()
            | vk::QueueFlags::COMPUTE.as_raw()
            | vk::QueueFlags::TRANSFER.as_raw(),
    );
    const COMPUTE: vk::QueueFlags = vk::QueueFlags::from_raw(
        vk::QueueFlags::COMPUTE.as_raw() | vk::QueueFlags::TRANSFER.as_raw(),
    );

    #[test]
    fn spare_queues_are_queues_no_one_else_has() {
        // One family of one queue (lavapipe): everything shares it, nothing is spare.
        let one = plan_queues(
            &[family(ALL, 1)],
            SpareQueues {
                graphics: 2,
                compute: 1,
            },
        )
        .unwrap();
        assert_eq!(one.picks, [(0, 0); 3]);
        assert_eq!(one.spare, (vec![], vec![]));
        assert_eq!(one.counts, vec![(0, 1)]);
        // A desktop card's: graphics of 16, compute of 8, transfer of 2.
        let families = [
            family(ALL, 16),
            family(COMPUTE, 8),
            family(vk::QueueFlags::TRANSFER, 2),
        ];
        let plan = plan_queues(
            &families,
            SpareQueues {
                graphics: 1,
                compute: 2,
            },
        )
        .unwrap();
        assert_eq!(plan.picks, [(0, 0), (1, 0), (2, 0)]);
        assert_eq!(plan.spare, (vec![(0, 1)], vec![(1, 1), (1, 2)]));
        assert_eq!(plan.counts, vec![(0, 2), (1, 3), (2, 1)]);
        // No compute family, a graphics one of three: compute is its second queue, and one
        // is left spare (the compute ones are asked of the same family, and there are none).
        let plan = plan_queues(
            &[family(ALL, 3)],
            SpareQueues {
                graphics: 1,
                compute: 1,
            },
        )
        .unwrap();
        assert_eq!(plan.picks, [(0, 0), (0, 1), (0, 2)]);
        assert_eq!(plan.spare, (vec![], vec![]));
        let plan = plan_queues(
            &[family(ALL, 4)],
            SpareQueues {
                graphics: 1,
                compute: 1,
            },
        )
        .unwrap();
        assert_eq!(plan.spare, (vec![(0, 3)], vec![]));
        assert_eq!(plan.counts, vec![(0, 4)]);
        // Nothing asked: nothing more made.
        let plan = plan_queues(&families, SpareQueues::default()).unwrap();
        assert_eq!(plan.counts, vec![(0, 1), (1, 1), (2, 1)]);
        assert!(plan_queues(&[family(COMPUTE, 1)], SpareQueues::default()).is_err());
    }
}
