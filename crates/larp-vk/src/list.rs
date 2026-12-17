//! Command lists, recorded as D3D12's are: resources move between D3D12 resource states, and the
//! states give the Vulkan stages, accesses and image layouts of each barrier.

use std::sync::Arc;

use ash::vk;

use crate::descriptor::DescriptorHeaps;
use crate::device::{Device, QueueKind};
use crate::error::{Result, vk_err};
use crate::memory::{Buffer, Texture};
use crate::pipeline::Pipeline;
use crate::root::{RootLayout, SHIFT_CBV, SHIFT_SRV, SHIFT_UAV};
use crate::view::ImageView;

/// A D3D12 resource state (`D3D12_RESOURCE_STATES`), as far as barriers between them differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    /// `COMMON` (also `PRESENT` of anything but a swap chain image): any use.
    Common,
    /// The swap chain's `PRESENT`.
    Present,
    RenderTarget,
    UnorderedAccess,
    DepthWrite,
    DepthRead,
    /// `PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE` (either).
    ShaderResource,
    CopyDest,
    CopySource,
    ResolveDest,
    ResolveSource,
    IndirectArgument,
    /// `RAYTRACING_ACCELERATION_STRUCTURE`: a buffer of ray-tracing structures, built, copied and
    /// read by ray queries (synchronized by UAV barriers, as on D3D12).
    AccelerationStructure,
    /// `VERTEX_AND_CONSTANT_BUFFER | INDEX_BUFFER`.
    VertexIndexConstant,
    /// `GENERIC_READ` and other combinations of read states.
    GenericRead,
    /// What an image holds is not kept (a resource just made, or aliased in).
    Undefined,
}

impl State {
    /// From `D3D12_RESOURCE_STATES` bits.
    pub fn from_d3d12(bits: u32) -> Self {
        const VERTEX_CONSTANT: u32 = 0x1;
        const INDEX: u32 = 0x2;
        const RENDER_TARGET: u32 = 0x4;
        const UNORDERED: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const DEPTH_READ: u32 = 0x20;
        const NON_PIXEL: u32 = 0x40;
        const PIXEL: u32 = 0x80;
        const INDIRECT: u32 = 0x200;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        const STRUCTURE: u32 = 0x40_0000;
        match bits {
            0 => State::Common,
            RENDER_TARGET => State::RenderTarget,
            UNORDERED => State::UnorderedAccess,
            DEPTH_WRITE => State::DepthWrite,
            COPY_DEST => State::CopyDest,
            COPY_SOURCE => State::CopySource,
            RESOLVE_DEST => State::ResolveDest,
            RESOLVE_SOURCE => State::ResolveSource,
            INDIRECT => State::IndirectArgument,
            STRUCTURE => State::AccelerationStructure,
            b if b & !(NON_PIXEL | PIXEL) == 0 => State::ShaderResource,
            b if b & DEPTH_READ != 0 && b & !(DEPTH_READ | NON_PIXEL | PIXEL) == 0 => {
                State::DepthRead
            }
            b if b & !(VERTEX_CONSTANT | INDEX) == 0 => State::VertexIndexConstant,
            _ => State::GenericRead,
        }
    }

    /// The stages that use a resource in this state, what they do with it, and an image's
    /// layout in it: `GENERAL` in every state but the swap chain's `PRESENT` (and `UNDEFINED`
    /// for contents not kept). With one layout, D3D12's implicit promotions of `COMMON` to the
    /// state a copy or a read needs hold on Vulkan without a barrier, as they do on D3D12;
    /// desktop GPUs lay images out alike in it (`VK_KHR_unified_image_layouts` says so where a
    /// driver has it).
    pub fn usage(self) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
        use vk::AccessFlags2 as A;
        use vk::ImageLayout as L;
        use vk::PipelineStageFlags2 as S;
        let shaders =
            S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COMPUTE_SHADER | S::GEOMETRY_SHADER;
        let shaders = shaders | S::MESH_SHADER_EXT;
        match self {
            State::Common => (
                S::ALL_COMMANDS,
                A::MEMORY_READ | A::MEMORY_WRITE,
                L::GENERAL,
            ),
            // (every stage: the transitions to and from it are ordered against the acquire's and
            // the present's semaphores, which wait on and signal all commands)
            State::Present => (S::ALL_COMMANDS, A::NONE, L::PRESENT_SRC_KHR),
            State::RenderTarget => (
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
                L::GENERAL,
            ),
            // (and `ClearUnorderedAccessView*`, which D3D12 records in this state: a fill, which
            // synchronization validation counts as a copy and the spec's stages as a clear)
            State::UnorderedAccess => (
                shaders | S::CLEAR | S::COPY,
                A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE,
                L::GENERAL,
            ),
            State::DepthWrite => (
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                L::GENERAL,
            ),
            State::DepthRead => (
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS | shaders,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::SHADER_SAMPLED_READ,
                L::GENERAL,
            ),
            State::ShaderResource => (
                shaders,
                A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ,
                L::GENERAL,
            ),
            State::CopyDest => (S::ALL_TRANSFER, A::TRANSFER_WRITE, L::GENERAL),
            State::CopySource => (S::ALL_TRANSFER, A::TRANSFER_READ, L::GENERAL),
            State::ResolveDest => (S::RESOLVE, A::TRANSFER_WRITE, L::GENERAL),
            State::ResolveSource => (S::RESOLVE, A::TRANSFER_READ, L::GENERAL),
            State::IndirectArgument => (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ, L::GENERAL),
            State::AccelerationStructure => (
                shaders | S::ACCELERATION_STRUCTURE_BUILD_KHR,
                A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR,
                L::GENERAL,
            ),
            // (the translated programs read vertices, indices and constants as buffers too)
            State::VertexIndexConstant => (
                S::VERTEX_INPUT | shaders,
                A::VERTEX_ATTRIBUTE_READ
                    | A::INDEX_READ
                    | A::UNIFORM_READ
                    | A::SHADER_STORAGE_READ
                    | A::SHADER_SAMPLED_READ,
                L::GENERAL,
            ),
            State::GenericRead => (S::ALL_COMMANDS, A::MEMORY_READ, L::GENERAL),
            // (behind all earlier work on the queue: memory taken over from an aliased
            // resource may still be in use there, and a layout change from undefined may
            // write the image's metadata; D3D12 orders it by the title's aliasing barriers)
            State::Undefined => (S::ALL_COMMANDS, A::NONE, L::UNDEFINED),
        }
    }
}

/// Every barrier's stages, accesses and discarded images in the log (`LARP_VK_BARRIER_LOG=1`),
/// to find the barrier a driver fails on.
fn log_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_VK_BARRIER_LOG").is_some_and(|v| v != "0"))
}

/// The ranges [`List::memory_barrier_discarding`] transitions: each within its image (none
/// where it starts past the image's end), and one range of the whole image where the same image
/// is named with ranges that overlap (Vulkan has no order between the transitions of one
/// barrier command).
fn discard_ranges<'a>(
    discarded: &[(&'a dyn Texture, Option<(u32, u32)>, Option<(u32, u32)>)],
) -> Vec<(&'a dyn Texture, vk::ImageSubresourceRange)> {
    let mut out: Vec<(&dyn Texture, vk::ImageSubresourceRange)> = Vec::new();
    let mut fitted = 0u32;
    for &(image, mips, layers) in discarded {
        let whole = range(image, None, None);
        let mut r = range(image, mips, layers);
        if r.base_mip_level >= whole.level_count || r.base_array_layer >= whole.layer_count {
            fitted += 1;
            continue;
        }
        let (m, l) = (
            r.level_count.min(whole.level_count - r.base_mip_level),
            r.layer_count.min(whole.layer_count - r.base_array_layer),
        );
        if (m, l) != (r.level_count, r.layer_count) {
            fitted += 1;
        }
        (r.level_count, r.layer_count) = (m, l);
        let overlaps = |a: &vk::ImageSubresourceRange| {
            a.base_mip_level < r.base_mip_level + r.level_count
                && r.base_mip_level < a.base_mip_level + a.level_count
                && a.base_array_layer < r.base_array_layer + r.layer_count
                && r.base_array_layer < a.base_array_layer + a.layer_count
        };
        let same = |o: &(&dyn Texture, vk::ImageSubresourceRange)| o.0.image() == image.image();
        if out.iter().any(|o| same(o) && overlaps(&o.1)) {
            out.retain(|o| !same(o));
            out.push((image, whole));
        } else {
            out.push((image, r));
        }
    }
    if fitted != 0 {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(
                fitted,
                "discards: subresources past their image's end left out (said once)"
            );
        }
    }
    out
}

/// `image`'s mips and layers `(first, count)`, all of each where `None` (a 3D image's one
/// layer whatever `layers` says).
fn range(
    image: &dyn Texture,
    mips: Option<(u32, u32)>,
    layers: Option<(u32, u32)>,
) -> vk::ImageSubresourceRange {
    let d = image.desc();
    let all_layers = if d.dim == vk::ImageType::TYPE_3D {
        1
    } else {
        d.depth_or_layers.max(1)
    };
    let (base_mip_level, level_count) = mips.unwrap_or((0, d.mips.max(1)));
    let (base_array_layer, layer_count) = match layers {
        Some(l) if d.dim != vk::ImageType::TYPE_3D => l,
        _ => (0, all_layers),
    };
    vk::ImageSubresourceRange {
        aspect_mask: image.aspects(),
        base_mip_level,
        level_count,
        base_array_layer,
        layer_count,
    }
}

/// The aspects of a format's texels.
pub fn aspects(format: vk::Format) -> vk::ImageAspectFlags {
    use vk::Format as F;
    use vk::ImageAspectFlags as A;
    match format {
        F::D16_UNORM | F::D32_SFLOAT | F::X8_D24_UNORM_PACK32 => A::DEPTH,
        F::S8_UINT => A::STENCIL,
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => {
            A::DEPTH | A::STENCIL
        }
        _ => A::COLOR,
    }
}

/// A D3D12 resource barrier.
#[derive(Clone, Copy)]
pub enum Barrier<'a> {
    /// A buffer from one state to another.
    Buffer {
        buffer: &'a Buffer,
        before: State,
        after: State,
    },
    /// Subresources of an image (mip levels and array layers) from one state to another; all
    /// of them with `None`.
    Image {
        image: &'a dyn Texture,
        before: State,
        after: State,
        mips: Option<(u32, u32)>,
        layers: Option<(u32, u32)>,
    },
    /// `D3D12_RESOURCE_BARRIER_TYPE_UAV`: unordered accesses before against those after.
    Uav,
    /// `D3D12_RESOURCE_BARRIER_TYPE_ALIASING`: all work before against all after.
    Aliasing,
}

/// `D3D12_VIEWPORT`: y downwards from the target's top, as D3D12 has it (a list sets Vulkan's
/// upside down, so that the programs' clip space stays D3D12's).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// Where a texture's texels lie in a buffer (`D3D12_PLACED_SUBRESOURCE_FOOTPRINT`).
#[derive(Debug, Clone, Copy)]
pub struct Footprint {
    pub offset: u64,
    /// Bytes from one row of texels (of blocks, compressed) to the next.
    pub row_pitch: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Texel rows from one depth slice to the next (D3D12's footprint height) where a copy of
    /// a box within the footprint copies fewer; 0: `height`.
    pub slice_height: u32,
}

/// A view a rendering pass draws into.
#[derive(Clone, Copy)]
struct Attachment {
    view: vk::ImageView,
    extent: vk::Extent2D,
    layers: u32,
    aspect: vk::ImageAspectFlags,
}

impl From<&ImageView> for Attachment {
    fn from(v: &ImageView) -> Self {
        Self {
            view: v.raw,
            extent: v.extent,
            layers: v.layers,
            aspect: v.aspect,
        }
    }
}

/// D3D12's most viewports and scissors (`D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE`).
const MOST_VIEWPORTS: usize = 16;
/// D3D12's most render targets (`D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT`).
const MOST_TARGETS: usize = 8;

/// The parts of [`DrawState`] that [`List::before_draw`] sets again when they change. Every
/// graphics pipeline has the views and the fixed part as dynamic state, so they outlive pipeline
/// changes; the input is set again after each (a mesh pipeline has none of it).
const DIRTY_VIEWS: u8 = 1;
const DIRTY_FIXED: u8 = 2;
const DIRTY_INPUT: u8 = 4;
const DIRTY_ALL: u8 = DIRTY_VIEWS | DIRTY_FIXED | DIRTY_INPUT;

/// What D3D12 keeps on a list for draws, shadowed so that it is set again on Vulkan after a
/// pipeline change (Vulkan's dynamic state does not outlive a pipeline that does not have it).
#[derive(Clone)]
struct DrawState {
    /// D3D12's, the first `viewport_count` and `scissor_count`.
    viewports: [Viewport; MOST_VIEWPORTS],
    scissors: [vk::Rect2D; MOST_VIEWPORTS],
    viewport_count: u8,
    scissor_count: u8,
    /// Per slot: buffer, offset, bytes, stride.
    vertex: [Option<(vk::Buffer, u64, u64, u64)>; 32],
    index: Option<(vk::Buffer, u64, u64, vk::IndexType)>,
    topology: vk::PrimitiveTopology,
    stencil_ref: u32,
    blend_factor: [f32; 4],
    depth_bounds: (f32, f32),
    /// What changed since the last draw (`DIRTY_*`).
    dirty: u8,
    /// The bound graphics pipeline is a mesh one; it cuts strips.
    mesh: bool,
    strip_cut: bool,
    /// The vertex buffer slots it reads.
    slots: u32,
}

impl Default for DrawState {
    fn default() -> Self {
        Self {
            viewports: [Viewport::default(); MOST_VIEWPORTS],
            scissors: [vk::Rect2D::default(); MOST_VIEWPORTS],
            viewport_count: 0,
            scissor_count: 0,
            vertex: [None; 32],
            index: None,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            stencil_ref: 0,
            blend_factor: [0.0; 4],
            depth_bounds: (0.0, 1.0),
            dirty: DIRTY_ALL,
            mesh: false,
            strip_cut: false,
            slots: 0,
        }
    }
}

/// Descriptors [`List::push_root`] pushes at once.
pub const PUSH_CHUNK: usize = 32;

/// A command list and its allocator: one primary command buffer from a pool of its own.
pub struct List {
    pub(crate) device: Arc<Device>,
    pool: vk::CommandPool,
    pub raw: vk::CommandBuffer,
    /// The layout of the last pipeline bound, for root arguments.
    pub(crate) bound: Option<(vk::PipelineBindPoint, Arc<RootLayout>)>,
    /// The user data set last bound: its layout, ring and set ([`List::bind_user`]).
    user_cache: Option<(Arc<RootLayout>, vk::Buffer, vk::DescriptorSet)>,
    /// The render targets (`OMSetRenderTargets`): colors, and depth with whether it is read
    /// only.
    colors: Vec<Option<Attachment>>,
    depth: Option<(Attachment, bool)>,
    /// A rendering pass is open on the targets (draws open one, everything else closes it).
    rendering: bool,
    draw: DrawState,
    /// The compute pipeline bound, put back after the list's own programs.
    pub(crate) compute_pipeline: Option<vk::Pipeline>,
    pub(crate) scratch: crate::indirect::Scratch,
    /// Query pools of the list's own (structures' compacted sizes), destroyed when it begins
    /// again.
    pub(crate) pools: Vec<vk::QueryPool>,
    /// Buffers of the list's own for its run (copies between depth and color go through one),
    /// let go when it begins again.
    pub(crate) temporaries: Vec<Buffer>,
    /// Views of the list's own for its run (resolves in another format).
    pub(crate) temporary_views: Vec<ImageView>,
    /// Labelled regions open (`BeginEvent`).
    pub(crate) events: u32,
    /// Breadcrumbs, with the device's on.
    pub(crate) crumbs: Option<crate::breadcrumbs::Crumbs>,
    /// What transfers wrote since transfer writes were last ordered: [`List::transfer_write`].
    written: Vec<Written>,
    /// The stages and accesses its queue's family has ([`queue_masks`]).
    masks: (vk::PipelineStageFlags2, vk::AccessFlags2),
    /// With descriptor heaps: the heaps bound and each bind point's push data.
    pub(crate) heaps: HeapState,
    /// Root arguments per bind point, and the heaps pipelines bind ([`List::flush_root`]).
    pub(crate) root: crate::bind::RootState,
    /// Barriers asked for since the last command: recorded as one, before the next command
    /// ([`List::flush_barriers`]).
    held: Held,
}

/// Barriers held until the next command: their stages and accesses before and after, and the
/// image layout changes.
#[derive(Default)]
struct Held {
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
    any: bool,
}

/// Push data kept per bind point: D3D12 keeps graphics and compute root arguments apart, and
/// Vulkan's push data is one for both.
const PUSH_WORDS: usize = 64;

/// What a list has bound with descriptor heaps ([`List::bind_sets`]).
pub(crate) struct HeapState {
    /// The view and sampler heaps the command buffer has bound (none after descriptor sets
    /// were, which unbind them).
    bound: Option<(crate::descriptor::HeapBind, crate::descriptor::HeapBind)>,
    /// Each bind point's push data (graphics, compute), as its root arguments set it.
    data: [[u64; PUSH_WORDS]; 2],
    /// The bytes of each bind point's push data its pipeline reads.
    used: [u32; 2],
    /// The bind point whose push data the command buffer holds (none after push constants or
    /// a vendor's recording).
    owner: Option<usize>,
    /// Each bind point's root layout (its address) and view heap zeros that its data's entries
    /// are for.
    layout: [(usize, u64); 2],
}

impl Default for HeapState {
    fn default() -> Self {
        Self {
            bound: None,
            data: [[0; PUSH_WORDS]; 2],
            used: [0; 2],
            owner: None,
            layout: [(0, 0); 2],
        }
    }
}

impl HeapState {
    /// The card address of the bound view heap's zeros (64 KiB, more than any user data).
    pub(crate) fn zeros(&self) -> Option<u64> {
        self.bound.as_ref().map(|(views, _)| views.zeros)
    }

    /// The command buffer's push data and heaps are no longer known (a vendor's library
    /// recorded, or the list's own program pushed constants).
    pub(crate) fn disturbed(&mut self) {
        self.owner = None;
        self.bound = None;
        self.layout = [(0, 0); 2];
    }
}

/// A bind point's index in [`HeapState::data`].
fn point_index(point: vk::PipelineBindPoint) -> usize {
    usize::from(point == vk::PipelineBindPoint::COMPUTE)
}

/// The stages and accesses barriers on a queue of a family with `flags` may name: all of them
/// with graphics, the compute and transfer ones on a compute family, the transfer ones on a
/// transfer-only one. (D3D12 names graphics stages on compute and copy lists, which Vulkan
/// forbids, and some drivers crash on.)
pub(crate) fn queue_masks(flags: vk::QueueFlags) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let transfer = (
        S::TOP_OF_PIPE | S::BOTTOM_OF_PIPE | S::ALL_TRANSFER | S::COPY | S::HOST | S::ALL_COMMANDS,
        A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | A::MEMORY_READ
            | A::MEMORY_WRITE
            | A::HOST_READ
            | A::HOST_WRITE,
    );
    if flags.contains(vk::QueueFlags::GRAPHICS) {
        (S::from_raw(!0), A::from_raw(!0))
    } else if flags.contains(vk::QueueFlags::COMPUTE) {
        let graphics_accesses = A::COLOR_ATTACHMENT_READ
            | A::COLOR_ATTACHMENT_WRITE
            | A::DEPTH_STENCIL_ATTACHMENT_READ
            | A::DEPTH_STENCIL_ATTACHMENT_WRITE
            | A::INPUT_ATTACHMENT_READ
            | A::VERTEX_ATTRIBUTE_READ
            | A::INDEX_READ
            | A::TRANSFORM_FEEDBACK_WRITE_EXT
            | A::TRANSFORM_FEEDBACK_COUNTER_READ_EXT
            | A::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT
            | A::FRAGMENT_SHADING_RATE_ATTACHMENT_READ_KHR
            | A::FRAGMENT_DENSITY_MAP_READ_EXT
            | A::COLOR_ATTACHMENT_READ_NONCOHERENT_EXT;
        (
            transfer.0
                | S::DRAW_INDIRECT
                | S::COMPUTE_SHADER
                | S::CLEAR
                | S::ACCELERATION_STRUCTURE_BUILD_KHR
                | S::ACCELERATION_STRUCTURE_COPY_KHR
                | S::RAY_TRACING_SHADER_KHR
                | S::CONDITIONAL_RENDERING_EXT
                | S::COMMAND_PREPROCESS_NV,
            A::from_raw(!0) & !graphics_accesses,
        )
    } else {
        transfer
    }
}

/// The stages and accesses a device may name in barriers: Vulkan 1.3's, with the mesh stages
/// where it has mesh shaders and the structure ones where it has ray queries. (A stage of an
/// extension the device has not enabled is invalid, and NVIDIA's driver crashed in
/// `vkCmdPipelineBarrier2` on one: [`structure_copies`].)
pub(crate) fn device_masks(
    mesh: bool,
    ray_query: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let mut s = S::TOP_OF_PIPE
        | S::DRAW_INDIRECT
        | S::VERTEX_INPUT
        | S::VERTEX_SHADER
        | S::TESSELLATION_CONTROL_SHADER
        | S::TESSELLATION_EVALUATION_SHADER
        | S::GEOMETRY_SHADER
        | S::FRAGMENT_SHADER
        | S::EARLY_FRAGMENT_TESTS
        | S::LATE_FRAGMENT_TESTS
        | S::COLOR_ATTACHMENT_OUTPUT
        | S::COMPUTE_SHADER
        | S::ALL_TRANSFER
        | S::BOTTOM_OF_PIPE
        | S::HOST
        | S::ALL_GRAPHICS
        | S::ALL_COMMANDS
        | S::COPY
        | S::RESOLVE
        | S::BLIT
        | S::CLEAR
        | S::INDEX_INPUT
        | S::VERTEX_ATTRIBUTE_INPUT
        | S::PRE_RASTERIZATION_SHADERS;
    let mut a = A::INDIRECT_COMMAND_READ
        | A::INDEX_READ
        | A::VERTEX_ATTRIBUTE_READ
        | A::UNIFORM_READ
        | A::INPUT_ATTACHMENT_READ
        | A::SHADER_READ
        | A::SHADER_WRITE
        | A::COLOR_ATTACHMENT_READ
        | A::COLOR_ATTACHMENT_WRITE
        | A::DEPTH_STENCIL_ATTACHMENT_READ
        | A::DEPTH_STENCIL_ATTACHMENT_WRITE
        | A::TRANSFER_READ
        | A::TRANSFER_WRITE
        | A::HOST_READ
        | A::HOST_WRITE
        | A::MEMORY_READ
        | A::MEMORY_WRITE
        | A::SHADER_SAMPLED_READ
        | A::SHADER_STORAGE_READ
        | A::SHADER_STORAGE_WRITE;
    if mesh {
        s |= S::TASK_SHADER_EXT | S::MESH_SHADER_EXT;
    }
    if ray_query {
        s |= S::ACCELERATION_STRUCTURE_BUILD_KHR;
        a |= A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    (s, a)
}

/// `stages` with structure copies' stage (`VK_KHR_ray_tracing_maintenance1`'s, which the device
/// does not enable) as the structure builds' one, the stage copies and size queries run in
/// without that extension (D3D12's syncs for structure copies and their post-build sizes).
pub(crate) fn structure_copies(stages: vk::PipelineStageFlags2) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    if stages.contains(S::ACCELERATION_STRUCTURE_COPY_KHR) {
        (stages & !S::ACCELERATION_STRUCTURE_COPY_KHR) | S::ACCELERATION_STRUCTURE_BUILD_KHR
    } else {
        stages
    }
}

/// `stages` and `accesses` less what `masks` ([`queue_masks`]) leaves out; all commands where
/// none of the stages are left (none of that work runs on the queue, so the barrier orders
/// whatever does).
pub(crate) fn on_queue(
    masks: (vk::PipelineStageFlags2, vk::AccessFlags2),
    stages: vk::PipelineStageFlags2,
    accesses: vk::AccessFlags2,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    let s = stages & masks.0;
    let a = accesses & masks.1;
    if s.is_empty() && !stages.is_empty() {
        (vk::PipelineStageFlags2::ALL_COMMANDS, a)
    } else {
        (s, a)
    }
}

/// A transfer's destination: a buffer's bytes, or an image's subresource.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Written {
    Buffer(vk::Buffer, u64, u64),
    Image(vk::Image, u32, u32),
}

impl Written {
    fn meets(self, other: Written) -> bool {
        match (self, other) {
            (Written::Buffer(a, s, e), Written::Buffer(b, t, f)) => a == b && s < f && t < e,
            (a @ Written::Image(..), b) => a == b,
            _ => false,
        }
    }

    pub(crate) fn buffer(buffer: &Buffer, offset: u64, bytes: u64) -> Self {
        Written::Buffer(buffer.raw, offset, offset.saturating_add(bytes))
    }
}

/// Transfer writes tracked between barriers before one is made regardless.
const MOST_WRITTEN: usize = 64;

impl List {
    /// The device the list records for.
    pub fn device(&self) -> &Arc<Device> {
        &self.device
    }

    pub fn new(device: &Arc<Device>, queue: QueueKind) -> Result<Self> {
        let info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.queue(queue).family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = unsafe { device.raw.create_command_pool(&info, None) }
            .map_err(vk_err("vkCreateCommandPool"))?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let raw = match unsafe { device.raw.allocate_command_buffers(&info) } {
            Ok(b) => b[0],
            Err(e) => {
                unsafe { device.raw.destroy_command_pool(pool, None) };
                return Err(vk_err("vkAllocateCommandBuffers")(e));
            }
        };
        let masks = {
            let (qs, qa) = queue_masks(device.queue(queue).flags);
            let (ds, da) = device_masks(device.caps.mesh_shader, device.caps.ray_query);
            (qs & ds, qa & da)
        };
        let crumbs = if device.caps.breadcrumbs {
            match crate::breadcrumbs::Crumbs::new(device) {
                Ok(c) => Some(c),
                Err(e) => {
                    unsafe { device.raw.destroy_command_pool(pool, None) };
                    return Err(e);
                }
            }
        } else {
            None
        };
        Ok(Self {
            device: device.clone(),
            pool,
            raw,
            bound: None,
            user_cache: None,
            colors: Vec::new(),
            depth: None,
            rendering: false,
            draw: DrawState::default(),
            compute_pipeline: None,
            scratch: Default::default(),
            pools: Vec::new(),
            temporaries: Vec::new(),
            temporary_views: Vec::new(),
            written: Vec::new(),
            events: 0,
            crumbs,
            masks,
            heaps: HeapState::default(),
            root: Default::default(),
            held: Held::default(),
        })
    }

    /// `ID3D12CommandAllocator::Reset` and `ID3D12GraphicsCommandList::Reset`: recording
    /// starts again (the list's last submission must have finished).
    pub fn begin(&mut self) -> Result<()> {
        unsafe {
            self.device
                .raw
                .reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())
        }
        .map_err(vk_err("vkResetCommandPool"))?;
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { self.device.raw.begin_command_buffer(self.raw, &info) }
            .map_err(vk_err("vkBeginCommandBuffer"))?;
        // What the lists submitted before this one wrote, it reads, as on D3D12 (resources
        // decay to `COMMON` between submissions, where nothing is left in a cache): Vulkan
        // orders submissions on a queue but makes no write of one visible to the next without
        // a barrier, which a barrier's first scope reaches across command buffers.
        let earlier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().memory_barriers(&earlier),
            )
        };
        self.bound = None;
        // (a ring of the last recording may be gone, and its handle another buffer's now)
        self.user_cache = None;
        self.colors.clear();
        self.depth = None;
        self.rendering = false;
        self.draw = DrawState::default();
        self.compute_pipeline = None;
        self.scratch.reset();
        self.temporaries.clear();
        self.temporary_views.clear();
        self.written.clear();
        self.events = 0;
        self.heaps.disturbed();
        self.root.reset();
        self.held = Held::default();
        for p in self.pools.drain(..) {
            unsafe { self.device.raw.destroy_query_pool(p, None) };
        }
        if let Some(c) = &mut self.crumbs {
            c.reset();
        }
        Ok(())
    }

    /// `Close`.
    pub fn end(&mut self) -> Result<()> {
        self.end_pass();
        self.flush_barriers();
        self.close_events();
        self.last_crumb();
        // What the list wrote is the CPU's to read once its fence is reached, as on D3D12 (the
        // readback heaps): Vulkan makes writes visible to the host only through a barrier.
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().memory_barriers(&host),
            )
        };
        unsafe { self.device.raw.end_command_buffer(self.raw) }
            .map_err(vk_err("vkEndCommandBuffer"))
    }

    /// `Barrier` (D3D12's enhanced barriers), in Vulkan's terms: work and memory accesses of
    /// `before` against those of `after`, over all memory (images stay in `GENERAL`, so no
    /// layout changes; see [`State::usage`]).
    pub fn memory_barrier(
        &mut self,
        before: (vk::PipelineStageFlags2, vk::AccessFlags2),
        after: (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) {
        self.memory_barrier_discarding(before, after, &[]);
    }

    /// [`List::memory_barrier`] that also discards the contents of `discarded`, textures with
    /// the mips and layers `(first, count)` discarded (all where `None`) (D3D12's texture
    /// barriers from `LAYOUT_UNDEFINED`): their layouts change in the same dependency, after
    /// the work `before` names and before that of `after`.
    pub fn memory_barrier_discarding(
        &mut self,
        before: (vk::PipelineStageFlags2, vk::AccessFlags2),
        after: (vk::PipelineStageFlags2, vk::AccessFlags2),
        discarded: &[(&dyn Texture, Option<(u32, u32)>, Option<(u32, u32)>)],
    ) {
        self.end_pass();
        let (ss, sa) = self.supported(before.0, before.1);
        let (ds, da) = self.supported(after.0, after.1);
        let ranges = discard_ranges(discarded);
        if log_barriers() {
            tracing::info!(
                src = ?(ss, sa),
                dst = ?(ds, da),
                images = %ranges
                    .iter()
                    .map(|(image, r)| {
                        let d = image.desc();
                        format!(
                            "{:?} {:?} {:?} {}x{}x{} mips {} samples {:?}: mips {}+{} layers {}+{} {:?}",
                            image.image(),
                            d.dim,
                            d.format,
                            d.width,
                            d.height,
                            d.depth_or_layers,
                            d.mips,
                            d.samples,
                            r.base_mip_level,
                            r.level_count,
                            r.base_array_layer,
                            r.layer_count,
                            r.aspect_mask
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; "),
                "barrier (LARP_VK_BARRIER_LOG)"
            );
        }
        // Held with the barriers before it until the next command ([`List::flush_barriers`]),
        // as `ResourceBarrier`'s are; an image discarded again is recorded first.
        if ranges
            .iter()
            .any(|(image, _)| self.held.images.iter().any(|i| i.image == image.image()))
        {
            self.flush_barriers();
        }
        let held = &mut self.held;
        held.any = true;
        held.src = (held.src.0 | before.0, held.src.1 | before.1);
        held.dst = (held.dst.0 | after.0, held.dst.1 | after.1);
        held.images.extend(ranges.iter().map(|&(image, r)| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(ss)
                .dst_stage_mask(ds)
                .dst_access_mask(da)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.image())
                .subresource_range(r)
        }));
    }

    /// `ResourceBarrier`, as one barrier command: every barrier that keeps an image's layout (all
    /// but those from `Undefined` or to and from `Present`), buffers', UAV and aliasing barriers
    /// as one global memory barrier, which drivers take more cheaply than one per resource (with
    /// one layout, a barrier on an image only orders and makes memory visible); image barriers
    /// only where the layout changes.
    pub fn barrier(&mut self, barriers: &[Barrier<'_>]) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        if barriers.is_empty() {
            return;
        }
        self.end_pass();
        // Barriers with no command between them are recorded as one when the next command is
        // ([`List::flush_barriers`]): their stages and accesses joined, which orders all that
        // each orders. Two layout changes of one image are not joined: the first is recorded
        // before the second is held.
        for b in barriers {
            if let Barrier::Image {
                image,
                before,
                after,
                ..
            } = *b
                && before.usage().2 != after.usage().2
                && self.held.images.iter().any(|i| i.image == image.image())
            {
                self.flush_barriers();
            }
        }
        let mut images = std::mem::take(&mut self.held.images);
        let masks = self.masks;
        let held = &mut self.held;
        held.any = true;
        let mut add = |(ss, sa, _): (S, A, vk::ImageLayout),
                       (ds, da, _): (S, A, vk::ImageLayout)| {
            held.src = (held.src.0 | ss, held.src.1 | sa);
            held.dst = (held.dst.0 | ds, held.dst.1 | da);
        };
        for b in barriers {
            match *b {
                Barrier::Buffer { before, after, .. } => add(before.usage(), after.usage()),
                Barrier::Image {
                    image,
                    before,
                    after,
                    mips,
                    layers,
                } => {
                    let (ss, sa, old) = before.usage();
                    let (ds, da, new) = after.usage();
                    // Contents discarded: the layout still changes only once the stages of
                    // the next use are done with the image (what read it before, and a swap
                    // chain's acquire, which waits at every stage); with no stages at all the
                    // change would be ordered after nothing.
                    let ss = if before == State::Undefined { ds } else { ss };
                    if old == new {
                        add((ss, sa, old), (ds, da, new));
                        continue;
                    }
                    let (ss, sa) = on_queue(masks, structure_copies(ss), sa);
                    let (ds, da) = on_queue(masks, structure_copies(ds), da);
                    images.push(
                        vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(ss)
                            .src_access_mask(sa)
                            .dst_stage_mask(ds)
                            .dst_access_mask(da)
                            .old_layout(old)
                            .new_layout(new)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(image.image())
                            .subresource_range(range(image, mips, layers)),
                    );
                }
                Barrier::Uav => {
                    // (D3D12's UAV barriers order structure builds as well)
                    let (s, a, l) = State::UnorderedAccess.usage();
                    let (ss, sa, _) = State::AccelerationStructure.usage();
                    let both = (s | ss, a | sa, l);
                    add(both, both);
                }
                Barrier::Aliasing => add(
                    (S::ALL_COMMANDS, A::MEMORY_WRITE, vk::ImageLayout::GENERAL),
                    (
                        S::ALL_COMMANDS,
                        A::MEMORY_READ | A::MEMORY_WRITE,
                        vk::ImageLayout::GENERAL,
                    ),
                ),
            }
        }
        self.held.images = images;
    }

    /// Records the barriers held since the last command ([`List::barrier`]), as one: called
    /// before each command that reads or writes memory, and before the list ends or a vendor's
    /// library records.
    pub(crate) fn flush_barriers(&mut self) {
        if !self.held.any {
            return;
        }
        self.held.any = false;
        let (src, dst) = (
            std::mem::take(&mut self.held.src),
            std::mem::take(&mut self.held.dst),
        );
        self.ordered_by(src, dst);
        let (ss, sa) = self.supported(src.0, src.1);
        let (ds, da) = self.supported(dst.0, dst.1);
        let memory = vk::MemoryBarrier2::default()
            .src_stage_mask(ss)
            .src_access_mask(sa)
            .dst_stage_mask(ds)
            .dst_access_mask(da);
        let some = !(ss.is_empty() && ds.is_empty());
        if !some && self.held.images.is_empty() {
            return;
        }
        let memory = if some {
            std::slice::from_ref(&memory)
        } else {
            &[]
        };
        let info = vk::DependencyInfo::default()
            .memory_barriers(memory)
            .image_memory_barriers(&self.held.images);
        unsafe { self.device.raw.cmd_pipeline_barrier2(self.raw, &info) };
        self.held.images.clear();
    }

    /// Before a transfer (a copy, fill, resolve, immediate write) writes `to`: D3D12 orders a
    /// list's transfers into the same place, which Vulkan does not, so where an earlier transfer
    /// since the last barrier that orders them wrote there, a barrier orders them (as
    /// vkd3d-proton does). Transfers into other places need none.
    pub(crate) fn transfer_write(&mut self, to: Written) {
        self.flush_barriers();
        if self.written.len() == MOST_WRITTEN || self.written.iter().any(|w| w.meets(to)) {
            use vk::AccessFlags2 as A;
            use vk::PipelineStageFlags2 as S;
            let b = vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_TRANSFER)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::ALL_TRANSFER)
                .dst_access_mask(A::TRANSFER_READ | A::TRANSFER_WRITE);
            let info = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b));
            unsafe { self.device.raw.cmd_pipeline_barrier2(self.raw, &info) };
            self.written.clear();
        }
        self.written.push(to);
    }

    /// Forgets the transfers' writes where a barrier from `before` to `after` orders them
    /// against later transfers.
    fn ordered_by(
        &mut self,
        before: (vk::PipelineStageFlags2, vk::AccessFlags2),
        after: (vk::PipelineStageFlags2, vk::AccessFlags2),
    ) {
        use vk::AccessFlags2 as A;
        use vk::PipelineStageFlags2 as S;
        let transfer = S::ALL_TRANSFER | S::ALL_COMMANDS;
        let writes = A::TRANSFER_WRITE | A::MEMORY_WRITE;
        if before.0.intersects(transfer)
            && before.1.intersects(writes)
            && after.0.intersects(transfer)
            && after.1.intersects(writes)
        {
            self.written.clear();
        }
    }

    /// `stages` and `accesses` as the device and the list's queue have them ([`device_masks`],
    /// [`on_queue`]).
    pub(crate) fn supported(
        &self,
        stages: vk::PipelineStageFlags2,
        accesses: vk::AccessFlags2,
    ) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
        on_queue(self.masks, structure_copies(stages), accesses)
    }

    /// `SetPipelineState` with `SetDescriptorHeaps`: binds the pipeline and the heaps it reads.
    pub fn bind(&mut self, pipeline: &Pipeline, heaps: &DescriptorHeaps) {
        self.bind_sets(pipeline, heaps.view_bind(), heaps.sampler_bind());
    }

    /// [`List::bind`] with the view heap of one heap and the sampler heap of another (every
    /// heap's layouts are alike: [`DescriptorHeaps::new`]).
    pub fn bind_sets(
        &mut self,
        pipeline: &Pipeline,
        views: crate::descriptor::HeapBind,
        samplers: crate::descriptor::HeapBind,
    ) {
        // (bound past the root arguments' bookkeeping: bound again by the next
        // [`List::bind_root`])
        self.root.lost();
        self.bind_pipeline_sets(pipeline, views, samplers);
    }

    /// [`List::bind_sets`] for [`List::bind_root`].
    pub(crate) fn bind_pipeline_sets(
        &mut self,
        pipeline: &Pipeline,
        views: crate::descriptor::HeapBind,
        samplers: crate::descriptor::HeapBind,
    ) {
        let d = &self.device.raw;
        unsafe { d.cmd_bind_pipeline(self.raw, pipeline.bind_point, pipeline.raw) };
        match &pipeline.root.heap {
            Some(root) => {
                let heaps = &mut self.heaps;
                if heaps.bound != Some((views, samplers)) {
                    let fns = &self.device.heap_mode().fns;
                    let (v, s) = (views.info(), samplers.info());
                    // SAFETY: the heaps' ranges, alive while lists that bind them are.
                    unsafe {
                        (fns.bind_resource_heap)(self.raw, &v);
                        (fns.bind_sampler_heap)(self.raw, &s);
                    }
                    heaps.bound = Some((views, samplers));
                }
                let at = point_index(pipeline.bind_point);
                heaps.used[at] = root.push_bytes;
                // Another layout's (or other heaps') words are not this one's: each entry
                // starts null, and every argument is applied again.
                let key = (std::ptr::from_ref(root) as usize, views.zeros);
                if heaps.layout[at] != key {
                    heaps.layout[at] = key;
                    let data = &mut heaps.data[at];
                    for &(_, offset, kind) in &root.pushed {
                        data[offset as usize / 8] = kind.null(&views, &samplers);
                    }
                    heaps.owner = None;
                    self.root.layout_changed(at);
                }
                if heaps.owner != Some(at) {
                    self.push_data(at, 0, root.push_bytes);
                }
            }
            None => {
                unsafe {
                    d.cmd_bind_descriptor_sets(
                        self.raw,
                        pipeline.bind_point,
                        pipeline.root.layout,
                        2,
                        &[views.set, samplers.set],
                        &[],
                    )
                };
                self.heaps.disturbed();
            }
        }
        self.bound = Some((pipeline.bind_point, pipeline.root.clone()));
        if let Some(c) = &mut self.crumbs {
            use vk::Handle;
            let at = usize::from(pipeline.bind_point == vk::PipelineBindPoint::COMPUTE);
            c.bound[at] = pipeline.raw.as_raw();
        }
        if pipeline.bind_point == vk::PipelineBindPoint::COMPUTE {
            self.compute_pipeline = Some(pipeline.raw);
        }
        if pipeline.bind_point == vk::PipelineBindPoint::GRAPHICS {
            self.draw.mesh = pipeline.mesh;
            self.draw.strip_cut = pipeline.strip_cut;
            self.draw.slots = pipeline.slots;
            self.draw.dirty |= DIRTY_INPUT;
        }
    }

    /// Bytes `from..to` of bind point `at`'s push data to the command buffer, which then holds
    /// that point's (the whole of it is pushed where it held another's).
    fn push_data(&mut self, at: usize, from: u32, to: u32) {
        let heaps = &mut self.heaps;
        let (from, to) = if heaps.owner == Some(at) {
            (from, to)
        } else {
            (0, heaps.used[at].max(to))
        };
        heaps.owner = Some(at);
        let to = to.min((PUSH_WORDS * 8) as u32);
        if from >= to {
            return;
        }
        let bytes = heaps.data[at].as_ptr().cast::<u8>();
        let info = crate::heapapi::PushDataInfo {
            s_type: crate::heapapi::st::PUSH_DATA_INFO,
            p_next: std::ptr::null(),
            offset: from,
            data: crate::heapapi::HostAddressRangeConst {
                // SAFETY: within the point's data.
                address: unsafe { bytes.add(from as usize) }.cast(),
                size: (to - from) as usize,
            },
        };
        // SAFETY: the data lives through the call, which copies it.
        unsafe { (self.device.heap_mode().fns.push_data)(self.raw, &info) };
    }

    /// With descriptor heaps, bind point `at`'s push data to the command buffer, unless it holds
    /// it.
    pub(crate) fn own_push_data(&mut self, at: usize) {
        if self.heaps.owner != Some(at) {
            let used = self.heaps.used[at];
            self.push_data(at, 0, used);
        }
    }

    /// With descriptor heaps, the bound compute pipeline's push data again, after the list's
    /// own program pushed constants.
    pub(crate) fn push_compute_again(&mut self) {
        if self.device.heap.is_none() {
            return;
        }
        self.heaps.owner = None;
        if matches!(&self.bound, Some((vk::PipelineBindPoint::COMPUTE, r)) if r.heap.is_some()) {
            let used = self.heaps.used[1];
            self.push_data(1, 0, used);
        }
    }

    /// The root arguments of the next draw or dispatch: the user data at `user_offset` in
    /// `ring` (a multiple of the device's `minUniformBufferOffsetAlignment`), and the root views,
    /// each `(root parameter, buffer, offset, bytes)`.
    pub fn set_root(
        &mut self,
        ring: &Buffer,
        user_offset: u32,
        cbvs: &[(u8, &Buffer, u64, u64)],
        srvs: &[(u8, &Buffer, u64, u64)],
        uavs: &[(u8, &Buffer, u64, u64)],
    ) -> Result<()> {
        self.bind_user(ring.raw, ring.address, [user_offset; 2])?;
        if cbvs.is_empty() && srvs.is_empty() && uavs.is_empty() {
            return Ok(());
        }
        let pushed: Vec<_> = [
            (SHIFT_CBV, vk::DescriptorType::UNIFORM_BUFFER, cbvs),
            (SHIFT_SRV, vk::DescriptorType::STORAGE_BUFFER, srvs),
            (SHIFT_UAV, vk::DescriptorType::STORAGE_BUFFER, uavs),
        ]
        .into_iter()
        .flat_map(|(shift, ty, views)| {
            views.iter().map(move |&(slot, buffer, offset, range)| {
                let p = crate::root::Pushed::Buffer {
                    buffer: buffer.raw,
                    address: buffer.address,
                    offset,
                    range,
                };
                (shift + u32::from(slot), ty, p)
            })
        })
        .collect();
        self.push_root(&pushed)
    }

    /// The root arguments of the next draw or dispatch, in their general form: the user data at
    /// `user[0]` in `ring` (whose first byte is at card address `address`) for every stage but
    /// the pixel stage and at `user[1]` for the pixel stage (multiples of
    /// `minUniformBufferOffsetAlignment`), and descriptors pushed to set 1, each
    /// `(binding, type, descriptor)`.
    pub fn set_root_pushed(
        &mut self,
        ring: vk::Buffer,
        address: u64,
        user: [u32; 2],
        pushed: &[(u32, vk::DescriptorType, crate::root::Pushed)],
    ) -> Result<()> {
        self.bind_user(ring, address, user)?;
        self.push_root(pushed)
    }

    /// Binds the user data, read from `ring` (at card address `address`) at `user[0]` for
    /// every stage but the pixel stage and `user[1]` for the pixel stage. With sets, the set of
    /// a layout and ring is looked up once while they stay the same; with descriptor heaps the
    /// addresses are pushed.
    pub fn bind_user(&mut self, ring: vk::Buffer, address: u64, user: [u32; 2]) -> Result<()> {
        let Some((point, root)) = &self.bound else {
            return Err(crate::Error::Other(
                "root arguments before a pipeline".into(),
            ));
        };
        if root.heap.is_some() {
            return self.user_addresses(user.map(|u| address + u64::from(u)));
        }
        let set = match &self.user_cache {
            Some((r, b, set)) if Arc::ptr_eq(r, root) && *b == ring => *set,
            _ => {
                let set = root.user_set(ring)?;
                self.user_cache = Some((root.clone(), ring, set));
                set
            }
        };
        unsafe {
            self.device.raw.cmd_bind_descriptor_sets(
                self.raw,
                *point,
                root.layout,
                0,
                &[set],
                &user,
            )
        };
        Ok(())
    }

    /// With descriptor heaps, the user data's card addresses: every stage's but the pixel
    /// stage's, and the pixel stage's.
    pub fn user_addresses(&mut self, addresses: [u64; 2]) -> Result<()> {
        let Some((point, root)) = &self.bound else {
            return Err(crate::Error::Other(
                "root arguments before a pipeline".into(),
            ));
        };
        if root.heap.is_none() {
            return Err(crate::Error::Other(
                "user data by address with descriptor sets".into(),
            ));
        }
        let at = point_index(*point);
        let first = crate::root::PUSH_USER[0] as usize / 8;
        let data = &mut self.heaps.data[at];
        if data[first..first + 2] != addresses || self.heaps.owner != Some(at) {
            data[first..first + 2].copy_from_slice(&addresses);
            self.push_data(at, 0, 16);
        }
        Ok(())
    }

    /// Pushes descriptors to set 1, each `(binding, type, descriptor)`, with no allocation: in
    /// pushes of up to [`PUSH_CHUNK`] each. With descriptor heaps, each is an address or a heap
    /// slot in push data, pushed as one range.
    pub fn push_root(
        &mut self,
        pushed: &[(u32, vk::DescriptorType, crate::root::Pushed)],
    ) -> Result<()> {
        use crate::root::Pushed as P;
        if pushed.is_empty() {
            return Ok(());
        }
        let Some((point, root)) = &self.bound else {
            return Err(crate::Error::Other(
                "root arguments before a pipeline".into(),
            ));
        };
        if let Some(heap) = &root.heap {
            let at = point_index(*point);
            let (views, samplers) = self.heaps.bound.unwrap_or_default();
            let data = &mut self.heaps.data[at];
            let (mut from, mut to) = (u32::MAX, 0);
            for &(binding, _, p) in pushed {
                let Ok(found) = heap.pushed.binary_search_by_key(&binding, |e| e.0) else {
                    continue;
                };
                let (_, offset, kind) = heap.pushed[found];
                let by_address = kind == crate::root::Word::Address;
                // (what the mapping reads, whatever was pushed: an index is never taken for an
                // address, nor the other way; descriptors by handle are the sets' alone, and
                // null here)
                let word = match p {
                    P::Buffer {
                        address, offset, ..
                    } if by_address && address != 0 => address + offset,
                    P::Structure(_, address) if by_address && address != 0 => address,
                    P::Slot(n) if !by_address && n != u32::MAX => u64::from(n),
                    _ => kind.null(&views, &samplers),
                };
                let w = offset as usize / 8;
                if data[w] != word {
                    data[w] = word;
                    from = from.min(offset);
                    to = to.max(offset + 8);
                }
            }
            if self.heaps.owner != Some(at) {
                let used = self.heaps.used[at];
                self.push_data(at, 0, used);
            } else if from < to {
                self.push_data(at, from, to);
            }
            return Ok(());
        }
        let (point, layout) = (*point, root.layout);
        for chunk in pushed.chunks(PUSH_CHUNK) {
            let mut buffers = [vk::DescriptorBufferInfo::default(); PUSH_CHUNK];
            let mut images = [vk::DescriptorImageInfo::default(); PUSH_CHUNK];
            let mut texels = [vk::BufferView::null(); PUSH_CHUNK];
            let mut structures = [vk::AccelerationStructureKHR::null(); PUSH_CHUNK];
            for (i, &(_, _, p)) in chunk.iter().enumerate() {
                match p {
                    P::Buffer {
                        buffer,
                        offset,
                        range,
                        ..
                    } => {
                        buffers[i] = vk::DescriptorBufferInfo {
                            buffer,
                            offset,
                            range,
                        }
                    }
                    P::Image(view, layout) => {
                        images[i] = vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(layout)
                    }
                    P::Sampler(sampler) => {
                        images[i] = vk::DescriptorImageInfo::default().sampler(sampler)
                    }
                    P::Texel(view) => texels[i] = view,
                    P::Structure(s, _) => structures[i] = s,
                    // (a heap's slot is for descriptor heaps: a null descriptor here)
                    P::Slot(_) => {
                        images[i] = vk::DescriptorImageInfo::default()
                            .image_layout(vk::ImageLayout::GENERAL);
                        buffers[i] = vk::DescriptorBufferInfo {
                            buffer: vk::Buffer::null(),
                            offset: 0,
                            range: vk::WHOLE_SIZE,
                        };
                    }
                }
            }
            let mut structure_infos: [vk::WriteDescriptorSetAccelerationStructureKHR<'_>;
                PUSH_CHUNK] = std::array::from_fn(|i| {
                vk::WriteDescriptorSetAccelerationStructureKHR::default()
                    .acceleration_structures(std::slice::from_ref(&structures[i]))
            });
            let mut writes = [vk::WriteDescriptorSet::default(); PUSH_CHUNK];
            for (((i, &(binding, ty, p)), w), s) in chunk
                .iter()
                .enumerate()
                .zip(&mut writes)
                .zip(&mut structure_infos)
            {
                let base = vk::WriteDescriptorSet::default()
                    .dst_binding(binding)
                    .descriptor_type(ty);
                *w = match (p, ty) {
                    (_, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) => {
                        let mut w = base.push_next(s);
                        w.descriptor_count = 1;
                        w
                    }
                    (P::Buffer { .. }, _)
                    | (
                        P::Slot(_),
                        vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER,
                    ) => base.buffer_info(std::slice::from_ref(&buffers[i])),
                    (P::Texel(_), _)
                    | (
                        P::Slot(_),
                        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                        | vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    ) => base.texel_buffer_view(std::slice::from_ref(&texels[i])),
                    _ => base.image_info(std::slice::from_ref(&images[i])),
                };
            }
            unsafe {
                self.device.push.cmd_push_descriptor_set(
                    self.raw,
                    point,
                    layout,
                    1,
                    &writes[..chunk.len()],
                )
            };
        }
        Ok(())
    }

    /// `Dispatch`.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.flush_barriers();
        self.crumb("Dispatch");
        self.end_pass();
        unsafe { self.device.raw.cmd_dispatch(self.raw, x, y, z) };
    }

    /// `CopyBufferRegion`.
    pub fn copy_buffer(
        &mut self,
        to: &Buffer,
        to_offset: u64,
        from: &Buffer,
        from_offset: u64,
        bytes: u64,
    ) {
        // (a region past either buffer's end is cut to what both hold: the copy engine would
        // write past the destination's memory, which D3D12's debug layer refuses and a host
        // copy smaller than the title's memory meets)
        let bytes = bytes
            .min(to.size.saturating_sub(to_offset))
            .min(from.size.saturating_sub(from_offset));
        if bytes == 0 {
            said_once(
                &CUT[0],
                "copies: a buffer region past a buffer's end left out",
            );
            return;
        }
        self.flush_barriers();
        self.crumb("CopyBufferRegion");
        self.end_pass();
        self.transfer_write(Written::buffer(to, to_offset, bytes));
        let region = vk::BufferCopy {
            src_offset: from_offset,
            dst_offset: to_offset,
            size: bytes,
        };
        unsafe {
            self.device
                .raw
                .cmd_copy_buffer(self.raw, from.raw, to.raw, &[region])
        };
    }

    /// Fills `bytes` bytes at `offset` of `buffer` with `word` (`ClearUnorderedAccessViewUint`
    /// of a raw buffer).
    pub fn fill(&mut self, buffer: &Buffer, offset: u64, bytes: u64, word: u32) {
        // (within the buffer, in whole words, as vkCmdFillBuffer takes them)
        let bytes = bytes.min(buffer.size.saturating_sub(offset)) & !3;
        if bytes == 0 || !offset.is_multiple_of(4) {
            said_once(
                &CUT[1],
                "clears: a raw buffer clear past its buffer's end or off a word left out",
            );
            return;
        }
        self.flush_barriers();
        self.crumb("ClearUnorderedAccessViewUint");
        self.end_pass();
        self.transfer_write(Written::buffer(buffer, offset, bytes));
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(self.raw, buffer.raw, offset, bytes, word)
        };
    }
}

/// Rendering into targets, and draws.
impl List {
    /// `OMSetRenderTargets`: the color targets (`None` where one is left out) and the depth
    /// target with whether it is read only (a view of an image in [`State::DepthRead`]).
    pub fn set_targets(
        &mut self,
        colors: &[Option<&ImageView>],
        depth: Option<(&ImageView, bool)>,
    ) {
        self.end_pass();
        self.colors.clear();
        self.colors.extend(
            colors
                .iter()
                .take(MOST_TARGETS)
                .map(|c| c.map(Attachment::from)),
        );
        self.depth = depth.map(|(v, read_only)| (Attachment::from(v), read_only));
    }

    /// Opens a rendering pass on the targets, unless one is open.
    fn begin_pass(&mut self) {
        self.flush_barriers();
        if self.rendering {
            return;
        }
        let views = self
            .colors
            .iter()
            .flatten()
            .chain(self.depth.as_ref().map(|d| &d.0));
        let mut area: Option<(u32, u32, u32)> = None;
        for a in views {
            let (w, h, l) = area.unwrap_or((u32::MAX, u32::MAX, u32::MAX));
            area = Some((
                w.min(a.extent.width),
                h.min(a.extent.height),
                l.min(a.layers),
            ));
        }
        // Without targets (programs that only write views), the scissors bound the pass.
        let (width, height, layers) = area.unwrap_or_else(|| {
            let scissors = &self.draw.scissors[..usize::from(self.draw.scissor_count)];
            let (w, h) = scissors.iter().fold((1, 1), |(w, h), r| {
                (
                    w.max(r.offset.x.max(0) as u32 + r.extent.width),
                    h.max(r.offset.y.max(0) as u32 + r.extent.height),
                )
            });
            (w, h, 1)
        });
        let load = |a: &Attachment, layout| {
            vk::RenderingAttachmentInfo::default()
                .image_view(a.view)
                .image_layout(layout)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let mut colors = [vk::RenderingAttachmentInfo::default(); MOST_TARGETS];
        for (info, c) in colors.iter_mut().zip(&self.colors) {
            if let Some(a) = c {
                *info = load(a, vk::ImageLayout::GENERAL);
            }
        }
        let colors = &colors[..self.colors.len()];
        let depth = self.depth.map(|(a, read_only)| {
            let info = load(&a, vk::ImageLayout::GENERAL);
            let store = if read_only {
                vk::AttachmentStoreOp::NONE
            } else {
                vk::AttachmentStoreOp::STORE
            };
            (info.store_op(store), a.aspect)
        });
        let none = vk::RenderingAttachmentInfo::default();
        let has = |aspect| depth.is_some_and(|(_, a)| a.contains(aspect));
        let info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D::default(),
                extent: vk::Extent2D { width, height },
            })
            .layer_count(layers.max(1))
            .color_attachments(colors)
            .depth_attachment(if has(vk::ImageAspectFlags::DEPTH) {
                &depth.as_ref().unwrap().0
            } else {
                &none
            })
            .stencil_attachment(if has(vk::ImageAspectFlags::STENCIL) {
                &depth.as_ref().unwrap().0
            } else {
                &none
            });
        unsafe { self.device.raw.cmd_begin_rendering(self.raw, &info) };
        self.rendering = true;
    }

    /// Closes the open rendering pass, if any.
    pub(crate) fn end_pass(&mut self) {
        if self.rendering {
            unsafe { self.device.raw.cmd_end_rendering(self.raw) };
            self.rendering = false;
        }
    }

    /// A pass of one view alone, its loads cleared or kept, and `clear` run in it.
    fn clear_pass(
        &mut self,
        a: Attachment,
        color: bool,
        cleared: vk::ImageAspectFlags,
        value: vk::ClearValue,
        rects: &[vk::Rect2D],
    ) {
        self.flush_barriers();
        self.end_pass();
        let whole = rects.is_empty();
        let op = |aspect| {
            if whole && cleared.contains(aspect) {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            }
        };
        let attachment = |aspect| {
            vk::RenderingAttachmentInfo::default()
                .image_view(a.view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(op(aspect))
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(value)
        };
        let color_attachment = [attachment(vk::ImageAspectFlags::COLOR)];
        let colors: &[_] = if color { &color_attachment } else { &[] };
        let none = vk::RenderingAttachmentInfo::default();
        let depth = attachment(vk::ImageAspectFlags::DEPTH);
        let stencil = attachment(vk::ImageAspectFlags::STENCIL);
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: a.extent,
        };
        let info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(a.layers)
            .color_attachments(colors)
            .depth_attachment(
                if !color && a.aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    &depth
                } else {
                    &none
                },
            )
            .stencil_attachment(
                if !color && a.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                    &stencil
                } else {
                    &none
                },
            );
        let d = &self.device.raw;
        unsafe {
            d.cmd_begin_rendering(self.raw, &info);
            if !whole {
                let attachment = vk::ClearAttachment {
                    aspect_mask: cleared,
                    color_attachment: 0,
                    clear_value: value,
                };
                let rects: Vec<_> = rects
                    .iter()
                    .map(|&r| vk::ClearRect {
                        rect: clip(r, a.extent),
                        base_array_layer: 0,
                        layer_count: a.layers,
                    })
                    .filter(|r| r.rect.extent.width > 0 && r.rect.extent.height > 0)
                    .collect();
                if !rects.is_empty() {
                    d.cmd_clear_attachments(self.raw, &[attachment], &rects);
                }
            }
            d.cmd_end_rendering(self.raw);
        }
    }

    /// `ClearRenderTargetView` (of a view of an image in [`State::RenderTarget`]); no rects:
    /// all of it.
    pub fn clear_target(
        &mut self,
        view: &ImageView,
        color: vk::ClearColorValue,
        rects: &[vk::Rect2D],
    ) {
        self.crumb("ClearRenderTargetView");
        self.clear_pass(
            view.into(),
            true,
            vk::ImageAspectFlags::COLOR,
            vk::ClearValue { color },
            rects,
        );
    }

    /// `ClearDepthStencilView` (of a view of an image in [`State::DepthWrite`]): depth, stencil
    /// or both.
    pub fn clear_depth(
        &mut self,
        view: &ImageView,
        depth: Option<f32>,
        stencil: Option<u8>,
        rects: &[vk::Rect2D],
    ) {
        self.crumb("ClearDepthStencilView");
        let mut cleared = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            cleared |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() {
            cleared |= vk::ImageAspectFlags::STENCIL;
        }
        cleared &= view.aspect;
        if cleared.is_empty() {
            return;
        }
        let value = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: depth.unwrap_or(0.0),
                stencil: u32::from(stencil.unwrap_or(0)),
            },
        };
        self.clear_pass(view.into(), false, cleared, value, rects);
    }

    /// `RSSetViewports`.
    pub fn set_viewports(&mut self, viewports: &[Viewport]) {
        let v = &viewports[..viewports.len().min(MOST_VIEWPORTS)];
        let s = &mut self.draw;
        if s.viewports[..usize::from(s.viewport_count)] != *v {
            s.viewports[..v.len()].copy_from_slice(v);
            s.viewport_count = v.len() as u8;
            s.dirty |= DIRTY_VIEWS;
        }
    }

    /// `RSSetScissorRects`.
    pub fn set_scissors(&mut self, rects: &[vk::Rect2D]) {
        let r = &rects[..rects.len().min(MOST_VIEWPORTS)];
        let s = &mut self.draw;
        if s.scissors[..usize::from(s.scissor_count)] != *r {
            s.scissors[..r.len()].copy_from_slice(r);
            s.scissor_count = r.len() as u8;
            s.dirty |= DIRTY_VIEWS;
        }
    }

    /// `IASetVertexBuffers`: from slot `first`, each `(buffer, offset, bytes, stride)`, `None`
    /// to unbind.
    pub fn set_vertex_buffers(&mut self, first: u32, views: &[Option<(&Buffer, u64, u64, u64)>]) {
        let s = &mut self.draw;
        let slots = s.vertex.iter_mut().skip(first as usize);
        for (slot, v) in slots.zip(views) {
            let v = v.map(|(b, offset, bytes, stride)| (b.raw, offset, bytes, stride));
            if *slot != v {
                *slot = v;
                s.dirty |= DIRTY_INPUT;
            }
        }
    }

    /// `IASetIndexBuffer`: the buffer, the offset in it, the bytes of the view
    /// (`vk::WHOLE_SIZE`: to the buffer's end) and the index type. Indices past the view
    /// read 0, as D3D12's do.
    pub fn set_index_buffer(&mut self, view: Option<(&Buffer, u64, u64, vk::IndexType)>) {
        let index = view.map(|(b, offset, size, ty)| {
            let unit = if ty == vk::IndexType::UINT16 { 2 } else { 4 };
            // (a whole number of indices, and at least one: a view of no bytes reads
            // one index of the buffer, not 0)
            let size = if size == vk::WHOLE_SIZE {
                size
            } else {
                (size / unit * unit).max(unit)
            };
            (b.raw, offset, size, ty)
        });
        if self.draw.index != index {
            self.draw.index = index;
            self.draw.dirty |= DIRTY_INPUT;
        }
    }

    /// `IASetPrimitiveTopology` (`crate::d3d12::topology`).
    pub fn set_topology(&mut self, topology: vk::PrimitiveTopology) {
        if self.draw.topology != topology {
            self.draw.topology = topology;
            self.draw.dirty |= DIRTY_INPUT;
        }
    }

    /// `OMSetStencilRef`.
    pub fn set_stencil_ref(&mut self, reference: u32) {
        if self.draw.stencil_ref != reference {
            self.draw.stencil_ref = reference;
            self.draw.dirty |= DIRTY_FIXED;
        }
    }

    /// `OMSetBlendFactor`.
    pub fn set_blend_factor(&mut self, factor: [f32; 4]) {
        if self.draw.blend_factor != factor {
            self.draw.blend_factor = factor;
            self.draw.dirty |= DIRTY_FIXED;
        }
    }

    /// `OMSetDepthBounds`.
    pub fn set_depth_bounds(&mut self, min: f32, max: f32) {
        if self.draw.depth_bounds != (min, max) {
            self.draw.depth_bounds = (min, max);
            self.draw.dirty |= DIRTY_FIXED;
        }
    }

    /// Opens the pass and sets what changed of the draw state; `false`: nothing would be
    /// drawn (no viewport).
    pub(crate) fn before_draw(&mut self) -> bool {
        self.flush_barriers();
        if self.draw.viewport_count == 0 {
            return false;
        }
        self.begin_pass();
        let dirty = self.draw.dirty;
        if dirty == 0 {
            return true;
        }
        let (d, cb, s) = (&self.device.raw, self.raw, &self.draw);
        unsafe {
            if dirty & DIRTY_VIEWS != 0 {
                let n = usize::from(s.viewport_count);
                let viewports: [vk::Viewport; MOST_VIEWPORTS] = std::array::from_fn(|i| {
                    let v = s.viewports[i];
                    vk::Viewport {
                        x: v.x,
                        y: v.y + v.height,
                        width: v.width,
                        height: -v.height,
                        min_depth: v.min_depth,
                        max_depth: v.max_depth,
                    }
                });
                // Vulkan draws with as many scissors as viewports; D3D12 one that is not set as
                // empty. (Vulkan's scissors start at or after 0.)
                let cut =
                    |at: i32, size: u32| (at.max(0), size.saturating_sub((-at).max(0) as u32));
                let scissors: [vk::Rect2D; MOST_VIEWPORTS] = std::array::from_fn(|i| {
                    if i >= usize::from(s.scissor_count) {
                        return vk::Rect2D::default();
                    }
                    let r = s.scissors[i];
                    let (x, width) = cut(r.offset.x, r.extent.width);
                    let (y, height) = cut(r.offset.y, r.extent.height);
                    vk::Rect2D {
                        offset: vk::Offset2D { x, y },
                        extent: vk::Extent2D { width, height },
                    }
                });
                d.cmd_set_viewport_with_count(cb, &viewports[..n]);
                d.cmd_set_scissor_with_count(cb, &scissors[..n]);
            }
            if dirty & DIRTY_FIXED != 0 {
                d.cmd_set_stencil_reference(
                    cb,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    s.stencil_ref,
                );
                d.cmd_set_blend_constants(cb, &s.blend_factor);
                if self.device.caps.depth_bounds {
                    d.cmd_set_depth_bounds(cb, s.depth_bounds.0, s.depth_bounds.1);
                }
            }
            if dirty & DIRTY_INPUT != 0 && !s.mesh {
                use vk::PrimitiveTopology as T;
                let strip = matches!(
                    s.topology,
                    T::LINE_STRIP
                        | T::TRIANGLE_STRIP
                        | T::LINE_STRIP_WITH_ADJACENCY
                        | T::TRIANGLE_STRIP_WITH_ADJACENCY
                );
                d.cmd_set_primitive_topology(cb, s.topology);
                let list_cut = s.strip_cut && !strip;
                if list_cut {
                    static SAID: std::sync::atomic::AtomicBool =
                        std::sync::atomic::AtomicBool::new(false);
                    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        tracing::info!(
                            topology = ?s.topology,
                            cut = self.device.caps.list_restart,
                            "a list draw whose pipeline has a strip cut value (said once): an index of all \
                             ones cuts it only with LARP_LIST_RESTART=1"
                        );
                    }
                }
                d.cmd_set_primitive_restart_enable(
                    cb,
                    s.strip_cut && (strip || self.device.caps.list_restart),
                );
                // Every slot the pipeline reads, a null buffer (zeros, as D3D12 reads) where none
                // is set; one call for each run of slots.
                let mut buffers = [vk::Buffer::null(); 32];
                let (mut offsets, mut sizes, mut strides) = ([0; 32], [0; 32], [0; 32]);
                let mut slot = 0;
                while slot < 32 {
                    if s.slots >> slot & 1 == 0 {
                        slot += 1;
                        continue;
                    }
                    let first = slot;
                    let mut k = 0;
                    while slot < 32 && s.slots >> slot & 1 != 0 {
                        let (b, o, n, st) =
                            s.vertex[slot as usize].unwrap_or((vk::Buffer::null(), 0, 0, 0));
                        buffers[k] = b;
                        offsets[k] = o;
                        sizes[k] = if b == vk::Buffer::null() {
                            vk::WHOLE_SIZE
                        } else {
                            n
                        };
                        strides[k] = st;
                        k += 1;
                        slot += 1;
                    }
                    d.cmd_bind_vertex_buffers2(
                        cb,
                        first,
                        &buffers[..k],
                        &offsets[..k],
                        Some(&sizes[..k]),
                        Some(&strides[..k]),
                    );
                }
                if let Some((buffer, offset, size, ty)) = s.index {
                    self.device
                        .maintenance5
                        .cmd_bind_index_buffer2(cb, buffer, offset, size, ty);
                }
            }
        }
        self.draw.dirty = 0;
        true
    }

    /// Keeps `view` until the list is reset (its last run has finished): for a view made for
    /// one recording.
    pub fn keep_view(&mut self, view: ImageView) {
        self.temporary_views.push(view);
    }

    /// Lets a vendor's library record into the list (NGX's evaluation, AMD's FidelityFX
    /// dispatches, Streamline's tagged work): `record` gets the command buffer, with no rendering
    /// pass open. What it binds and sets is its own, as on D3D12: afterwards the list has no
    /// pipeline bound (bind one, and its root arguments, before the next draw or dispatch), and
    /// its draw state is set again at the next draw.
    pub fn record_external<R>(
        &mut self,
        what: &'static str,
        record: impl FnOnce(vk::CommandBuffer) -> R,
    ) -> R {
        self.crumb(what);
        self.end_pass();
        self.flush_barriers();
        let r = record(self.raw);
        self.heaps.disturbed();
        self.root.lost();
        self.bound = None;
        self.compute_pipeline = None;
        self.draw.dirty = DIRTY_ALL;
        r
    }

    pub(crate) fn has_index_buffer(&self) -> bool {
        self.draw.index.is_some()
    }

    /// `DrawInstanced`.
    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        self.crumb("DrawInstanced");
        if self.before_draw() {
            unsafe {
                self.device.raw.cmd_draw(
                    self.raw,
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                )
            };
        }
    }

    /// `DrawIndexedInstanced`.
    pub fn draw_indexed(
        &mut self,
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    ) {
        if self.draw.index.is_none() {
            // (D3D12 reads zeros without an index buffer: one vertex, over and over)
            tracing::warn!("an indexed draw without an index buffer: not drawn");
            return;
        }
        self.crumb("DrawIndexedInstanced");
        if self.before_draw() {
            unsafe {
                self.device.raw.cmd_draw_indexed(
                    self.raw,
                    indices,
                    instances,
                    first_index,
                    base_vertex,
                    first_instance,
                )
            };
        }
    }

    /// `DispatchMesh`.
    pub fn draw_mesh(&mut self, x: u32, y: u32, z: u32) {
        let Some(mesh) = self.device.mesh.clone() else {
            return;
        };
        self.crumb("DispatchMesh");
        if self.before_draw() {
            unsafe { mesh.cmd_draw_mesh_tasks(self.raw, x, y, z) };
        }
    }

    /// `CopyTextureRegion` from a texture's subresource (`mip`, `layer`, `aspect`) at `at` into a
    /// buffer laid out as `footprint` gives (the texture in [`State::CopySource`]).
    pub fn copy_image_to_buffer(
        &mut self,
        to: &Buffer,
        footprint: Footprint,
        from: &dyn Texture,
        (mip, layer, aspect): (u32, u32, vk::ImageAspectFlags),
        at: vk::Offset3D,
    ) -> Result<()> {
        let Some(region) = copy_region(from, to, footprint, (mip, layer, aspect), at)? else {
            return Ok(());
        };
        self.flush_barriers();
        self.crumb("CopyTextureRegion");
        self.end_pass();
        let block = crate::format::texel(from.desc().format, aspect).map_or(1, |t| t.1);
        let slice = footprint.slice_height.max(footprint.height).div_ceil(block);
        let rows = slice * (footprint.depth.max(1) - 1) + footprint.height.div_ceil(block);
        let bytes = u64::from(footprint.row_pitch) * u64::from(rows);
        self.transfer_write(Written::buffer(to, footprint.offset, bytes));
        unsafe {
            self.device.raw.cmd_copy_image_to_buffer(
                self.raw,
                from.image(),
                vk::ImageLayout::GENERAL,
                to.raw,
                &[region],
            )
        };
        Ok(())
    }

    /// `CopyTextureRegion` into a texture's subresource at `at` from a buffer laid out as
    /// `footprint` gives (the texture in [`State::CopyDest`]).
    pub fn copy_buffer_to_image(
        &mut self,
        to: &dyn Texture,
        (mip, layer, aspect): (u32, u32, vk::ImageAspectFlags),
        at: vk::Offset3D,
        from: &Buffer,
        footprint: Footprint,
    ) -> Result<()> {
        let Some(region) = copy_region(to, from, footprint, (mip, layer, aspect), at)? else {
            return Ok(());
        };
        self.flush_barriers();
        self.crumb("CopyTextureRegion");
        self.end_pass();
        self.transfer_write(Written::Image(to.image(), mip, layer));
        unsafe {
            self.device.raw.cmd_copy_buffer_to_image(
                self.raw,
                from.raw,
                to.image(),
                vk::ImageLayout::GENERAL,
                &[region],
            )
        };
        Ok(())
    }
}

/// `r` within `extent`.
fn clip(r: vk::Rect2D, extent: vk::Extent2D) -> vk::Rect2D {
    let x0 = r.offset.x.clamp(0, extent.width as i32);
    let y0 = r.offset.y.clamp(0, extent.height as i32);
    let x1 = (r.offset.x + r.extent.width as i32).clamp(x0, extent.width as i32);
    let y1 = (r.offset.y + r.extent.height as i32).clamp(y0, extent.height as i32);
    vk::Rect2D {
        offset: vk::Offset2D { x: x0, y: y0 },
        extent: vk::Extent2D {
            width: (x1 - x0) as u32,
            height: (y1 - y0) as u32,
        },
    }
}

/// A buffer-image copy of a footprint, its row pitch in texels; its extent within the
/// subresource (D3D12's footprints of small mips of block-compressed textures are whole blocks,
/// which Vulkan copies only as far as the mip reaches).
fn copy_region(
    image: &dyn Texture,
    buffer: &Buffer,
    f: Footprint,
    (mip, layer, aspect): (u32, u32, vk::ImageAspectFlags),
    at: vk::Offset3D,
) -> Result<Option<vk::BufferImageCopy>> {
    let (bytes, block) = crate::format::texel(image.desc().format, aspect).ok_or_else(|| {
        crate::Error::Other(format!("a copy of {:?} texels", image.desc().format))
    })?;
    if !f.row_pitch.is_multiple_of(bytes) {
        return Err(crate::Error::Other(format!(
            "a row pitch of {} bytes, of texels of {bytes}",
            f.row_pitch
        )));
    }
    let desc = image.desc();
    let volume = desc.dim == vk::ImageType::TYPE_3D;
    let layers = if volume { 1 } else { desc.depth_or_layers };
    let extent = within(image, mip, at, f.width, f.height, f.depth.max(1));
    let extent = vk::Extent3D {
        depth: if volume { extent.depth } else { 1 },
        ..extent
    };
    // (the buffer bytes the copy reaches: its last texel block's end)
    let (w, h) = (extent.width.div_ceil(block), extent.height.div_ceil(block));
    let row = u64::from(f.row_pitch);
    let slice = row * u64::from(f.slice_height.max(f.height).div_ceil(block));
    let end = f.offset
        + slice * u64::from(extent.depth.saturating_sub(1))
        + row * u64::from(h.saturating_sub(1))
        + u64::from(w * bytes);
    // (a subresource the image has not, a region outside it or past the buffer's end is left
    // out, as the debug layer refuses it: the copy engine would write past the memory)
    if mip >= desc.mips
        || layer >= layers
        || (!volume && at.z != 0)
        || w == 0
        || h == 0
        || extent.depth == 0
        || end > buffer.size
    {
        said_once(
            &CUT[2],
            "copies: a texture region outside its texture or past its buffer's end left out",
        );
        return Ok(None);
    }
    Ok(Some(vk::BufferImageCopy {
        buffer_offset: f.offset,
        buffer_row_length: f.row_pitch / bytes * block,
        buffer_image_height: f.slice_height.max(f.height).div_ceil(block) * block,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
        },
        image_offset: at,
        image_extent: extent,
    }))
}

/// Copies and clears cut or left out because they reach past their resources: said once each.
pub(crate) static CUT: [std::sync::atomic::AtomicBool; 4] =
    [const { std::sync::atomic::AtomicBool::new(false) }; 4];

pub(crate) fn said_once(said: &std::sync::atomic::AtomicBool, what: &str) {
    if !said.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!("{what} (said once)");
    }
}

/// `width` x `height` x `depth` from `at` in mip `mip` of `image`, as far as the mip reaches.
pub(crate) fn within(
    image: &dyn Texture,
    mip: u32,
    at: vk::Offset3D,
    width: u32,
    height: u32,
    depth: u32,
) -> vk::Extent3D {
    let desc = image.desc();
    let size = |n: u32, from: i32| (n >> mip).max(1).saturating_sub(from.max(0) as u32);
    let volume = desc.dim == vk::ImageType::TYPE_3D;
    vk::Extent3D {
        width: width.min(size(desc.width, at.x)),
        height: height.min(size(desc.height, at.y)),
        depth: if volume {
            depth.min(size(desc.depth_or_layers, at.z))
        } else {
            depth
        },
    }
}

impl Drop for List {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_command_pool(self.pool, None);
            for &p in &self.pools {
                self.device.raw.destroy_query_pool(p, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;

    #[test]
    fn barriers_name_only_what_the_lists_queue_runs() {
        let graphics = queue_masks(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE);
        let compute = queue_masks(vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER);
        let copy = queue_masks(vk::QueueFlags::TRANSFER);
        let shaders = S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COMPUTE_SHADER;
        let read = A::SHADER_SAMPLED_READ;
        assert_eq!(on_queue(graphics, shaders, read), (shaders, read));
        assert_eq!(on_queue(compute, shaders, read), (S::COMPUTE_SHADER, read));
        // (work none of which runs on the queue orders everything that does)
        assert_eq!(
            on_queue(
                compute,
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_WRITE
            ),
            (S::ALL_COMMANDS, A::NONE)
        );
        assert_eq!(
            on_queue(copy, shaders | S::COPY, read | A::TRANSFER_READ),
            (S::COPY, A::TRANSFER_READ)
        );
        assert_eq!(on_queue(copy, S::NONE, A::NONE), (S::NONE, A::NONE));
    }

    #[test]
    fn barriers_name_only_stages_the_device_has() {
        let plain = device_masks(false, false);
        let rays = device_masks(true, true);
        // (D3D12's structure-copy sync, on a device without ray_tracing_maintenance1)
        let copy = structure_copies(S::ACCELERATION_STRUCTURE_COPY_KHR | S::COMPUTE_SHADER);
        assert_eq!(
            on_queue(rays, copy, A::ACCELERATION_STRUCTURE_READ_KHR),
            (
                S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER,
                A::ACCELERATION_STRUCTURE_READ_KHR
            )
        );
        assert_eq!(
            on_queue(plain, copy, A::ACCELERATION_STRUCTURE_READ_KHR),
            (S::COMPUTE_SHADER, A::NONE)
        );
        assert_eq!(
            on_queue(plain, S::MESH_SHADER_EXT, A::SHADER_SAMPLED_READ),
            (S::ALL_COMMANDS, A::SHADER_SAMPLED_READ)
        );
        assert_eq!(
            on_queue(rays, S::MESH_SHADER_EXT, A::SHADER_SAMPLED_READ),
            (S::MESH_SHADER_EXT, A::SHADER_SAMPLED_READ)
        );
    }
}
