//! The Vulkan host of the native port (`docs/vulkan-port.md`): what `larp-gpu` asks of the PC's
//! graphics API, on Vulkan 1.3 instead of D3D12.
//!
//! The interface keeps D3D12's shape, so that `larp-gpu`'s calls move over one for one: a
//! [`Device`] with three queues, [`Fence`]s with values (timeline semaphores), [`Heap`]s with
//! buffers and images placed in them, a view heap and a sampler heap indexed directly by the
//! programs ([`DescriptorHeaps`]), root signatures as pipeline layouts ([`RootLayout`]), and
//! [`List`]s recorded with resource states rather than image layouts.
//!
//! The bindings follow the translator's (`larp_shader::emit::translate_spirv`):
//!
//! | D3D12 | here |
//! |---|---|
//! | user data, `b0, space0` | set 0, binding 0: a dynamic uniform buffer into a ring, one offset per draw |
//! | static samplers `s<n>, space0` | set 0, binding 768 + n: immutable samplers |
//! | root CBVs, SRVs, UAVs of parameter n (`space1`) | set 1 (push descriptors): bindings n, 256 + n, 512 + n |
//! | the view heap | set 2, binding 0: one array of mutable descriptors (any view type per slot) |
//! | the sampler heap | set 3, binding 0: an array of samplers |
//!
//! Nothing here is Windows-only (window surfaces come from `raw-window-handle`), so the crate builds and its tests run
//! on any system with a Vulkan driver (a software one does: Mesa's lavapipe).

mod adapter;
mod addresses;
mod alloc;
mod binary;
mod bind;
mod breadcrumbs;
mod copy;
pub mod d3d12;
mod descriptor;
mod device;
mod error;
mod fence;
pub mod format;
mod heapapi;
pub mod host;
mod indirect;
mod lanes;
mod latency;
mod link;
mod list;
mod marks;
mod memory;
mod pipeline;
mod present;
mod query;
pub mod reflect;
mod resolve;
mod resource;
mod root;
mod sampler;
pub mod sdk;
mod signature;
mod slot;
mod sparse;
mod structure;
mod swapchain;
mod ui;
mod view;

pub use adapter::{Adapter, adapters};
pub use alloc::{HeapBytes, How, PlacedImage, Placement, SMALL_MOST, TextureHeaps};
pub use ash::vk;
pub use binary::{Binary, Made, PipelineBinaries, binaries, uncached};
pub use bind::{Resolve, RootArg, RootMap, Target, UserFrom};
pub use breadcrumbs::Breadcrumbs;
pub use copy::{Box3, Placed, Subresource, subresource};
pub use descriptor::{DescriptorHeaps, HeapBind, NullKind, View};
pub use device::{
    Caps, Device, DeviceOptions, Handles, MemoryBudget, Queue, QueueKind, SpareQueues,
};
pub use error::{Error, Result};
pub use fence::Fence;
pub use indirect::Indirect;
pub use lanes::{Lane, Lanes};
pub use latency::{LatencyMarker, LowLatency};
pub use list::{Barrier, Footprint, List, State, Viewport};
pub use memory::{Buffer, Heap, HeapKind, Image, ImageDesc, Texture};
pub use pipeline::{
    Blend, DepthStencil, GraphicsDesc, Pipeline, Rasterizer, ShaderCode, StencilFace, TargetBlend,
    VertexInput,
};
pub use present::{Presenter, PresenterDesc, chain_format, reflex};
pub use query::{QueryHeap, QueryKind};
pub use resource::{Keepsake, Memory, Place, Resource, ResourceDesc};
pub use root::{
    PIXEL_SHIFT, Pushed, RootLayout, RootShape, SHIFT_CBV, SHIFT_SAMPLER, SHIFT_SRV, SHIFT_UAV,
};
pub use sampler::SamplerDesc;
pub use signature::{
    CBV, Kind, OFFSET_APPEND, Range, RootDesc, RootParam, RootSignature, SRV, SignatureLayout,
    StaticSampler, UAV, param_type, view_class,
};
pub use slot::{
    Desc, INCREMENT, Kept, Slot, SlotHeap, copy_slots, described, read_slot, slot, typed_buffer,
    write_slot,
};
pub use sparse::{TILE, TileRange};
pub use structure::{
    Aabbs, BuildInputs, CopyMode, Geometry, Level, PrebuildInfo, Structure, Triangles,
};
pub use swapchain::{BackBuffer, Hdr10Metadata, Surface, Swapchain, SwapchainDesc};
pub use ui::{Ui, UiCommand, UiFormat, UiFrame, UiList, UiVertex};
pub use view::{BufferView, IDENTITY_MAPPING, ImageView, TexView, ViewDesc, ViewUse};
