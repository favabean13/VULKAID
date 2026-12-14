//! D3D12's API as `larp-gpu` calls it, over Vulkan (`larp-vk`): the host side of the native
//! Vulkan port (`docs/vulkan-port.md`).
//!
//! The names are the `windows` crate's: the interfaces (`ID3D12Device`, `ID3D12Resource`, ...)
//! are this crate's objects behind counted references ([`com`]), with the methods `larp-gpu`
//! calls, of the same signatures; the plain data types and constants are generated from the
//! `windows` crate's ([`types`], `scripts/gen_d3d_types.py`); the structures that hold objects
//! are written out ([`hand`]). So `larp-gpu` moves from D3D12 to Vulkan by naming this crate
//! where it named `windows::Win32::Graphics::{Direct3D12, Dxgi, Direct3D}`.
//!
//! What D3D12 has that Vulkan has otherwise is done here:
//! - GPU virtual addresses are Vulkan buffer device addresses, looked up to their buffer for
//!   root views and vertex, index and indirect buffers ([`resource`]);
//! - descriptor handles are numbers this crate gives out: a heap's id and a slot ([`descriptor`]);
//! - root signatures are serialized to a blob of this crate's and made pipeline layouts in the
//!   shape `larp_vk::RootLayout` binds ([`root`]);
//! - programs are SPIR-V: the translator's, and the layer's own from `larp-spirv`, which
//!   `D3DCompile` gives by their source ([`compile`]);
//! - images stay in Vulkan's `GENERAL` layout but when presented, so D3D12's resource states
//!   and their implicit promotions are barriers of stages and accesses only ([`list`]).

// The methods are unsafe as the `windows` crate's are, for the same reasons (raw pointers of D3D12's).
#![allow(clippy::missing_safety_doc)]

pub mod com;
pub mod hand;
pub mod own;
pub mod types;

pub mod blob;
pub mod compile;
pub mod debug;
pub mod descriptor;
pub mod device;
pub mod dxgi;
pub mod indirect;
pub mod list;
pub mod pipeline;
pub mod query;
pub mod queue;
pub use larp_vk::reflect;
pub mod resource;
pub mod root;

pub use com::*;
pub use hand::*;
pub use own::*;
pub use types::*;

pub use blob::*;
pub use compile::*;
pub use debug::*;
pub use device::*;
pub use dxgi::*;
pub use root::*;
