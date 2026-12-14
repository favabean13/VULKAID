//! Descriptor heaps on larp-vk ([`larp_vk::SlotHeap`]): a handle is its slot's address.

use std::sync::Arc;

use crate::gpu::error as vk;
use crate::d3d12::{
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
};
use windows::core::Result;

/// A descriptor heap.
pub(crate) type Heap = Arc<larp_vk::SlotHeap>;

/// A descriptor heap of `desc`.
pub(crate) fn heap(device: &crate::gpu::Device, desc: &D3D12_DESCRIPTOR_HEAP_DESC) -> Result<Heap> {
    let lanes = device.lanes();
    lanes.alive().map_err(vk)?;
    let made = larp_vk::SlotHeap::new(
        device.vk(),
        desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        desc.NumDescriptors,
        desc.Flags
            .contains(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE),
    );
    lanes.check(made).map_err(vk)
}
