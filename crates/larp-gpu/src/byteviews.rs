//! Buffer shader resource views.
//!
//! Microsoft's runtime refused a buffer view ending past a buffer's first
//! 4 GiB, which made a view inside a long host copy need
//! `ID3D12Device15::TryCreateShaderResourceView` by byte offset. On Vulkan
//! a buffer view's offset and range are 64-bit, so the facade's
//! `CreateShaderResourceView` places any view by element: one path.

use larp_d3d::*;

/// The buffer view `desc` (dimension BUFFER) of `buffer` into the slot `at`, of `element`
/// bytes an element: written straight into the host's view heap as larp-vk takes it (bytes
/// and, typed, a format; no Vulkan view made), or as the description says if it cannot be.
pub(crate) fn srv(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    element: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc.Anonymous.Buffer };
    let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let view = (
        b.FirstElement,
        b.NumElements,
        raw || b.StructureByteStride > 0,
    );
    if !write(buffer, desc.Format, view, element, false, at) {
        // SAFETY: a live buffer and a slot of a heap of ours.
        unsafe { device.CreateShaderResourceView(buffer, Some(desc), at) };
    }
    crate::shows::wrote(at, Some(buffer), "as a buffer view");
}

/// The unordered access view `desc` (dimension BUFFER) of `buffer` into the slot `at`, as
/// [`srv`].
pub(crate) fn uav(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC,
    element: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc.Anonymous.Buffer };
    let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let view = (
        b.FirstElement,
        b.NumElements,
        raw || b.StructureByteStride > 0,
    );
    if !write(buffer, desc.Format, view, element, true, at) {
        // SAFETY: a live buffer and a slot of a heap of ours.
        unsafe {
            device.CreateUnorderedAccessView(buffer, None::<&ID3D12Resource>, Some(desc), at)
        };
    }
}

/// Elements `first..first + count` of `element` bytes of `buffer` (`untyped`: raw or
/// structured, else typed as `format`) into the slot `at`; false if not written.
fn write(
    buffer: &ID3D12Resource,
    format: DXGI_FORMAT,
    (first, count, untyped): (u64, u32, bool),
    element: u64,
    storage: bool,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> bool {
    let typed = if untyped {
        None
    } else {
        match larp_vk::format::resource(format.0 as u32) {
            Some(f) => Some(f),
            None => return false,
        }
    };
    if element == 0 {
        return false;
    }
    // SAFETY: a slot of a heap of ours.
    unsafe {
        larp_d3d::descriptor::write_buffer(
            at,
            buffer,
            typed,
            first * element,
            u64::from(count) * element,
            storage,
        )
    }
    .is_ok()
}
