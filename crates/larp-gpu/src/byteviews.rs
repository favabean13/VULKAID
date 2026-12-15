//! Buffer shader resource views.
//!
//! Microsoft's runtime refused a buffer view ending past a buffer's first
//! 4 GiB, which made a view inside a long host copy need
//! `ID3D12Device15::TryCreateShaderResourceView` by byte offset. On Vulkan
//! a buffer view's offset and range are 64-bit, so the facade's
//! `CreateShaderResourceView` places any view by element: one path.

use crate::d3d12::*;

/// The buffer view `desc` (dimension BUFFER) of `buffer` into the slot `at`, of `element`
/// bytes an element: written straight into the host's view heap as larp-vk takes it (bytes
/// and, typed, a format; no Vulkan view made), or a null view if it cannot be.
pub(crate) fn srv(
    buffer: &crate::res::Res,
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
    write(buffer, desc.Format, view, element, false, at);
    crate::shows::wrote(at, Some(buffer), "as a buffer view");
}

/// The unordered access view `desc` (dimension BUFFER) of `buffer` into the slot `at`, as
/// [`srv`].
pub(crate) fn uav(
    buffer: &crate::res::Res,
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
    write(buffer, desc.Format, view, element, true, at);
}

/// Elements `first..first + count` of `element` bytes of `buffer` (`untyped`: raw or
/// structured, else typed as `format`) into the slot `at`; a null view if it cannot be made.
fn write(
    buffer: &crate::res::Res,
    format: DXGI_FORMAT,
    (first, count, untyped): (u64, u32, bool),
    element: u64,
    storage: bool,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let typed = if untyped {
        None
    } else {
        match larp_vk::format::resource(format.0 as u32) {
            Some(f) => Some(f),
            None => {
                tracing::warn!(
                    format = format.0,
                    "a buffer view of an unknown format: a null view made"
                );
                let kind = if storage {
                    larp_vk::NullKind::StorageTexel
                } else {
                    larp_vk::NullKind::UniformTexel
                };
                return crate::views::null_of(at, kind, storage);
            }
        }
    };
    let (offset, range) = (first * element, u64::from(count) * element);
    crate::views::buffer(at, buffer, typed, offset, range, storage);
}
