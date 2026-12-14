//! D3D12's data types as the title passes them, and their conversion to larp-vk's.

pub(crate) mod pipeline;
pub(crate) mod root;
mod types;

pub use types::*;
pub use windows::Win32::Foundation::{HANDLE, LUID, POINT, RECT};
pub use windows::core::PCSTR;

/// `E_FAIL`, with a message.
pub(crate) fn fail(message: impl AsRef<str>) -> windows::core::Error {
    windows::core::Error::new(
        windows::core::HRESULT(0x8000_4005_u32 as i32),
        message.as_ref(),
    )
}

/// `E_INVALIDARG`, with a message.
pub(crate) fn invalid(message: impl AsRef<str>) -> windows::core::Error {
    windows::core::Error::new(
        windows::core::HRESULT(0x8007_0057_u32 as i32),
        message.as_ref(),
    )
}
