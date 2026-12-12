//! The Windows foundation types the D3D12 and DXGI types name (`GUID`, `LUID`, `RECT`, window
//! and event handles, C strings): the `windows` crate's, so that they are the types `larp-gpu`
//! names for its windows and events. Also the errors this crate answers with.

#![allow(non_camel_case_types, non_snake_case, clippy::upper_case_acronyms)]

pub use windows_result::{BOOL, HRESULT};
// (not re-exported: a glob import of the crate must leave `std`'s `Result` alone, as the
// `windows` crate's D3D12 module does; they are `windows::core`'s, which callers name)
pub(crate) use windows_result::{Error, Result};

// On Windows, the `windows` crate's own: what `larp-gpu` names elsewhere (windows, events,
// monitors) is then the same type it gives here.
#[cfg(windows)]
pub use windows::Win32::Foundation::{HANDLE, HWND, LUID, POINT, RECT};
#[cfg(windows)]
pub use windows::Win32::Graphics::Gdi::HMONITOR;
#[cfg(windows)]
pub use windows::core::{GUID, HSTRING, PCSTR, PCWSTR, s};

// Elsewhere (where the `windows` crate does not build: the tests on Linux), the same types.
#[cfg(not(windows))]
pub use elsewhere::*;

#[cfg(not(windows))]
mod elsewhere {
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct GUID {
        pub data1: u32,
        pub data2: u16,
        pub data3: u16,
        pub data4: [u8; 8],
    }

    impl GUID {
        pub const fn from_u128(uuid: u128) -> Self {
            Self {
                data1: (uuid >> 96) as u32,
                data2: (uuid >> 80 & 0xffff) as u16,
                data3: (uuid >> 64 & 0xffff) as u16,
                data4: (uuid as u64).to_be_bytes(),
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct LUID {
        pub LowPart: u32,
        pub HighPart: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct RECT {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct POINT {
        pub x: i32,
        pub y: i32,
    }

    /// A window (`HWND`).
    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct HWND(pub *mut core::ffi::c_void);

    impl Default for HWND {
        fn default() -> Self {
            Self(core::ptr::null_mut())
        }
    }

    /// A Win32 handle (an event's).
    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct HANDLE(pub *mut core::ffi::c_void);

    impl Default for HANDLE {
        fn default() -> Self {
            Self(core::ptr::null_mut())
        }
    }

    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct HMONITOR(pub *mut core::ffi::c_void);

    impl Default for HMONITOR {
        fn default() -> Self {
            Self(core::ptr::null_mut())
        }
    }

    /// A NUL-terminated byte string.
    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PCSTR(pub *const u8);

    impl PCSTR {
        pub const fn null() -> Self {
            Self(core::ptr::null())
        }
        pub const fn from_raw(p: *const u8) -> Self {
            Self(p)
        }
        pub fn is_null(&self) -> bool {
            self.0.is_null()
        }
        /// # Safety
        /// A NUL-terminated string.
        pub unsafe fn as_bytes(&self) -> &[u8] {
            unsafe { core::ffi::CStr::from_ptr(self.0.cast()) }.to_bytes()
        }
    }

    impl Default for PCSTR {
        fn default() -> Self {
            Self::null()
        }
    }

    /// A NUL-terminated UTF-16 string.
    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PCWSTR(pub *const u16);

    impl PCWSTR {
        pub const fn null() -> Self {
            Self(core::ptr::null())
        }
        pub const fn from_raw(p: *const u16) -> Self {
            Self(p)
        }
        pub fn is_null(&self) -> bool {
            self.0.is_null()
        }
        /// # Safety
        /// A NUL-terminated string, or null.
        pub unsafe fn to_string(
            &self,
        ) -> core::result::Result<String, std::string::FromUtf16Error> {
            if self.0.is_null() {
                return Ok(String::new());
            }
            let mut n = 0;
            while unsafe { *self.0.add(n) } != 0 {
                n += 1;
            }
            String::from_utf16(unsafe { core::slice::from_raw_parts(self.0, n) })
        }
    }

    impl Default for PCWSTR {
        fn default() -> Self {
            Self::null()
        }
    }

    /// A string as `windows::core::HSTRING` holds one (here, Rust's).
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct HSTRING(pub String);

    impl From<&str> for HSTRING {
        fn from(s: &str) -> Self {
            Self(s.to_owned())
        }
    }

    impl From<String> for HSTRING {
        fn from(s: String) -> Self {
            Self(s)
        }
    }

    impl From<&String> for HSTRING {
        fn from(s: &String) -> Self {
            Self(s.clone())
        }
    }

    impl core::fmt::Display for HSTRING {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            f.write_str(&self.0)
        }
    }

    /// A NUL-terminated string literal as a [`PCSTR`] (`windows::core::s!`).
    #[macro_export]
    macro_rules! s {
        ($s:literal) => {
            $crate::PCSTR::from_raw(::core::concat!($s, "\0").as_ptr())
        };
    }
}

/// `E_FAIL`, with a message.
pub fn fail(message: impl AsRef<str>) -> Error {
    Error::new(HRESULT(0x8000_4005_u32 as i32), message)
}

/// `E_INVALIDARG`, with a message.
pub fn invalid(message: impl AsRef<str>) -> Error {
    Error::new(HRESULT(0x8007_0057_u32 as i32), message)
}

/// `E_OUTOFMEMORY`, with a message.
pub fn out_of_memory(message: impl AsRef<str>) -> Error {
    Error::new(HRESULT(0x8007_000E_u32 as i32), message)
}

/// `DXGI_ERROR_DEVICE_REMOVED`.
pub fn removed(message: impl AsRef<str>) -> Error {
    Error::new(HRESULT(0x887A_0005_u32 as i32), message)
}

/// A larp-vk error as D3D12 would answer: out of memory as `E_OUTOFMEMORY`, a lost device as
/// `DXGI_ERROR_DEVICE_REMOVED`, the rest `E_FAIL`.
pub fn vk(e: larp_vk::Error) -> Error {
    use larp_vk::vk::Result as R;
    let result = match &e {
        larp_vk::Error::Vk { result, .. } => Some(*result),
        _ => None,
    };
    let text = e.to_string();
    // (by the result: its text is the driver's description, which names no code)
    match result {
        Some(R::ERROR_OUT_OF_DEVICE_MEMORY | R::ERROR_OUT_OF_HOST_MEMORY) => out_of_memory(text),
        Some(R::ERROR_DEVICE_LOST) => removed(text),
        _ if text.contains("OUT_OF_DEVICE_MEMORY") || text.contains("OUT_OF_HOST_MEMORY") => {
            out_of_memory(text)
        }
        _ if text.contains("DEVICE_LOST") => removed(text),
        _ => fail(text),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lost_vulkan_device_is_a_removed_d3d12_one() {
        let lost = larp_vk::Error::Vk {
            what: "vkQueueSubmit2",
            result: larp_vk::vk::Result::ERROR_DEVICE_LOST,
        };
        assert_eq!(vk(lost).code(), HRESULT(0x887A_0005_u32 as i32));
        let memory = larp_vk::Error::Vk {
            what: "vkAllocateMemory",
            result: larp_vk::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
        };
        assert_ne!(vk(memory).code(), HRESULT(0x887A_0005_u32 as i32));
    }
}
