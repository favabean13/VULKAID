//! `ID3DBlob`: bytes an object hands out (a serialized root signature, a compiled program, an
//! error's text), held at an address aligned for words (SPIR-V is read as words).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::Arc;

use crate::com::{Common, HasCommon, ID3DBlob};

pub struct Blob {
    common: Common,
    words: Vec<u64>,
    len: usize,
}

impl HasCommon for Blob {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl Blob {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `len` bytes of the words.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }
}

impl ID3DBlob {
    /// A blob of `bytes`.
    pub fn new(bytes: &[u8]) -> Self {
        let mut words = vec![0u64; bytes.len().div_ceil(8)];
        // SAFETY: the words hold at least `bytes.len()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast(), bytes.len())
        };
        Self(
            Arc::new(Blob {
                common: Common::default(),
                words,
                len: bytes.len(),
            })
            .into(),
        )
    }

    pub unsafe fn GetBufferPointer(&self) -> *mut c_void {
        self.0.words.as_ptr() as *mut c_void
    }

    pub unsafe fn GetBufferSize(&self) -> usize {
        self.0.len
    }

    pub fn bytes(&self) -> &[u8] {
        self.0.bytes()
    }
}
