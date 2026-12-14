//! Command signatures: one argument each (a draw, an indexed draw, a dispatch or a mesh
//! dispatch), as the layer and the title use them; [`larp_vk::Indirect`] runs them.

#![allow(non_snake_case)]

use std::sync::Arc;

use crate::com::*;
use crate::device::put;
use crate::own::*;
use crate::types::*;

pub struct Signature {
    common: Common,
    pub(crate) kind: larp_vk::Indirect,
    pub(crate) stride: u32,
}

impl HasCommon for Signature {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl ID3D12CommandSignature {
    /// Not D3D12's: what it runs, and the bytes of each command's arguments.
    pub fn native(&self) -> (larp_vk::Indirect, u32) {
        (self.0.kind, self.0.stride)
    }
}

impl ID3D12Device {
    pub unsafe fn CreateCommandSignature<P1: Param<ID3D12RootSignature>, T: Interface>(
        &self,
        pdesc: *const D3D12_COMMAND_SIGNATURE_DESC,
        _prootsignature: P1,
        result__: *mut Option<T>,
    ) -> Result<()> {
        self.0.alive()?;
        // SAFETY: the caller's description.
        let d = unsafe { pdesc.as_ref() }.ok_or_else(|| invalid("no description"))?;
        if d.NumArgumentDescs != 1 || d.pArgumentDescs.is_null() {
            return Err(invalid("command signatures of one argument only"));
        }
        // SAFETY: one argument, as counted.
        let ty = unsafe { (*d.pArgumentDescs).Type.0 };
        let kind = match ty {
            0 => larp_vk::Indirect::Draw,
            1 => larp_vk::Indirect::DrawIndexed,
            2 => larp_vk::Indirect::Dispatch,
            10 => larp_vk::Indirect::Mesh,
            t => return Err(invalid(format!("indirect argument type {t}"))),
        };
        let signature = ID3D12CommandSignature(
            Arc::new(Signature {
                common: Common::default(),
                kind,
                stride: d.ByteStride.max(kind.bytes()),
            })
            .into(),
        );
        // SAFETY: the caller's place.
        unsafe { put(result__, signature) }
    }
}
