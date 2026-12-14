//! Query heaps: occlusion and timestamps.

#![allow(non_snake_case)]

use std::sync::Arc;

use crate::com::*;
use crate::device::{Device, put};
use crate::own::*;
use crate::types::*;

pub struct Heap {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) vk: larp_vk::QueryHeap,
}

impl HasCommon for Heap {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl ID3D12Device {
    pub unsafe fn CreateQueryHeap<T: Interface>(
        &self,
        pdesc: *const D3D12_QUERY_HEAP_DESC,
        result__: *mut Option<T>,
    ) -> Result<()> {
        self.0.alive()?;
        // SAFETY: the caller's description.
        let d = unsafe { pdesc.as_ref() }.ok_or_else(|| invalid("no description"))?;
        let kind = match d.Type.0 {
            // (the heap's binary occlusion queries are counted precisely too: nonzero for any)
            0 => larp_vk::QueryKind::Occlusion,
            1 | 5 => larp_vk::QueryKind::Timestamp,
            t => return Err(invalid(format!("query heap type {t}"))),
        };
        let vk = self
            .0
            .check(larp_vk::QueryHeap::new(&self.0.vk, kind, d.Count.max(1)))?;
        let heap = ID3D12QueryHeap(
            Arc::new(Heap {
                common: Common::default(),
                device: self.0.arc(),
                vk,
            })
            .into(),
        );
        // SAFETY: the caller's place.
        unsafe { put(result__, heap) }
    }
}

impl ID3D12QueryHeap {
    /// The Vulkan query pool.
    pub fn native(&self) -> &larp_vk::QueryHeap {
        &self.0.vk
    }

    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }
}
