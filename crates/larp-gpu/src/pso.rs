//! Root signatures and pipelines on larp-vk, made from D3D12's descriptions.

use std::sync::{Arc, Mutex};

use crate::gpu::error as vk;
use crate::d3d12::pipeline::Native;
use crate::d3d12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    D3D12_PIPELINE_STATE_STREAM_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC, invalid,
};
use windows::core::Result;

/// A root signature.
pub(crate) type Root = Arc<larp_vk::RootSignature>;

/// A root signature from its serialized form.
pub(crate) fn root(device: &crate::gpu::Device, bytes: &[u8]) -> Result<Root> {
    let desc = larp_vk::RootDesc::parse(bytes).map_err(|e| invalid(e.to_string()))?;
    made_root(device, desc)
}

/// A root signature from its description, and its serialized form.
///
/// # Safety
/// `desc` points at live parameters, ranges and samplers, as D3D12 asks.
pub(crate) unsafe fn root_of(
    device: &crate::gpu::Device,
    desc: &D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
) -> Result<(Root, Vec<u8>)> {
    // SAFETY: the caller's.
    let desc = unsafe { crate::d3d12::root::from_versioned(desc) }?;
    let bytes = desc.serialize();
    Ok((made_root(device, desc)?, bytes))
}

/// A root signature from a description of version 1.0.
///
/// # Safety
/// `desc` points at live parameters, ranges and samplers, as D3D12 asks.
pub(crate) unsafe fn root_from(
    device: &crate::gpu::Device,
    desc: &crate::d3d12::D3D12_ROOT_SIGNATURE_DESC,
) -> Result<Root> {
    // SAFETY: the caller's.
    made_root(device, unsafe { crate::d3d12::root::desc_1_0(desc) })
}

fn made_root(device: &crate::gpu::Device, desc: larp_vk::RootDesc) -> Result<Root> {
    let lanes = device.lanes();
    lanes.alive().map_err(vk)?;
    let made = lanes.check(larp_vk::RootSignature::new(device.heap_layouts(), desc));
    Ok(Arc::new(made.map_err(vk)?))
}

/// A pipeline: its Vulkan pipeline, where its root arguments go, and its name.
#[derive(Clone)]
pub(crate) struct Pso(Arc<State>);

pub(crate) struct State {
    native: Native,
    device: Arc<larp_vk::Device>,
    name: Mutex<String>,
}

impl PartialEq for Pso {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Pso {
    fn of(device: &crate::gpu::Device, native: Result<Native>) -> Result<Self> {
        Ok(Self(Arc::new(State {
            native: native?,
            device: device.vk().clone(),
            name: Mutex::new(String::new()),
        })))
    }

    /// A compute pipeline of `root` (the description's `pRootSignature` is not read).
    ///
    /// # Safety
    /// The description's program alive.
    pub(crate) unsafe fn compute(
        device: &crate::gpu::Device,
        root: &Root,
        d: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    ) -> Result<Self> {
        // SAFETY: the caller's.
        Self::of(device, unsafe {
            crate::d3d12::pipeline::native_compute(device.lanes(), root, d)
        })
    }

    /// The layer's compute program `name` (`larp_spirv`'s) on `root`.
    pub(crate) fn program(device: &crate::gpu::Device, root: &Root, name: &str) -> Result<Self> {
        let words =
            larp_spirv::module(name).ok_or_else(|| invalid(format!("no program {name}")))?;
        let d = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            CS: crate::d3d12::D3D12_SHADER_BYTECODE {
                pShaderBytecode: words.as_ptr().cast(),
                BytecodeLength: words.len() * 4,
            },
            ..Default::default()
        };
        // SAFETY: the words live for the process.
        unsafe { Self::compute(device, root, &d) }
    }

    /// A graphics pipeline of `root` (the description's `pRootSignature` is not read).
    ///
    /// # Safety
    /// The description's pointers alive.
    pub(crate) unsafe fn graphics(
        device: &crate::gpu::Device,
        root: &Root,
        d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    ) -> Result<Self> {
        // SAFETY: the caller's.
        Self::of(device, unsafe {
            crate::d3d12::pipeline::native_graphics(device.lanes(), root, d)
        })
    }

    /// A pipeline of a stream with no root signature subobject, of `root`.
    ///
    /// # Safety
    /// The stream's bytes and the pointers in them alive.
    pub(crate) unsafe fn stream(
        device: &crate::gpu::Device,
        root: &Root,
        d: &D3D12_PIPELINE_STATE_STREAM_DESC,
    ) -> Result<Self> {
        // SAFETY: the caller's.
        Self::of(device, unsafe {
            crate::d3d12::pipeline::native_stream(device.lanes(), root, d)
        })
    }

    /// The Vulkan pipeline, where its root arguments go, and whether it computes.
    pub(crate) fn native(&self) -> (&larp_vk::Pipeline, &Arc<larp_vk::RootMap>, bool) {
        let n = &self.0.native;
        (&n.vk, &n.layout.map, n.compute)
    }

    pub(crate) fn name(&self) -> String {
        self.0
            .name
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Names it, for the breadcrumbs and the debug tools.
    pub(crate) fn set_name(&self, name: &str) {
        self.0.device.name_pipeline(self.0.native.vk.raw, name);
        *self.0.name.lock().unwrap_or_else(|e| e.into_inner()) = name.to_owned();
    }

    /// Its address, which tells it apart while it lives.
    pub(crate) fn as_raw(&self) -> *const State {
        Arc::as_ptr(&self.0)
    }
}
