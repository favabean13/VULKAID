//! Root signatures: D3D12's descriptions of them, their serialized form, and
//! `ID3D12RootSignature` over [`larp_vk::RootSignature`] (which binds them to Vulkan).

#![allow(non_snake_case)]

use std::sync::Arc;

use larp_vk::{CBV, Kind, Range, RootDesc, RootParam, StaticSampler, param_type, view_class};

use crate::com::*;
use crate::device::Device;
use crate::own::*;
use crate::types::*;

/// A serialized root signature that does not read.
fn not_root(e: larp_vk::Error) -> Error {
    invalid(e.to_string())
}

/// `n` elements at `p` (none where `p` is null).
///
/// # Safety
/// `p` points at `n` elements, or is null.
unsafe fn slice<'a, T>(p: *const T, n: u32) -> &'a [T] {
    if p.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: the caller's.
        unsafe { std::slice::from_raw_parts(p, n as usize) }
    }
}

fn static_sampler(s: &D3D12_STATIC_SAMPLER_DESC1) -> StaticSampler {
    StaticSampler {
        filter: s.Filter.0 as u32,
        address: [
            s.AddressU.0 as u32,
            s.AddressV.0 as u32,
            s.AddressW.0 as u32,
        ],
        mip_lod_bias: s.MipLODBias,
        max_anisotropy: s.MaxAnisotropy,
        comparison: s.ComparisonFunc.0 as u32,
        border: s.BorderColor.0 as u32,
        min_lod: s.MinLOD,
        max_lod: s.MaxLOD,
        reg: s.ShaderRegister,
        space: s.RegisterSpace,
        vis: s.ShaderVisibility.0 as u32,
        flags: s.Flags.0 as u32,
    }
}

fn static_sampler0(s: &D3D12_STATIC_SAMPLER_DESC) -> StaticSampler {
    StaticSampler {
        filter: s.Filter.0 as u32,
        address: [
            s.AddressU.0 as u32,
            s.AddressV.0 as u32,
            s.AddressW.0 as u32,
        ],
        mip_lod_bias: s.MipLODBias,
        max_anisotropy: s.MaxAnisotropy,
        comparison: s.ComparisonFunc.0 as u32,
        border: s.BorderColor.0 as u32,
        min_lod: s.MinLOD,
        max_lod: s.MaxLOD,
        reg: s.ShaderRegister,
        space: s.RegisterSpace,
        vis: s.ShaderVisibility.0 as u32,
        flags: 0,
    }
}

fn sampler_desc(s: &StaticSampler) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(s.filter as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
        MipLODBias: s.mip_lod_bias,
        MaxAnisotropy: s.max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
        MinLOD: s.min_lod,
        MaxLOD: s.max_lod,
        ShaderRegister: s.reg,
        RegisterSpace: s.space,
        ShaderVisibility: D3D12_SHADER_VISIBILITY(s.vis as i32),
    }
}

/// From a description of version 1.0.
///
/// # Safety
/// The description's arrays as long as it says.
pub(crate) unsafe fn desc_1_0(d: &D3D12_ROOT_SIGNATURE_DESC) -> RootDesc {
    // SAFETY: the caller's.
    let params = unsafe { slice(d.pParameters, d.NumParameters) };
    let samplers = unsafe { slice(d.pStaticSamplers, d.NumStaticSamplers) };
    let params = params
        .iter()
        .map(|p| {
            // SAFETY: the union's member the type names.
            let kind = unsafe {
                match p.ParameterType.0 {
                    0 => {
                        let t = p.Anonymous.DescriptorTable;
                        Kind::Table(
                            slice(t.pDescriptorRanges, t.NumDescriptorRanges)
                                .iter()
                                .map(|r| Range {
                                    ty: r.RangeType.0 as u32,
                                    count: r.NumDescriptors,
                                    base: r.BaseShaderRegister,
                                    space: r.RegisterSpace,
                                    flags: 0,
                                    offset: r.OffsetInDescriptorsFromTableStart,
                                })
                                .collect(),
                        )
                    }
                    1 => {
                        let c = p.Anonymous.Constants;
                        Kind::Constants {
                            reg: c.ShaderRegister,
                            space: c.RegisterSpace,
                            count: c.Num32BitValues,
                        }
                    }
                    t => {
                        let v = p.Anonymous.Descriptor;
                        Kind::View {
                            ty: view_class(t).unwrap_or(CBV),
                            reg: v.ShaderRegister,
                            space: v.RegisterSpace,
                            flags: 0,
                        }
                    }
                }
            };
            RootParam {
                kind,
                vis: p.ShaderVisibility.0 as u32,
            }
        })
        .collect();
    RootDesc {
        version: 1,
        flags: d.Flags.0 as u32,
        params,
        samplers: samplers.iter().map(static_sampler0).collect(),
    }
    .resolve()
}

/// From a description of version 1.1 (or 1.2, with `samplers1`).
///
/// # Safety
/// The description's arrays as long as it says.
unsafe fn desc_1_1(
    d: &D3D12_ROOT_SIGNATURE_DESC1,
    samplers1: Option<&[D3D12_STATIC_SAMPLER_DESC1]>,
) -> RootDesc {
    // SAFETY: the caller's.
    let params = unsafe { slice(d.pParameters, d.NumParameters) };
    let params = params
        .iter()
        .map(|p| {
            // SAFETY: the union's member the type names.
            let kind = unsafe {
                match p.ParameterType.0 {
                    0 => {
                        let t = p.Anonymous.DescriptorTable;
                        Kind::Table(
                            slice(t.pDescriptorRanges, t.NumDescriptorRanges)
                                .iter()
                                .map(|r| Range {
                                    ty: r.RangeType.0 as u32,
                                    count: r.NumDescriptors,
                                    base: r.BaseShaderRegister,
                                    space: r.RegisterSpace,
                                    flags: r.Flags.0 as u32,
                                    offset: r.OffsetInDescriptorsFromTableStart,
                                })
                                .collect(),
                        )
                    }
                    1 => {
                        let c = p.Anonymous.Constants;
                        Kind::Constants {
                            reg: c.ShaderRegister,
                            space: c.RegisterSpace,
                            count: c.Num32BitValues,
                        }
                    }
                    t => {
                        let v = p.Anonymous.Descriptor;
                        Kind::View {
                            ty: view_class(t).unwrap_or(CBV),
                            reg: v.ShaderRegister,
                            space: v.RegisterSpace,
                            flags: v.Flags.0 as u32,
                        }
                    }
                }
            };
            RootParam {
                kind,
                vis: p.ShaderVisibility.0 as u32,
            }
        })
        .collect();
    let (version, samplers) = match samplers1 {
        Some(s) => (3, s.iter().map(static_sampler).collect()),
        // SAFETY: the caller's.
        None => (
            2,
            unsafe { slice(d.pStaticSamplers, d.NumStaticSamplers) }
                .iter()
                .map(static_sampler0)
                .collect(),
        ),
    };
    RootDesc {
        version,
        flags: d.Flags.0 as u32,
        params,
        samplers,
    }
    .resolve()
}

/// From a versioned description.
///
/// # Safety
/// The description's arrays as long as it says.
pub unsafe fn from_versioned(d: &D3D12_VERSIONED_ROOT_SIGNATURE_DESC) -> Result<RootDesc> {
    // SAFETY: the union's member the version names; the arrays the caller's.
    unsafe {
        match d.Version.0 {
            1 => Ok(desc_1_0(&d.Anonymous.Desc_1_0)),
            2 => Ok(desc_1_1(&d.Anonymous.Desc_1_1, None)),
            3 => {
                let d2 = &d.Anonymous.Desc_1_2;
                let as1 = D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: d2.NumParameters,
                    pParameters: d2.pParameters,
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: d2.Flags,
                };
                Ok(desc_1_1(
                    &as1,
                    Some(slice(d2.pStaticSamplers, d2.NumStaticSamplers)),
                ))
            }
            v => Err(invalid(format!("root signature version {v}"))),
        }
    }
}

/// A serialized root signature read back as D3D12's descriptions, its arrays alive as long as it
/// is (`D3D12CreateRootSignatureDeserializer`).
pub struct Deserialized {
    pub desc: D3D12_ROOT_SIGNATURE_DESC,
    pub versioned: D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    _params: Vec<D3D12_ROOT_PARAMETER>,
    _ranges: Vec<Vec<D3D12_DESCRIPTOR_RANGE>>,
    _samplers: Vec<D3D12_STATIC_SAMPLER_DESC>,
    _params1: Vec<D3D12_ROOT_PARAMETER1>,
    _ranges1: Vec<Vec<D3D12_DESCRIPTOR_RANGE1>>,
}

/// Reads a serialized root signature back.
pub fn deserialize_root_signature(bytes: &[u8]) -> Result<Deserialized> {
    let d = RootDesc::parse(bytes).map_err(not_root)?;
    let ranges: Vec<Vec<D3D12_DESCRIPTOR_RANGE>> = d
        .params
        .iter()
        .map(|p| match &p.kind {
            Kind::Table(r) => r
                .iter()
                .map(|r| D3D12_DESCRIPTOR_RANGE {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE(r.ty as i32),
                    NumDescriptors: r.count,
                    BaseShaderRegister: r.base,
                    RegisterSpace: r.space,
                    OffsetInDescriptorsFromTableStart: r.offset,
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    let ranges1: Vec<Vec<D3D12_DESCRIPTOR_RANGE1>> = d
        .params
        .iter()
        .map(|p| match &p.kind {
            Kind::Table(r) => r
                .iter()
                .map(|r| D3D12_DESCRIPTOR_RANGE1 {
                    RangeType: D3D12_DESCRIPTOR_RANGE_TYPE(r.ty as i32),
                    NumDescriptors: r.count,
                    BaseShaderRegister: r.base,
                    RegisterSpace: r.space,
                    Flags: D3D12_DESCRIPTOR_RANGE_FLAGS(r.flags as i32),
                    OffsetInDescriptorsFromTableStart: r.offset,
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    let params: Vec<D3D12_ROOT_PARAMETER> = d
        .params
        .iter()
        .zip(&ranges)
        .map(|(p, r)| {
            let (ty, anonymous) = match p.kind {
                Kind::Table(_) => (
                    0,
                    D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: r.len() as u32,
                            pDescriptorRanges: r.as_ptr(),
                        },
                    },
                ),
                Kind::Constants { reg, space, count } => (
                    1,
                    D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: reg,
                            RegisterSpace: space,
                            Num32BitValues: count,
                        },
                    },
                ),
                Kind::View { ty, reg, space, .. } => (
                    param_type(ty),
                    D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR {
                            ShaderRegister: reg,
                            RegisterSpace: space,
                        },
                    },
                ),
            };
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE(ty as i32),
                Anonymous: anonymous,
                ShaderVisibility: D3D12_SHADER_VISIBILITY(p.vis as i32),
            }
        })
        .collect();
    let params1: Vec<D3D12_ROOT_PARAMETER1> = d
        .params
        .iter()
        .zip(&ranges1)
        .map(|(p, r)| {
            let (ty, anonymous) = match p.kind {
                Kind::Table(_) => (
                    0,
                    D3D12_ROOT_PARAMETER1_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                            NumDescriptorRanges: r.len() as u32,
                            pDescriptorRanges: r.as_ptr(),
                        },
                    },
                ),
                Kind::Constants { reg, space, count } => (
                    1,
                    D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: reg,
                            RegisterSpace: space,
                            Num32BitValues: count,
                        },
                    },
                ),
                Kind::View {
                    ty,
                    reg,
                    space,
                    flags,
                } => (
                    param_type(ty),
                    D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: reg,
                            RegisterSpace: space,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAGS(flags as i32),
                        },
                    },
                ),
            };
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE(ty as i32),
                Anonymous: anonymous,
                ShaderVisibility: D3D12_SHADER_VISIBILITY(p.vis as i32),
            }
        })
        .collect();
    let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = d.samplers.iter().map(sampler_desc).collect();
    let flags = D3D12_ROOT_SIGNATURE_FLAGS(d.flags as i32);
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: samplers.len() as u32,
        pStaticSamplers: samplers.as_ptr(),
        Flags: flags,
    };
    let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params1.len() as u32,
                pParameters: params1.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    Ok(Deserialized {
        desc,
        versioned,
        _params: params,
        _ranges: ranges,
        _samplers: samplers,
        _params1: params1,
        _ranges1: ranges1,
    })
}

// SAFETY: the descriptions point only into the arrays it owns.
unsafe impl Send for Deserialized {}
// SAFETY: as above; nothing changes them.
unsafe impl Sync for Deserialized {}

fn serialized(desc: RootDesc, ppblob: *mut Option<ID3DBlob>) -> Result<()> {
    if ppblob.is_null() {
        return Err(invalid("no place for the blob"));
    }
    let blob = ID3DBlob::new(&desc.serialize());
    // SAFETY: the caller's place.
    unsafe { *ppblob = Some(blob) };
    Ok(())
}

pub unsafe fn D3D12SerializeRootSignature(
    prootsignature: *const D3D12_ROOT_SIGNATURE_DESC,
    version: D3D_ROOT_SIGNATURE_VERSION,
    ppblob: *mut Option<ID3DBlob>,
    _pperrorblob: Option<*mut Option<ID3DBlob>>,
) -> Result<()> {
    // SAFETY: the caller's description.
    let Some(d) = (unsafe { prootsignature.as_ref() }) else {
        return Err(invalid("no description"));
    };
    if version.0 != 1 {
        return Err(invalid("D3D12SerializeRootSignature takes version 1.0"));
    }
    // SAFETY: the caller's.
    serialized(unsafe { desc_1_0(d) }, ppblob)
}

pub unsafe fn D3D12SerializeVersionedRootSignature(
    prootsignature: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    ppblob: *mut Option<ID3DBlob>,
    _pperrorblob: Option<*mut Option<ID3DBlob>>,
) -> Result<()> {
    // SAFETY: the caller's description.
    let Some(d) = (unsafe { prootsignature.as_ref() }) else {
        return Err(invalid("no description"));
    };
    // SAFETY: the caller's.
    serialized(unsafe { from_versioned(d) }?, ppblob)
}

pub struct Signature {
    common: Common,
    pub(crate) device: Arc<Device>,
    pub(crate) native: Arc<larp_vk::RootSignature>,
}

impl HasCommon for Signature {
    fn common(&self) -> &Common {
        &self.common
    }
}

impl Signature {
    fn of(device: &Arc<Device>, desc: RootDesc) -> Result<Self> {
        let native = device.check(larp_vk::RootSignature::new(&device.layouts, desc))?;
        Ok(Self {
            common: Common::default(),
            device: device.clone(),
            native: Arc::new(native),
        })
    }
}

impl ID3D12Device {
    pub unsafe fn CreateRootSignature<T: Interface>(
        &self,
        _nodemask: u32,
        blob: &[u8],
    ) -> Result<T> {
        self.0.alive()?;
        let desc = RootDesc::parse(blob).map_err(not_root)?;
        ID3D12RootSignature(Arc::new(Signature::of(&self.0.lent(), desc)?).into()).cast()
    }

    /// A root signature made from its description, and the bytes
    /// `D3D12SerializeVersionedRootSignature` gives for it: the signature is made from the
    /// description, not from the bytes read back.
    ///
    /// # Safety
    /// `desc` points at live parameters, ranges and samplers, as D3D12 asks.
    pub unsafe fn create_root_signature(
        &self,
        desc: &D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    ) -> Result<(ID3D12RootSignature, Vec<u8>)> {
        self.0.alive()?;
        // SAFETY: the caller's description.
        let desc = unsafe { from_versioned(desc) }?;
        let bytes = desc.serialize();
        let made = Signature::of(&self.0.lent(), desc)?;
        Ok((ID3D12RootSignature(Arc::new(made).into()), bytes))
    }
}

impl ID3D12RootSignature {
    /// Not D3D12's: the root signature it is.
    pub fn native(&self) -> &Arc<larp_vk::RootSignature> {
        &self.0.native
    }

    /// Not D3D12's: its root parameters, the dwords of its root constants, and the first of each
    /// parameter's constants among them.
    pub fn shape(&self) -> (usize, u32, &[u32]) {
        self.0.native.shape()
    }

    pub unsafe fn GetDevice<T: Interface>(&self, out: *mut Option<T>) -> Result<()> {
        // SAFETY: the caller's place.
        unsafe { crate::device::give_device(&self.0.device, out) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_vk::SRV;

    #[test]
    fn serialized_reads_back() {
        let ranges = [D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE(SRV as i32),
            NumDescriptors: 3,
            BaseShaderRegister: 1,
            RegisterSpace: 0,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAGS(4),
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        }];
        let params = [
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 6,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY(0),
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: 2,
                        RegisterSpace: 1,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAGS(2),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY(0),
            },
        ];
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 3,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAGS(0x400),
                },
            },
        };
        let mut blob = None;
        unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, None) }.unwrap();
        let blob = blob.unwrap();
        let read = RootDesc::parse(blob.bytes()).unwrap();
        let want = unsafe { from_versioned(&desc) }.unwrap();
        assert_eq!(read.params, want.params);
        assert_eq!(read.flags, 0x400);
        assert!(matches!(&read.params[1].kind, Kind::Table(r) if r[0].offset == 0));
        let back = deserialize_root_signature(blob.bytes()).unwrap();
        assert_eq!(back.desc.NumParameters, 3);
    }
}
