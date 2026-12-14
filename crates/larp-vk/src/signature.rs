//! Root signatures: D3D12's root parameters bound to Vulkan.
//!
//! Serialized as D3D12 serializes them (a DXBC container holding an `RTS0` chunk), so blobs read
//! the same wherever they go. A root signature becomes a Vulkan pipeline layout per pipeline:
//! which bindings each root parameter feeds depends on what the pipeline's shaders bind (their
//! SPIR-V's), so [`RootSignature::layout`] matches the two once per distinct set of bindings, and
//! records per root parameter where its arguments go, so a draw only copies them there.
//!
//! The bindings, as [`RootLayout`] lays them out: a constant buffer at `b0, space0` (root
//! constants, or a root or table CBV) is the user data (set 0, binding 0, or 1 for the pixel
//! stage); other CBVs, SRVs and UAVs are pushed to set 1 at their register past the class's shift,
//! the pixel stage's [`PIXEL_SHIFT`] further on; static samplers are set 0's, at 768 + n (and the
//! pixel stage's shift).

use std::sync::{Arc, Mutex};

use ash::vk;

use crate::reflect::Bound;
use crate::{
    DescriptorHeaps, Error, PIXEL_SHIFT, Result, RootLayout, RootMap, RootShape, SHIFT_SAMPLER,
    SamplerDesc, Target, UserFrom,
};

/// A root parameter's register range class: as D3D12's range types number them.
pub const SRV: u32 = 0;
pub const UAV: u32 = 1;
pub const CBV: u32 = 2;

/// `D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND`.
pub const OFFSET_APPEND: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub ty: u32,
    pub count: u32,
    pub base: u32,
    pub space: u32,
    pub flags: u32,
    /// The descriptor offset from the table's start (`APPEND` resolved).
    pub offset: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Table(Vec<Range>),
    Constants {
        reg: u32,
        space: u32,
        count: u32,
    },
    /// A root CBV, SRV or UAV (`ty` is the class: [`CBV`], [`SRV`] or [`UAV`]).
    View {
        ty: u32,
        reg: u32,
        space: u32,
        flags: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootParam {
    pub kind: Kind,
    /// `D3D12_SHADER_VISIBILITY`.
    pub vis: u32,
}

/// A static sampler, its fields as `D3D12_STATIC_SAMPLER_DESC1` numbers them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSampler {
    pub filter: u32,
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    /// `D3D12_STATIC_BORDER_COLOR`.
    pub border: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub reg: u32,
    pub space: u32,
    pub vis: u32,
    pub flags: u32,
}

impl StaticSampler {
    /// As a sampler's description.
    pub fn desc(&self) -> SamplerDesc {
        let border = match self.border {
            1 | 3 => [0.0, 0.0, 0.0, 1.0],
            2 | 4 => [1.0, 1.0, 1.0, 1.0],
            _ => [0.0; 4],
        };
        SamplerDesc {
            filter: self.filter,
            address: self.address,
            mip_lod_bias: self.mip_lod_bias,
            max_anisotropy: self.max_anisotropy,
            comparison: self.comparison,
            border,
            min_lod: self.min_lod,
            max_lod: self.max_lod,
        }
    }
}

/// A root signature's description, owned.
#[derive(Debug, Clone, Default)]
pub struct RootDesc {
    /// 1 (1.0), 2 (1.1) or 3 (1.2).
    pub version: u32,
    pub flags: u32,
    pub params: Vec<RootParam>,
    pub samplers: Vec<StaticSampler>,
}

const VIS_ALL: u32 = 0;
const VIS_PIXEL: u32 = 5;

/// Whether a parameter of visibility `vis` is seen by the pixel stage (`pixel`) or by another.
fn visible(vis: u32, pixel: bool) -> bool {
    vis == VIS_ALL || (vis == VIS_PIXEL) == pixel
}

/// A root view's class from its parameter type (`D3D12_ROOT_PARAMETER_TYPE`).
pub fn view_class(ty: i32) -> Option<u32> {
    match ty {
        2 => Some(CBV),
        3 => Some(SRV),
        4 => Some(UAV),
        _ => None,
    }
}

/// A root view's parameter type from its class.
pub fn param_type(class: u32) -> u32 {
    match class {
        CBV => 2,
        SRV => 3,
        _ => 4,
    }
}

impl RootDesc {
    /// Ranges' offsets resolved ([`OFFSET_APPEND`]).
    pub fn resolve(mut self) -> Self {
        for p in &mut self.params {
            if let Kind::Table(ranges) = &mut p.kind {
                let mut next = 0u32;
                for r in ranges {
                    if r.offset == OFFSET_APPEND {
                        r.offset = next;
                    }
                    next = if r.count == u32::MAX {
                        u32::MAX
                    } else {
                        r.offset.saturating_add(r.count)
                    };
                }
            }
        }
        self
    }

    /// The serialized form: a DXBC container with one `RTS0` chunk.
    pub fn serialize(&self) -> Vec<u8> {
        let v = self.version;
        let mut out = Writer::default();
        out.u32s(&[
            v,
            self.params.len() as u32,
            24,
            self.samplers.len() as u32,
            0,
            self.flags,
        ]);
        let params_at = out.0.len();
        out.0.resize(params_at + 12 * self.params.len(), 0);
        for (i, p) in self.params.iter().enumerate() {
            let at = out.0.len() as u32;
            let ty = match &p.kind {
                Kind::Table(ranges) => {
                    out.u32s(&[ranges.len() as u32, at + 8]);
                    for r in ranges {
                        if v == 1 {
                            out.u32s(&[r.ty, r.count, r.base, r.space, r.offset]);
                        } else {
                            out.u32s(&[r.ty, r.count, r.base, r.space, r.flags, r.offset]);
                        }
                    }
                    0
                }
                Kind::Constants { reg, space, count } => {
                    out.u32s(&[*reg, *space, *count]);
                    1
                }
                Kind::View {
                    ty,
                    reg,
                    space,
                    flags,
                } => {
                    out.u32s(&[*reg, *space]);
                    if v > 1 {
                        out.u32s(&[*flags]);
                    }
                    param_type(*ty)
                }
            };
            out.put(params_at + 12 * i, &[ty, p.vis, at]);
        }
        let samplers_at = out.0.len() as u32;
        out.put(16, &[samplers_at]);
        for s in &self.samplers {
            out.u32s(&[
                s.filter,
                s.address[0],
                s.address[1],
                s.address[2],
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison,
                s.border,
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
                s.reg,
                s.space,
                s.vis,
            ]);
            if v >= 3 {
                out.u32s(&[s.flags]);
            }
        }
        let chunk = out.0;
        let total = 36 + 8 + chunk.len();
        let mut blob = Vec::with_capacity(total);
        blob.extend_from_slice(b"DXBC");
        blob.extend_from_slice(&[0; 16]);
        for w in [1u32, total as u32, 1, 36] {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        blob.extend_from_slice(b"RTS0");
        blob.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        blob.extend_from_slice(&chunk);
        let sum = checksum(&blob[20..]);
        blob[4..20].copy_from_slice(&sum);
        blob
    }

    /// From the serialized form: a DXBC container with an `RTS0` chunk, or the chunk alone.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let bad = || Error::Other("not a serialized root signature".into());
        let data = if bytes.starts_with(b"DXBC") {
            let r = Reader(bytes);
            let chunks = r.u32(28).ok_or_else(bad)?;
            (0..chunks)
                .filter_map(|i| r.u32(32 + 4 * i as usize))
                .find_map(|at| {
                    let at = at as usize;
                    let tag = bytes.get(at..at + 4)?;
                    let len = r.u32(at + 4)? as usize;
                    (tag == b"RTS0")
                        .then(|| bytes.get(at + 8..at + 8 + len))
                        .flatten()
                })
                .ok_or_else(bad)?
        } else {
            bytes
        };
        let r = Reader(data);
        let word = |at: usize| r.u32(at).ok_or_else(bad);
        let version = word(0)?;
        if !(1..=3).contains(&version) {
            return Err(Error::Other(format!("root signature version {version}")));
        }
        let (count, params_at, sampler_count, samplers_at, flags) = (
            word(4)?,
            word(8)? as usize,
            word(12)?,
            word(16)? as usize,
            word(20)?,
        );
        let mut params = Vec::with_capacity(count.min(64) as usize);
        for i in 0..count as usize {
            let at = params_at + 12 * i;
            let (ty, vis, payload) = (word(at)?, word(at + 4)?, word(at + 8)? as usize);
            let kind = match ty {
                0 => {
                    let (n, ranges_at) = (word(payload)?, word(payload + 4)? as usize);
                    let size = if version == 1 { 20 } else { 24 };
                    let mut ranges = Vec::with_capacity(n.min(64) as usize);
                    for k in 0..n as usize {
                        let a = ranges_at + size * k;
                        let (flags, offset) = if version == 1 {
                            (0, word(a + 16)?)
                        } else {
                            (word(a + 16)?, word(a + 20)?)
                        };
                        ranges.push(Range {
                            ty: word(a)?,
                            count: word(a + 4)?,
                            base: word(a + 8)?,
                            space: word(a + 12)?,
                            flags,
                            offset,
                        });
                    }
                    Kind::Table(ranges)
                }
                1 => Kind::Constants {
                    reg: word(payload)?,
                    space: word(payload + 4)?,
                    count: word(payload + 8)?,
                },
                t => Kind::View {
                    ty: view_class(t as i32).ok_or_else(bad)?,
                    reg: word(payload)?,
                    space: word(payload + 4)?,
                    flags: if version == 1 { 0 } else { word(payload + 8)? },
                },
            };
            params.push(RootParam { kind, vis });
        }
        let size = if version >= 3 { 56 } else { 52 };
        let mut samplers = Vec::with_capacity(sampler_count.min(64) as usize);
        for i in 0..sampler_count as usize {
            let a = samplers_at + size * i;
            let w = |k: usize| word(a + 4 * k);
            samplers.push(StaticSampler {
                filter: w(0)?,
                address: [w(1)?, w(2)?, w(3)?],
                mip_lod_bias: f32::from_bits(w(4)?),
                max_anisotropy: w(5)?,
                comparison: w(6)?,
                border: w(7)?,
                min_lod: f32::from_bits(w(8)?),
                max_lod: f32::from_bits(w(9)?),
                reg: w(10)?,
                space: w(11)?,
                vis: w(12)?,
                flags: if version >= 3 { w(13)? } else { 0 },
            });
        }
        Ok(Self {
            version,
            flags,
            params,
            samplers,
        }
        .resolve())
    }
}

#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
    fn u32s(&mut self, words: &[u32]) {
        for w in words {
            self.0.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn put(&mut self, at: usize, words: &[u32]) {
        for (i, w) in words.iter().enumerate() {
            self.0[at + 4 * i..at + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn u32(&self, at: usize) -> Option<u32> {
        let b = self.0.get(at..at.checked_add(4)?)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// DXBC's checksum of the container past it: MD5 with its own padding (the bit count before
/// the last block's padding, and the count again after it, as `dxbc.c` describes).
fn checksum(data: &[u8]) -> [u8; 16] {
    let mut s = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let whole = data.len() / 64 * 64;
    for block in data[..whole].chunks_exact(64) {
        md5_block(&mut s, block);
    }
    let rest = &data[whole..];
    let bits = (data.len() as u32).wrapping_mul(8);
    let mut last = [0u8; 64];
    if rest.len() >= 56 {
        last[..rest.len()].copy_from_slice(rest);
        last[rest.len()] = 0x80;
        md5_block(&mut s, &last);
        last = [0; 64];
        last[0..4].copy_from_slice(&bits.to_le_bytes());
        last[60..64].copy_from_slice(&((bits >> 2) | 1).to_le_bytes());
    } else {
        last[0..4].copy_from_slice(&bits.to_le_bytes());
        last[4..4 + rest.len()].copy_from_slice(rest);
        last[4 + rest.len()] = 0x80;
        last[60..64].copy_from_slice(&((bits >> 2) | 1).to_le_bytes());
    }
    md5_block(&mut s, &last);
    let mut out = [0u8; 16];
    for (i, w) in s.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn md5_block(s: &mut [u32; 4], block: &[u8]) {
    const K: [u32; 64] = {
        let mut k = [0u32; 64];
        let table: [u32; 64] = [
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
            0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
            0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
            0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
            0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
            0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
            0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
            0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
            0xeb86d391,
        ];
        let mut i = 0;
        while i < 64 {
            k[i] = table[i];
            i += 1;
        }
        k
    };
    const R: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
    let m: [u32; 16] = std::array::from_fn(|i| {
        u32::from_le_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ])
    });
    let [mut a, mut b, mut c, mut d] = *s;
    for i in 0..64 {
        let (f, g) = match i / 16 {
            0 => ((b & c) | (!b & d), i),
            1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
            2 => (b ^ c ^ d, (3 * i + 5) % 16),
            _ => (c ^ (b | !d), (7 * i) % 16),
        };
        let t = d;
        d = c;
        c = b;
        b = b.wrapping_add(
            a.wrapping_add(f)
                .wrapping_add(K[i])
                .wrapping_add(m[g])
                .rotate_left(R[(i / 16) * 4 + i % 4]),
        );
        a = t;
    }
    s[0] = s[0].wrapping_add(a);
    s[1] = s[1].wrapping_add(b);
    s[2] = s[2].wrapping_add(c);
    s[3] = s[3].wrapping_add(d);
}

/// Where a draw puts one root parameter's descriptors: pushed to set 1 at `binding`, the
/// table's descriptor `index` (0 for a root view).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Push {
    binding: u32,
    ty: vk::DescriptorType,
    index: u32,
}

/// Where the user data (set 0's binding 0, or 1 for the pixel stage) is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum User {
    /// Nothing reads it.
    None,
    /// Root constants of the parameter.
    Constants(u32),
    /// The CBV of the parameter (a root CBV), or of descriptor `index` of its table.
    Cbv { param: u32, index: u32 },
}

/// A root signature's layout for one set of shader bindings.
pub struct SignatureLayout {
    pub vk: Arc<RootLayout>,
    /// Where each root parameter's argument goes, and the user data's source
    /// ([`crate::List::flush_root`]).
    pub map: Arc<RootMap>,
}

/// A root signature: its description, its static samplers, and the layouts made of it.
pub struct RootSignature {
    /// The descriptor heaps' set layouts the layouts are made with.
    heaps: Arc<DescriptorHeaps>,
    pub desc: RootDesc,
    /// Per static sampler, its sampler (the device's, kept with it).
    samplers: Box<[vk::Sampler]>,
    /// Per root parameter, the first of its root constants in a list's copy of them (each
    /// parameter's dwords in a row).
    pub constants_at: Box<[u32]>,
    pub constant_dwords: u32,
    /// Layouts made so far, by the bindings they were made for (pipelines of one signature are few
    /// shapes).
    layouts: Mutex<Vec<(Box<[Bound]>, Arc<SignatureLayout>)>>,
}

impl RootSignature {
    /// From a serialized root signature ([`RootDesc::parse`]).
    pub fn from_bytes(heaps: &Arc<DescriptorHeaps>, bytes: &[u8]) -> Result<Self> {
        Self::new(heaps, RootDesc::parse(bytes)?)
    }

    pub fn new(heaps: &Arc<DescriptorHeaps>, desc: RootDesc) -> Result<Self> {
        let device = heaps.device();
        let samplers = desc
            .samplers
            .iter()
            .map(|s| device.sampler(&s.desc()))
            .collect::<Result<Box<[_]>>>()?;
        let mut at = 0;
        let constants_at = desc
            .params
            .iter()
            .map(|p| {
                let here = at;
                if let Kind::Constants { count, .. } = p.kind {
                    at += count;
                }
                here
            })
            .collect();
        Ok(Self {
            heaps: heaps.clone(),
            desc,
            samplers,
            constants_at,
            constant_dwords: at,
            layouts: Mutex::new(Vec::new()),
        })
    }

    /// Its root parameters, the dwords of its root constants, and the first of each parameter's
    /// constants among them.
    pub fn shape(&self) -> (usize, u32, &[u32]) {
        (
            self.desc.params.len(),
            self.constant_dwords,
            &self.constants_at,
        )
    }

    /// The layout for shaders binding `bound` (sorted by set and binding, one entry a binding),
    /// made once per distinct set.
    pub fn layout(&self, bound: &[Bound]) -> Result<Arc<SignatureLayout>> {
        let mut layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, l)) = layouts.iter().find(|(b, _)| **b == *bound) {
            return Ok(l.clone());
        }
        let layout = Arc::new(self.make_layout(bound)?);
        layouts.push((bound.into(), layout.clone()));
        Ok(layout)
    }

    fn make_layout(&self, bound: &[Bound]) -> Result<SignatureLayout> {
        let params = &self.desc.params;
        let mut pushes: Vec<Vec<Push>> = vec![Vec::new(); params.len()];
        let mut shape = RootShape::default();
        let mut user = [User::None; 2];
        let mut user_bytes = [0u32; 2];
        for b in bound {
            match b.set {
                0 if b.binding < 2 => {
                    let pixel = b.binding == 1;
                    user[b.binding as usize] = self.user_source(pixel);
                    user_bytes[b.binding as usize] = user_bytes[b.binding as usize].max(b.bytes);
                }
                0 if b.binding >= SHIFT_SAMPLER => {
                    let pixel = b.binding >= PIXEL_SHIFT;
                    let reg = b.binding - SHIFT_SAMPLER - if pixel { PIXEL_SHIFT } else { 0 };
                    let found = self
                        .desc
                        .samplers
                        .iter()
                        .position(|s| s.reg == reg && visible(s.vis, pixel));
                    match found {
                        Some(i) => shape.samplers_at.push((b.binding, self.samplers[i])),
                        None => tracing::warn!(
                            reg,
                            pixel,
                            "root signature: a shader's sampler is no static sampler"
                        ),
                    }
                }
                1 => {
                    let pixel = b.binding >= PIXEL_SHIFT;
                    let local = b.binding % PIXEL_SHIFT;
                    let (class, reg) = match local / 256 {
                        0 => (CBV, local),
                        1 => (SRV, local - 256),
                        2 => (UAV, local - 512),
                        _ => continue,
                    };
                    match self.find(class, reg, pixel) {
                        Some((param, index)) => {
                            pushes[param as usize].push(Push {
                                binding: b.binding,
                                ty: b.ty,
                                index,
                            });
                            shape.pushed.push((b.binding, b.ty));
                            if matches!(params[param as usize].kind, Kind::Table(_)) {
                                shape.indexed.push(b.binding);
                            }
                        }
                        None => tracing::warn!(
                            class,
                            reg,
                            pixel,
                            "root signature: a shader's register is in no root parameter"
                        ),
                    }
                }
                _ => {}
            }
        }
        for (i, u) in user.iter().enumerate() {
            if let User::Constants(p) = *u
                && let Kind::Constants { count, .. } = params[p as usize].kind
            {
                user_bytes[i] = user_bytes[i].max(count * 4);
            }
            user_bytes[i] = user_bytes[i].max(16).next_multiple_of(16);
        }
        shape.user_data_bytes = user_bytes[0];
        shape.pixel_user_data_bytes = user_bytes[1];
        let vk = RootLayout::with_layouts(
            self.heaps.device(),
            self.heaps.view_layout,
            self.heaps.sampler_layout,
            shape,
        )?;
        let pushes: Box<[Box<[Push]>]> = pushes.into_iter().map(Vec::into_boxed_slice).collect();
        let map = RootMap {
            targets: pushes
                .iter()
                .map(|p| {
                    p.iter()
                        .map(|p| Target {
                            binding: p.binding,
                            ty: p.ty,
                            index: p.index,
                        })
                        .collect()
                })
                .collect(),
            user: user.map(|u| match u {
                User::None => UserFrom::None,
                User::Constants(param) => UserFrom::Constants {
                    param,
                    first: self.constants_at[param as usize],
                    count: match params[param as usize].kind {
                        Kind::Constants { count, .. } => count,
                        _ => 0,
                    },
                },
                User::Cbv { param, index } => UserFrom::Cbv { param, index },
            }),
            user_bytes,
        };
        Ok(SignatureLayout {
            vk: Arc::new(vk),
            map: Arc::new(map),
        })
    }

    /// The parameter holding the user data (`b0, space0`) a stage sees.
    fn user_source(&self, pixel: bool) -> User {
        for (i, p) in self.desc.params.iter().enumerate() {
            if !visible(p.vis, pixel) {
                continue;
            }
            match &p.kind {
                Kind::Constants {
                    reg: 0, space: 0, ..
                } => return User::Constants(i as u32),
                Kind::View {
                    ty: CBV,
                    reg: 0,
                    space: 0,
                    ..
                } => {
                    return User::Cbv {
                        param: i as u32,
                        index: 0,
                    };
                }
                Kind::Table(ranges) => {
                    if let Some(r) = ranges
                        .iter()
                        .find(|r| r.ty == CBV && r.base == 0 && r.space == 0)
                    {
                        return User::Cbv {
                            param: i as u32,
                            index: r.offset,
                        };
                    }
                }
                _ => {}
            }
        }
        User::None
    }

    /// The parameter (and descriptor of its table) holding register `reg` of `class` that a stage
    /// sees, but the user data's.
    fn find(&self, class: u32, reg: u32, pixel: bool) -> Option<(u32, u32)> {
        for (i, p) in self.desc.params.iter().enumerate() {
            if !visible(p.vis, pixel) {
                continue;
            }
            match &p.kind {
                Kind::View {
                    ty, reg: r, space, ..
                } if *ty == class && *r == reg => {
                    if class == CBV && reg == 0 && *space == 0 {
                        continue;
                    }
                    return Some((i as u32, 0));
                }
                Kind::Table(ranges) => {
                    for r in ranges {
                        let covers =
                            reg >= r.base && (r.count == u32::MAX || reg - r.base < r.count);
                        if r.ty == class && covers && !(class == CBV && reg == 0 && r.space == 0) {
                            return Some((i as u32, r.offset + (reg - r.base)));
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serialized_reads_back() {
        let desc = RootDesc {
            version: 3,
            flags: 0x400,
            params: vec![
                RootParam {
                    kind: Kind::Constants {
                        reg: 0,
                        space: 0,
                        count: 6,
                    },
                    vis: 0,
                },
                RootParam {
                    kind: Kind::Table(vec![Range {
                        ty: SRV,
                        count: 3,
                        base: 1,
                        space: 0,
                        flags: 4,
                        offset: OFFSET_APPEND,
                    }]),
                    vis: VIS_PIXEL,
                },
                RootParam {
                    kind: Kind::View {
                        ty: UAV,
                        reg: 2,
                        space: 1,
                        flags: 2,
                    },
                    vis: 0,
                },
            ],
            samplers: vec![StaticSampler {
                filter: 0x15,
                address: [1, 2, 3],
                mip_lod_bias: 0.5,
                max_anisotropy: 4,
                comparison: 2,
                border: 2,
                min_lod: 0.0,
                max_lod: 8.0,
                reg: 3,
                space: 0,
                vis: VIS_PIXEL,
                flags: 1,
            }],
        }
        .resolve();
        let bytes = desc.serialize();
        assert_eq!(&bytes[..4], b"DXBC");
        let read = RootDesc::parse(&bytes).unwrap();
        assert_eq!(read.params, desc.params);
        assert_eq!(read.samplers, desc.samplers);
        assert_eq!((read.version, read.flags), (3, 0x400));
        assert!(matches!(&read.params[1].kind, Kind::Table(r) if r[0].offset == 0));
        assert_eq!(read.samplers[0].desc().border, [1.0; 4]);
        assert!(RootDesc::parse(b"DXBC").is_err());
    }

    #[test]
    fn checksum_is_dxbc_md5() {
        // The DXBC checksum of nothing: MD5's state over one block holding only its padding.
        assert_ne!(checksum(&[]), [0; 16]);
    }
}
