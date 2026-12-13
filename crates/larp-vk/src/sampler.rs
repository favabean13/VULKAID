//! Samplers from D3D12 sampler descriptions. A Vulkan device makes a limited number of sampler
//! objects (`maxSamplerAllocationCount`, 4000 on some), where D3D12 writes descriptions into a
//! heap as often as it likes: each description is made into a sampler once, kept by the device,
//! and the heap's slots name the same one ([`Device::sampler`]).

use ash::vk;

use crate::d3d12;
use crate::device::Device;
use crate::error::{Error, Result, vk_err};

/// `D3D12_SAMPLER_DESC`, by D3D12's values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerDesc {
    /// `D3D12_FILTER`.
    pub filter: u32,
    /// `D3D12_TEXTURE_ADDRESS_MODE` of U, V and W.
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    /// `D3D12_COMPARISON_FUNC` (comparison filters).
    pub comparison: u32,
    pub border: [f32; 4],
    pub min_lod: f32,
    pub max_lod: f32,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            filter: 0x15, // MIN_MAG_MIP_LINEAR
            address: [3; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 1,
            border: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
        }
    }
}

impl SamplerDesc {
    /// The bits that tell descriptions apart.
    pub(crate) fn key(&self) -> [u32; 14] {
        let f = |v: f32| v.to_bits();
        [
            self.filter,
            self.address[0],
            self.address[1],
            self.address[2],
            f(self.mip_lod_bias),
            self.max_anisotropy,
            self.comparison,
            f(self.border[0]),
            f(self.border[1]),
            f(self.border[2]),
            f(self.border[3]),
            f(self.min_lod),
            f(self.max_lod),
            0,
        ]
    }
}

fn address(v: u32) -> Result<vk::SamplerAddressMode> {
    use vk::SamplerAddressMode as A;
    Ok(match v {
        1 => A::REPEAT,
        2 => A::MIRRORED_REPEAT,
        3 => A::CLAMP_TO_EDGE,
        4 => A::CLAMP_TO_BORDER,
        5 => A::MIRROR_CLAMP_TO_EDGE,
        _ => return Err(Error::Other(format!("texture address mode {v}"))),
    })
}

/// A sampler's create info with the structures it chains, kept in one place so the chain's
/// pointers stay good ([`SamplerInfo::info`]).
pub(crate) struct SamplerInfo {
    info: vk::SamplerCreateInfo<'static>,
    reduction: Option<vk::SamplerReductionModeCreateInfo<'static>>,
    custom: Option<vk::SamplerCustomBorderColorCreateInfoEXT<'static>>,
    /// A custom border color's registration, for descriptors written into a heap.
    index: Option<crate::heapapi::CustomBorderColorIndex>,
}

// SAFETY: plain data; the chain's pointers are into the value itself, set by `info`.
unsafe impl Send for SamplerInfo {}
// SAFETY: as above.
unsafe impl Sync for SamplerInfo {}

impl SamplerInfo {
    /// The create info with its chain linked (the value must not move while it is used).
    /// The create info as [`SamplerInfo::info`] last linked it.
    pub(crate) fn linked(&self) -> &vk::SamplerCreateInfo<'static> {
        &self.info
    }

    pub(crate) fn info(&mut self) -> &vk::SamplerCreateInfo<'static> {
        let mut next: *const std::ffi::c_void = std::ptr::null();
        if let Some(i) = &mut self.index {
            i.p_next = next;
            next = (i as *const crate::heapapi::CustomBorderColorIndex).cast();
        }
        if let Some(c) = &mut self.custom {
            c.p_next = next;
            next = (c as *const vk::SamplerCustomBorderColorCreateInfoEXT<'_>).cast();
        }
        if let Some(r) = &mut self.reduction {
            r.p_next = next;
            next = (r as *const vk::SamplerReductionModeCreateInfo<'_>).cast();
        }
        self.info.p_next = next;
        &self.info
    }
}

impl Device {
    /// The create info of `desc`: `border` says what a custom border color may be: none (the
    /// nearest of Vulkan's three; embedded samplers), one the sampler object registers, or one
    /// registered with the device for heap descriptors.
    pub(crate) fn sampler_info(&self, desc: &SamplerDesc, border: Border) -> Result<SamplerInfo> {
        let f = desc.filter;
        let linear = |bit: u32| {
            if f >> bit & 1 != 0 {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        };
        let anisotropic = f & 0x40 != 0;
        // D3D12's reduction: standard, comparison, minimum, maximum.
        let reduction = f >> 7 & 3;
        let limits = &self.props.limits;
        let customs = self.caps.border_colors && border != Border::Standard;
        let (color, custom) = match desc.border {
            [0.0, 0.0, 0.0, 0.0] => (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, None),
            [0.0, 0.0, 0.0, 1.0] => (vk::BorderColor::FLOAT_OPAQUE_BLACK, None),
            [1.0, 1.0, 1.0, 1.0] => (vk::BorderColor::FLOAT_OPAQUE_WHITE, None),
            c if customs => (vk::BorderColor::FLOAT_CUSTOM_EXT, Some(c)),
            c => {
                // (the nearest of the three)
                let white = c[0] + c[1] + c[2] > 1.5;
                let color = match (white, c[3] > 0.5) {
                    (true, _) => vk::BorderColor::FLOAT_OPAQUE_WHITE,
                    (false, true) => vk::BorderColor::FLOAT_OPAQUE_BLACK,
                    (false, false) => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
                };
                (color, None)
            }
        };
        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(linear(2))
            .min_filter(linear(4))
            .mipmap_mode(if f & 1 != 0 {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(address(desc.address[0])?)
            .address_mode_v(address(desc.address[1])?)
            .address_mode_w(address(desc.address[2])?)
            .mip_lod_bias(
                desc.mip_lod_bias
                    .clamp(-limits.max_sampler_lod_bias, limits.max_sampler_lod_bias),
            )
            .anisotropy_enable(anisotropic)
            .max_anisotropy((desc.max_anisotropy.max(1) as f32).min(limits.max_sampler_anisotropy))
            .compare_enable(reduction == 1)
            .compare_op(d3d12::compare(desc.comparison).unwrap_or(vk::CompareOp::NEVER))
            .min_lod(desc.min_lod)
            .max_lod(desc.max_lod.max(desc.min_lod))
            .border_color(color);
        if anisotropic {
            // (anisotropic filtering is linear between texels, as D3D12's is; the mip levels
            // follow the filter's own bit: `MIN_MAG_ANISOTROPIC_MIP_POINT`)
            info = info
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR);
        }
        let custom_info = custom.map(|c| {
            vk::SamplerCustomBorderColorCreateInfoEXT::default()
                .custom_border_color(vk::ClearColorValue { float32: c })
                .format(vk::Format::UNDEFINED)
        });
        let index = match (custom, &custom_info, border) {
            (Some(c), Some(ci), Border::Registered) => {
                Some(crate::heapapi::CustomBorderColorIndex {
                    s_type: crate::heapapi::st::SAMPLER_CUSTOM_BORDER_COLOR_INDEX_CREATE_INFO,
                    p_next: std::ptr::null(),
                    index: self.border_index(c, ci)?,
                })
            }
            _ => None,
        };
        Ok(SamplerInfo {
            info,
            reduction: (reduction >= 2).then(|| {
                vk::SamplerReductionModeCreateInfo::default().reduction_mode(match reduction {
                    2 => vk::SamplerReductionMode::MIN,
                    _ => vk::SamplerReductionMode::MAX,
                })
            }),
            custom: custom_info,
            index,
        })
    }

    /// The index of custom border color `c`, registered once with the device.
    fn border_index(
        &self,
        c: [f32; 4],
        info: &vk::SamplerCustomBorderColorCreateInfoEXT<'_>,
    ) -> Result<u32> {
        let mode = self.heap_mode();
        let key = c.map(f32::to_bits);
        let mut made = mode.borders.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&i) = made.get(&key) {
            return Ok(i);
        }
        let mut index = 0;
        // SAFETY: the color's create info, an index to fill.
        let r =
            unsafe { (mode.fns.register_border)(self.raw.handle(), info, vk::FALSE, &mut index) };
        if r != vk::Result::SUCCESS {
            return Err(vk_err("vkRegisterCustomBorderColorEXT")(r));
        }
        made.insert(key, index);
        Ok(index)
    }

    /// The sampler of `desc`, made at its first ask and kept with the device.
    pub fn sampler(&self, desc: &SamplerDesc) -> Result<vk::Sampler> {
        let key = desc.key();
        let mut made = self.samplers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&s) = made.get(&key) {
            return Ok(s);
        }
        let mut info = self.sampler_info(desc, Border::Object)?;
        let sampler = unsafe { self.raw.create_sampler(info.info(), None) }
            .map_err(vk_err("vkCreateSampler"))?;
        made.insert(key, sampler);
        self.sampler_descs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(sampler, *desc);
        Ok(sampler)
    }

    /// What `f` makes of the create info of `sampler` (one of [`Device::sampler`]'s), for a
    /// descriptor written into a heap (`heap`: custom border colors registered) or a sampler
    /// embedded in a program; none for a sampler not made here.
    pub(crate) fn with_sampler_info<R>(
        &self,
        sampler: vk::Sampler,
        heap: bool,
        f: impl FnOnce(&vk::SamplerCreateInfo<'static>) -> R,
    ) -> Option<R> {
        let desc = *self
            .sampler_descs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&sampler)?;
        let border = if heap {
            Border::Registered
        } else {
            Border::Standard
        };
        match self.sampler_info(&desc, border) {
            Ok(mut info) => Some(f(info.info())),
            Err(e) => {
                tracing::warn!(error = %e, "a sampler's description");
                None
            }
        }
    }

    /// The description `sampler` was made of (one of [`Device::sampler`]'s).
    pub(crate) fn sampler_desc(&self, sampler: vk::Sampler) -> Option<SamplerDesc> {
        self.sampler_descs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&sampler)
            .copied()
    }
}

/// What a sampler's custom border color (other than Vulkan's three) may be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Border {
    /// None: the nearest of the three (a sampler embedded in a program may have no other).
    Standard,
    /// One the sampler object registers itself.
    Object,
    /// One registered with the device, for descriptors written into a heap.
    Registered,
}
