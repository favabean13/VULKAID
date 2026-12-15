//! Image views: what D3D12's shader-resource, unordered-access, render-target and depth-stencil
//! view descriptions make. A view does not keep its image: as in D3D12, the image must outlive
//! the uses of its views.

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};
use crate::format::ViewFormat;
use crate::memory::{ImageDesc, Texture};

/// What a view is for: the usage its format must support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewUse {
    /// A shader-resource view.
    Sampled,
    /// An unordered-access view.
    Storage,
    /// A render-target view.
    Target,
    /// A depth-stencil view.
    Depth,
}

/// The part of an image a view sees, and as what.
#[derive(Debug, Clone, Copy)]
pub struct ViewDesc {
    pub format: ViewFormat,
    pub dim: vk::ImageViewType,
    /// First mip level and how many.
    pub mips: (u32, u32),
    /// First array layer and how many (of a 3D image's render-target view: depth slices).
    pub layers: (u32, u32),
    /// The least level of detail sampled, in the image's levels (D3D12's
    /// `ResourceMinLODClamp`); none at or below the first mip level.
    pub min_lod: f32,
}

pub struct ImageView {
    device: Arc<Device>,
    pub raw: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    /// The size of the view's first mip level.
    pub extent: vk::Extent2D,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub mip: u32,
    /// How many mip levels it sees from `mip`.
    pub mip_count: u32,
    pub base_layer: u32,
    /// What the view was made of, for descriptors written from its description
    /// ([`ImageView::create_info`]).
    view_type: vk::ImageViewType,
    swizzle: vk::ComponentMapping,
    min_lod: f32,
}

/// A texture view as a title describes it: the format as DXGI numbers it (0: the image's own),
/// the view type, first mip and layer and how many of each (`u32::MAX`: to the end), D3D12's
/// component mapping (3 bits a component), and what for. [`TexView::resolve`] makes it a
/// [`ViewDesc`] of an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexView {
    pub format: u32,
    pub dim: vk::ImageViewType,
    pub mips: (u32, u32),
    pub layers: (u32, u32),
    pub mapping: u32,
    pub used: ViewUse,
    /// The least level of detail sampled (an `f32`'s bits; 0: none), in the
    /// image's levels: D3D12's `ResourceMinLODClamp` (sampled views only).
    pub min_lod: u32,
}

/// The identity component mapping, D3D12's `D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING`.
pub const IDENTITY_MAPPING: u32 = 0x1688;

impl TexView {
    /// The view of `texture` this describes: its format (a depth format's depth aspect unless a
    /// depth-stencil view; a format the image does not cast to: the image's own), its mapping
    /// over the format's own swizzle (sampled views only), and counts to the end made counts.
    pub fn resolve(&self, texture: &dyn Texture) -> ViewDesc {
        let d = texture.desc();
        let image_format = d.format;
        let own = || crate::format::ViewFormat {
            format: image_format,
            aspect: if crate::format::is_depth(image_format) {
                if self.used == ViewUse::Depth {
                    texture.aspects()
                } else {
                    vk::ImageAspectFlags::DEPTH
                }
            } else {
                vk::ImageAspectFlags::COLOR
            },
            swizzle: vk::ComponentMapping::default(),
        };
        let mut format = if self.format == 0 {
            own()
        } else {
            crate::format::view(self.format, image_format).unwrap_or_else(own)
        };
        format.swizzle = if self.used == ViewUse::Sampled {
            swizzle(self.mapping, format.swizzle)
        } else {
            vk::ComponentMapping::default()
        };
        let three_d = d.dim == vk::ImageType::TYPE_3D;
        let mips_all = d.mips.max(1);
        let layers_all = if three_d {
            if self.used == ViewUse::Target {
                (d.depth_or_layers >> self.mips.0).max(1)
            } else {
                1
            }
        } else {
            d.depth_or_layers.max(1)
        };
        let to_end = |(first, n): (u32, u32), all: u32| {
            (
                first,
                if n == u32::MAX {
                    all.saturating_sub(first)
                } else {
                    n
                },
            )
        };
        let mips = to_end(self.mips, mips_all);
        // (at most the view's last level, as Vulkan asks; none at its first)
        let min_lod = f32::from_bits(self.min_lod);
        let min_lod = if self.used == ViewUse::Sampled && min_lod > mips.0 as f32 {
            min_lod.min((mips.0 + mips.1.max(1) - 1) as f32)
        } else {
            0.0
        };
        ViewDesc {
            format,
            dim: self.dim,
            mips,
            layers: to_end(self.layers, layers_all),
            min_lod,
        }
    }
}

/// D3D12's component mapping (3 bits a component: a channel 0 to 3, or 4 for zero, 5 for one)
/// over a view format's own swizzle.
fn swizzle(mapping: u32, own: vk::ComponentMapping) -> vk::ComponentMapping {
    use vk::ComponentSwizzle as S;
    let base = [(own.r, S::R), (own.g, S::G), (own.b, S::B), (own.a, S::A)]
        .map(|(s, id)| if s == S::IDENTITY { id } else { s });
    let pick = |k: u32| match (mapping >> (3 * k)) & 7 {
        c @ 0..=3 => base[c as usize],
        4 => S::ZERO,
        _ => S::ONE,
    };
    vk::ComponentMapping {
        r: pick(0),
        g: pick(1),
        b: pick(2),
        a: pick(3),
    }
}

/// The create info of a view of `image` as `desc` says, checked against the image (without
/// its usage): what a view is made from, and what a descriptor heap's image descriptor is
/// written from without one.
pub(crate) fn view_info(
    image: &dyn Texture,
    desc: &ViewDesc,
) -> Result<vk::ImageViewCreateInfo<'static>> {
    check(image, desc)?;
    Ok(info_of(image.image(), desc))
}

/// Whether `desc` fits `image`'s levels and layers.
pub(crate) fn check(image: &dyn Texture, desc: &ViewDesc) -> Result<()> {
    let d = image.desc();
    let (mip, mips) = desc.mips;
    let (base_layer, layers) = desc.layers;
    let all_layers = if d.dim == vk::ImageType::TYPE_3D {
        (d.depth_or_layers >> mip).max(1)
    } else {
        d.depth_or_layers.max(1)
    };
    if mip + mips > d.mips.max(1) || base_layer + layers > all_layers || mips == 0 {
        return Err(Error::Other(format!(
            "a view of mips {mip}+{mips}, layers {base_layer}+{layers} of an image of {} \
             mips and {all_layers} layers",
            d.mips
        )));
    }
    Ok(())
}

/// Whether `desc`'s view type is one an image of `d` may be viewed as, with the layers that
/// type takes: a 1D, 2D or 3D view of one layer, cubes of six square layers each.
pub(crate) fn check_type(d: &ImageDesc, desc: &ViewDesc) -> Result<()> {
    use vk::{ImageType as I, ImageViewType as V};
    let layers = desc.layers.1;
    let fits = match (d.dim, desc.dim) {
        (I::TYPE_1D, V::TYPE_1D) | (I::TYPE_2D, V::TYPE_2D) | (I::TYPE_3D, V::TYPE_3D) => {
            layers == 1
        }
        (I::TYPE_1D, V::TYPE_1D_ARRAY) | (I::TYPE_2D, V::TYPE_2D_ARRAY) => layers > 0,
        (I::TYPE_2D, V::CUBE) => d.cube_compatible() && layers == 6,
        (I::TYPE_2D, V::CUBE_ARRAY) => {
            d.cube_compatible() && layers > 0 && layers.is_multiple_of(6)
        }
        // (slices of a 3D render target, which is made 2D-array compatible)
        (I::TYPE_3D, V::TYPE_2D_ARRAY) => d.render_target,
        _ => false,
    };
    if fits {
        return Ok(());
    }
    Err(Error::Other(format!(
        "a {:?} view of {layers} layers of a {:?} image of {}x{}, {} layers",
        desc.dim, d.dim, d.width, d.height, d.depth_or_layers
    )))
}

/// The create info of a view of `image` as `desc` says (without its usage), unchecked.
pub(crate) fn info_of(image: vk::Image, desc: &ViewDesc) -> vk::ImageViewCreateInfo<'static> {
    let (mip, mips) = desc.mips;
    let (base_layer, layers) = desc.layers;
    vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(desc.dim)
        .format(desc.format.format)
        .components(desc.format.swizzle)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: desc.format.aspect,
            base_mip_level: mip,
            level_count: mips,
            base_array_layer: base_layer,
            layer_count: layers,
        })
}

/// The usage a view for `used` asks of its format.
pub(crate) fn view_usage(used: ViewUse) -> vk::ImageUsageFlags {
    match used {
        ViewUse::Sampled => vk::ImageUsageFlags::SAMPLED,
        ViewUse::Storage => vk::ImageUsageFlags::STORAGE,
        ViewUse::Target => vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ViewUse::Depth => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    }
}

impl ImageView {
    pub fn new(image: &dyn Texture, desc: ViewDesc, used: ViewUse) -> Result<Self> {
        let device = image.device();
        let d = image.desc();
        let (mip, mips) = desc.mips;
        let (base_layer, layers) = desc.layers;
        let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(view_usage(used));
        let mut min_lod_info = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(desc.min_lod);
        let min_lod = if device.caps.min_lod {
            desc.min_lod
        } else {
            0.0
        };
        let mut info = view_info(image, &desc)?.push_next(&mut usage_info);
        if min_lod > 0.0 {
            info = info.push_next(&mut min_lod_info);
        }
        let raw = unsafe { device.raw.create_image_view(&info, None) }
            .map_err(vk_err("vkCreateImageView"))?;
        Ok(Self {
            device: device.clone(),
            raw,
            image: image.image(),
            format: desc.format.format,
            aspect: desc.format.aspect,
            extent: vk::Extent2D {
                width: (d.width >> mip).max(1),
                height: (d.height >> mip).max(1),
            },
            layers,
            samples: d.samples,
            mip,
            mip_count: mips,
            base_layer,
            view_type: desc.dim,
            swizzle: desc.format.swizzle,
            min_lod,
        })
    }

    /// The view's description, as it was made (but its usage): what a descriptor heap's image
    /// descriptors are written from.
    pub(crate) fn create_info(&self) -> vk::ImageViewCreateInfo<'static> {
        vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(self.view_type)
            .format(self.format)
            .components(self.swizzle)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: self.aspect,
                base_mip_level: self.mip,
                level_count: self.mip_count,
                base_array_layer: self.base_layer,
                layer_count: self.layers,
            })
    }

    /// The view's least level of detail (0: none), as it was made.
    pub(crate) fn min_lod(&self) -> f32 {
        self.min_lod
    }

    /// A view of one mip level of a 2D image (or of all its layers) as its own format: what a
    /// D3D12 view with a null description makes.
    pub fn whole(image: &dyn Texture, mip: u32, used: ViewUse) -> Result<Self> {
        let d = image.desc();
        let layers = d.depth_or_layers.max(1);
        let aspect = match used {
            ViewUse::Depth => image.aspects(),
            _ if image.aspects().contains(vk::ImageAspectFlags::DEPTH) => {
                vk::ImageAspectFlags::DEPTH
            }
            _ => image.aspects(),
        };
        let dim = match (d.dim, layers > 1) {
            (vk::ImageType::TYPE_1D, false) => vk::ImageViewType::TYPE_1D,
            (vk::ImageType::TYPE_1D, true) => vk::ImageViewType::TYPE_1D_ARRAY,
            (vk::ImageType::TYPE_3D, _) => vk::ImageViewType::TYPE_3D,
            (_, false) => vk::ImageViewType::TYPE_2D,
            (_, true) => vk::ImageViewType::TYPE_2D_ARRAY,
        };
        let mips = if matches!(used, ViewUse::Sampled) {
            d.mips.max(1) - mip
        } else {
            1
        };
        let layers = if d.dim == vk::ImageType::TYPE_3D {
            1
        } else {
            layers
        };
        Self::new(
            image,
            ViewDesc {
                format: ViewFormat {
                    format: d.format,
                    aspect,
                    swizzle: vk::ComponentMapping::default(),
                },
                dim,
                mips: (mip, mips),
                layers: (0, layers),
                min_lod: 0.0,
            },
            used,
        )
    }
}

impl Drop for ImageView {
    fn drop(&mut self) {
        unsafe { self.device.raw.destroy_image_view(self.raw, None) };
    }
}

/// A typed buffer view (`D3D12_BUFFER_SRV` or `_UAV` of a format): what [`View::UniformTexel`]
/// and [`View::StorageTexel`](crate::View) name. As image views, it does not keep its buffer.
pub struct BufferView {
    device: Arc<Device>,
    pub raw: vk::BufferView,
    pub format: vk::Format,
    /// The card address of its first element, and its bytes.
    pub address: u64,
    pub range: u64,
}

impl BufferView {
    /// Elements of `format` in bytes `offset..offset + range` of `buffer`, read (`storage`
    /// false) or written by programs. `offset` must be a multiple of the device's texel buffer
    /// alignment for the format.
    pub fn new(
        buffer: &crate::memory::Buffer,
        format: vk::Format,
        offset: u64,
        range: u64,
        storage: bool,
    ) -> Result<Self> {
        let device = &buffer.device;
        let usage = if storage {
            vk::BufferUsageFlags2KHR::STORAGE_TEXEL_BUFFER
        } else {
            vk::BufferUsageFlags2KHR::UNIFORM_TEXEL_BUFFER
        };
        let mut usage = vk::BufferUsageFlags2CreateInfoKHR::default().usage(usage);
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer.raw)
            .format(format)
            .offset(offset)
            .range(range)
            .push_next(&mut usage);
        let raw = unsafe { device.raw.create_buffer_view(&info, None) }
            .map_err(vk_err("vkCreateBufferView"))?;
        Ok(Self {
            device: device.clone(),
            raw,
            format,
            address: buffer.address + offset,
            range,
        })
    }
}

impl Drop for BufferView {
    fn drop(&mut self) {
        unsafe { self.device.raw.destroy_buffer_view(self.raw, None) };
    }
}
