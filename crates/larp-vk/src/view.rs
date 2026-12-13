//! Image views: what D3D12's shader-resource, unordered-access, render-target and depth-stencil
//! view descriptions make. A view does not keep its image: as in D3D12, the image must outlive
//! the uses of its views.

use std::sync::Arc;

use ash::vk;

use crate::device::Device;
use crate::error::{Error, Result, vk_err};
use crate::format::ViewFormat;
use crate::memory::Texture;

/// What a view is for: the usage its format must support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
}

impl ImageView {
    pub fn new(image: &dyn Texture, desc: ViewDesc, used: ViewUse) -> Result<Self> {
        let device = image.device();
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
        let usage = match used {
            ViewUse::Sampled => vk::ImageUsageFlags::SAMPLED,
            ViewUse::Storage => vk::ImageUsageFlags::STORAGE,
            ViewUse::Target => vk::ImageUsageFlags::COLOR_ATTACHMENT,
            ViewUse::Depth => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        };
        let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(image.image())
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
            .push_next(&mut usage_info);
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
