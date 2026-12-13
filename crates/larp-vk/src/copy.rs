//! Copies between textures: `CopyTextureRegion` from one texture to another and
//! `CopyResource`.
//!
//! D3D12 copies between any formats of one family, such as a typeless format and its typed
//! ones, or a block-compressed format and an uncompressed one whose texel is the block's size.
//! Vulkan's image copies take size-compatible formats as well, with one exception. Depth and
//! stencil copied to or from a color format (D3D12's `R32_FLOAT` and `D32_FLOAT`, or
//! `R8_UINT` and a stencil plane) are not image copies on Vulkan. They go through a buffer of
//! the list's own instead, as two copies.

use ash::vk;

use crate::error::{Error, Result};
use crate::list::{Footprint, List, Written, within};
use crate::memory::{Buffer, HeapKind, Texture};

/// One subresource of a texture as a copy names it: mip level, array layer (0 for a 3D
/// texture), and aspect (`COLOR`, `DEPTH` or `STENCIL`).
pub type Subresource = (u32, u32, vk::ImageAspectFlags);

/// `D3D12_BOX`: texels `left..right`, `top..bottom`, `front..back`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Box3 {
    pub left: u32,
    pub top: u32,
    pub front: u32,
    pub right: u32,
    pub bottom: u32,
    pub back: u32,
}

/// The size of mip `mip` of `t`: (width, height, depth; 1 for a 2D texture's depth).
fn mip_size(t: &dyn Texture, mip: u32) -> (u32, u32, u32) {
    let d = t.desc();
    let depth = if d.dim == vk::ImageType::TYPE_3D {
        (d.depth_or_layers >> mip).max(1)
    } else {
        1
    };
    ((d.width >> mip).max(1), (d.height >> mip).max(1), depth)
}

fn is_color(aspect: vk::ImageAspectFlags) -> bool {
    aspect == vk::ImageAspectFlags::COLOR
}

impl List {
    /// The whole of mip 0, layer 0 of `from` scaled and converted into `to`'s (a swap chain
    /// image of another format or size): `from` in [`State::CopySource`](crate::State), `to` in
    /// `CopyDest`.
    pub fn blit(&mut self, to: &dyn Texture, from: &dyn Texture) {
        self.flush_barriers();
        self.crumb("Blit");
        self.end_pass();
        self.transfer_write(Written::Image(to.image(), 0, 0));
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let corner = |t: &dyn Texture| {
            let d = t.desc();
            vk::Offset3D {
                x: d.width as i32,
                y: d.height as i32,
                z: 1,
            }
        };
        let region = vk::ImageBlit2::default()
            .src_subresource(layers)
            .src_offsets([vk::Offset3D::default(), corner(from)])
            .dst_subresource(layers)
            .dst_offsets([vk::Offset3D::default(), corner(to)]);
        let same = from.desc().width == to.desc().width && from.desc().height == to.desc().height;
        let info = vk::BlitImageInfo2::default()
            .src_image(from.image())
            .src_image_layout(vk::ImageLayout::GENERAL)
            .dst_image(to.image())
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .regions(std::slice::from_ref(&region))
            .filter(if same {
                vk::Filter::NEAREST
            } else {
                vk::Filter::LINEAR
            });
        unsafe { self.device.raw.cmd_blit_image2(self.raw, &info) };
    }

    /// `CopyTextureRegion` from a texture to a texture: `region` of `from`'s subresource (all of
    /// it with `None`) to `to`'s at `at`. `from` is in [`State::CopySource`](crate::State) and
    /// `to` in `CopyDest`.
    pub fn copy_image(
        &mut self,
        to: &dyn Texture,
        to_sub: Subresource,
        at: vk::Offset3D,
        from: &dyn Texture,
        from_sub: Subresource,
        region: Option<Box3>,
    ) -> Result<()> {
        self.flush_barriers();
        self.crumb("CopyTextureRegion");
        self.end_pass();
        self.transfer_write(Written::Image(to.image(), to_sub.0, to_sub.1));
        let (w, h, d) = mip_size(from, from_sub.0);
        let r = region.unwrap_or(Box3 {
            left: 0,
            top: 0,
            front: 0,
            right: w,
            bottom: h,
            back: d,
        });
        if r.right <= r.left || r.bottom <= r.top || r.back <= r.front {
            return Ok(());
        }
        let from_offset = vk::Offset3D {
            x: r.left as i32,
            y: r.top as i32,
            z: r.front as i32,
        };
        // (a box of whole blocks of a small mip of a block-compressed texture: what the mip has)
        let extent = within(
            from,
            from_sub.0,
            from_offset,
            r.right - r.left,
            r.bottom - r.top,
            r.back - r.front,
        );
        if is_color(to_sub.2) != is_color(from_sub.2) {
            return self.copy_through_buffer(to, to_sub, at, from, from_sub, from_offset, extent);
        }
        let layers = |(mip, layer, aspect): Subresource| vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: mip,
            base_array_layer: layer,
            layer_count: 1,
        };
        let copy = vk::ImageCopy {
            src_subresource: layers(from_sub),
            src_offset: from_offset,
            dst_subresource: layers(to_sub),
            dst_offset: at,
            extent,
        };
        unsafe {
            self.device.raw.cmd_copy_image(
                self.raw,
                from.image(),
                vk::ImageLayout::GENERAL,
                to.image(),
                vk::ImageLayout::GENERAL,
                &[copy],
            )
        };
        Ok(())
    }

    /// A copy between depth or stencil and color: to a buffer of the list's, then from it.
    #[allow(clippy::too_many_arguments)]
    fn copy_through_buffer(
        &mut self,
        to: &dyn Texture,
        to_sub: Subresource,
        at: vk::Offset3D,
        from: &dyn Texture,
        from_sub: Subresource,
        from_offset: vk::Offset3D,
        extent: vk::Extent3D,
    ) -> Result<()> {
        self.flush_barriers();
        let texel = |t: &dyn Texture, aspect| {
            crate::format::texel(t.desc().format, aspect)
                .ok_or_else(|| Error::Other(format!("a copy of {:?} texels", t.desc().format)))
        };
        let (bytes, block) = texel(from, from_sub.2)?;
        let (to_bytes, to_block) = texel(to, to_sub.2)?;
        if (bytes, block) != (to_bytes, to_block) {
            return Err(Error::Other(format!(
                "a copy from {:?} ({:?}) to {:?} ({:?}): texels of {bytes} and {to_bytes} bytes",
                from.desc().format,
                from_sub.2,
                to.desc().format,
                to_sub.2
            )));
        }
        let row_pitch = extent.width.div_ceil(block) * bytes;
        let size = u64::from(row_pitch)
            * u64::from(extent.height.div_ceil(block))
            * u64::from(extent.depth);
        let buffer = Buffer::committed(&self.device, HeapKind::Default, size.max(4))?;
        let footprint = Footprint {
            offset: 0,
            row_pitch,
            width: extent.width,
            height: extent.height,
            depth: extent.depth,
            slice_height: 0,
        };
        self.copy_image_to_buffer(&buffer, footprint, from, from_sub, from_offset)?;
        let between = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buffer.raw)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        unsafe {
            self.device.raw.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().buffer_memory_barriers(&between),
            )
        };
        self.copy_buffer_to_image(to, to_sub, at, &buffer, footprint)?;
        self.temporaries.push(buffer);
        Ok(())
    }

    /// `CopyResource` of two textures of one shape: every mip level, layer and aspect.
    pub fn copy_resource(&mut self, to: &dyn Texture, from: &dyn Texture) -> Result<()> {
        let (a, b) = (to.desc(), from.desc());
        if (a.dim, a.width, a.height, a.depth_or_layers, a.mips)
            != (b.dim, b.width, b.height, b.depth_or_layers, b.mips)
        {
            return Err(Error::Other(format!(
                "CopyResource between textures of other shapes: {a:?} and {b:?}"
            )));
        }
        let layers = if b.dim == vk::ImageType::TYPE_3D {
            1
        } else {
            b.depth_or_layers.max(1)
        };
        // Each aspect to the one of the same place: depth to depth or color, stencil to stencil
        // or color.
        let aspects = |t: &dyn Texture| -> Vec<vk::ImageAspectFlags> {
            let all = t.aspects();
            [
                vk::ImageAspectFlags::COLOR,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageAspectFlags::STENCIL,
            ]
            .into_iter()
            .filter(|a| all.contains(*a))
            .collect()
        };
        let (to_aspects, from_aspects) = (aspects(to), aspects(from));
        for mip in 0..b.mips.max(1) {
            for layer in 0..layers {
                for (i, &fa) in from_aspects.iter().enumerate() {
                    let Some(&ta) = to_aspects.get(i) else {
                        continue;
                    };
                    self.copy_image(
                        to,
                        (mip, layer, ta),
                        vk::Offset3D::default(),
                        from,
                        (mip, layer, fa),
                        None,
                    )?;
                }
            }
        }
        Ok(())
    }
}
