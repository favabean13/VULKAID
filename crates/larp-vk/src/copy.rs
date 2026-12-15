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

/// A texture's subresource laid out in a buffer (`D3D12_PLACED_SUBRESOURCE_FOOTPRINT`): from
/// byte `offset`, `width` x `height` x `depth` texels in rows `row_pitch` bytes apart (rows of
/// blocks for a compressed format).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Placed {
    pub offset: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub row_pitch: u32,
}

impl Placed {
    /// The byte of texel (`x`, `y`, `z`) in the footprint, for a texture of `format` (its
    /// `aspect`).
    fn at(&self, format: vk::Format, aspect: vk::ImageAspectFlags, [x, y, z]: [u32; 3]) -> u64 {
        let (bytes, block) = crate::format::texel(format, aspect).unwrap_or((4, 1));
        let rows = self.height.div_ceil(block);
        let pitch = u64::from(self.row_pitch);
        self.offset
            + u64::from(z) * pitch * u64::from(rows)
            + u64::from(y / block) * pitch
            + u64::from(x / block * bytes)
    }

    /// The footprint of `region` of it (all of it with `None`), starting at texel `at`, for
    /// a texture of `format` (its `aspect`).
    fn footprint(
        &self,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        at: [u32; 3],
        region: Option<Box3>,
    ) -> Footprint {
        let (w, h, d) = region.map_or((self.width, self.height, self.depth), |b| {
            (b.right - b.left, b.bottom - b.top, b.back - b.front)
        });
        Footprint {
            offset: self.at(format, aspect, at),
            row_pitch: self.row_pitch,
            width: w,
            height: h,
            depth: d.max(1),
            slice_height: self.height,
        }
    }
}

/// Subresource number `index` of `t`, as D3D12 numbers them (mips, then array layers, then
/// planes: a depth format's second plane is its stencil).
pub fn subresource(t: &dyn Texture, index: u32) -> Subresource {
    let d = t.desc();
    let mips = d.mips.max(1);
    let layers = if d.dim == vk::ImageType::TYPE_3D {
        1
    } else {
        d.depth_or_layers.max(1)
    };
    let plane = index / (mips * layers);
    let aspects = t.aspects();
    let aspect = if aspects.contains(vk::ImageAspectFlags::DEPTH) {
        if plane == 1 {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::DEPTH
        }
    } else if aspects == vk::ImageAspectFlags::STENCIL {
        vk::ImageAspectFlags::STENCIL
    } else {
        vk::ImageAspectFlags::COLOR
    };
    (index % mips, (index / mips) % layers, aspect)
}

fn offset([x, y, z]: [u32; 3]) -> vk::Offset3D {
    vk::Offset3D {
        x: x as i32,
        y: y as i32,
        z: z as i32,
    }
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

    /// `CopyTextureRegion` between subresources named by number ([`subresource`]): `region` of
    /// `from`'s subresource `from_index` (all of it with `None`) to `to`'s `to_index` at `at`.
    pub fn copy_texture_region(
        &mut self,
        to: &dyn Texture,
        to_index: u32,
        at: [u32; 3],
        from: &dyn Texture,
        from_index: u32,
        region: Option<Box3>,
    ) -> Result<()> {
        self.copy_image(
            to,
            subresource(to, to_index),
            offset(at),
            from,
            subresource(from, from_index),
            region,
        )
    }

    /// `CopyTextureRegion` from bytes placed in `from` to subresource `to_index` of `to` at
    /// `at`: `region` of the footprint (all of it with `None`).
    pub fn copy_placed_to_texture(
        &mut self,
        to: &dyn Texture,
        to_index: u32,
        at: [u32; 3],
        from: &Buffer,
        placed: Placed,
        region: Option<Box3>,
    ) -> Result<()> {
        let sub = subresource(to, to_index);
        let start = region.map_or([0; 3], |b| [b.left, b.top, b.front]);
        let footprint = placed.footprint(to.desc().format, sub.2, start, region);
        self.copy_buffer_to_image(to, sub, offset(at), from, footprint)
    }

    /// `CopyTextureRegion` from subresource `from_index` of `from` to bytes placed in `to`, at
    /// texel `at` of the footprint: `region` of the subresource (the footprint's size of it
    /// from its corner with `None`).
    pub fn copy_texture_to_placed(
        &mut self,
        to: &Buffer,
        placed: Placed,
        at: [u32; 3],
        from: &dyn Texture,
        from_index: u32,
        region: Option<Box3>,
    ) -> Result<()> {
        let sub = subresource(from, from_index);
        let footprint = placed.footprint(from.desc().format, sub.2, at, region);
        let start = region.map_or([0; 3], |b| [b.left, b.top, b.front]);
        self.copy_image_to_buffer(to, footprint, from, sub, offset(start))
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
        // (a subresource either texture has not: left out, as the debug layer refuses it)
        if !has_subresource(to, to_sub, at) || !has_subresource(from, from_sub, Default::default())
        {
            crate::list::said_once(
                &crate::list::CUT[2],
                "copies: a texture region outside its texture or past its buffer's end left out",
            );
            return Ok(());
        }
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
        // (and what the destination's mip has from `at`, where texels are the same blocks in
        // both: a copy between block sizes keeps the source's)
        let block = |t: &dyn Texture, a| crate::format::texel(t.desc().format, a).map(|t| t.1);
        let extent = if block(to, to_sub.2) == block(from, from_sub.2) {
            within(to, to_sub.0, at, extent.width, extent.height, extent.depth)
        } else {
            extent
        };
        if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
            return Ok(());
        }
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

/// Whether `image` has the mip and layer of `sub` (a 3D image's one layer), with `at` in it.
fn has_subresource(image: &dyn Texture, (mip, layer, _): Subresource, at: vk::Offset3D) -> bool {
    let desc = image.desc();
    let volume = desc.dim == vk::ImageType::TYPE_3D;
    let layers = if volume { 1 } else { desc.depth_or_layers };
    mip < desc.mips
        && layer < layers
        && at.x >= 0
        && at.y >= 0
        && at.z >= 0
        && (volume || at.z == 0)
}
