//! Multisample resolves: `ResolveSubresource` and `ResolveSubresourceRegion` (average).
//!
//! D3D12 resolves in a format it is given, any member of the textures' family: the samples of
//! an sRGB format are averaged as linear values, those of its UNORM sibling as they are stored.
//! Vulkan's image resolve takes the images' own format only. A resolve in another format is a
//! rendering pass instead: views of both images in that format, the samples resolved at the
//! pass's end, with nothing drawn.

use ash::vk;

use crate::error::{Error, Result};
use crate::format::ViewFormat;
use crate::list::{List, State};
use crate::memory::Texture;
use crate::view::{ImageView, ViewDesc, ViewUse};

impl List {
    /// Resolves layer `from_layer` of `from` (multisampled, in [`State::ResolveSource`]) into
    /// mip `to_sub.0`, layer `to_sub.1` of `to` (in [`State::ResolveDest`]) as `format`, within
    /// `region` (the whole of the smaller of the two with `None`; the same rectangle of both).
    pub fn resolve(
        &mut self,
        to: &dyn Texture,
        to_sub: (u32, u32),
        from: &dyn Texture,
        from_layer: u32,
        format: vk::Format,
        region: Option<vk::Rect2D>,
    ) -> Result<()> {
        self.flush_barriers();
        self.crumb("ResolveSubresource");
        self.end_pass();
        if to.aspects() != vk::ImageAspectFlags::COLOR
            || from.aspects() != vk::ImageAspectFlags::COLOR
        {
            return Err(Error::Other("a resolve of depth or stencil".into()));
        }
        let (mip, layer) = to_sub;
        self.transfer_write(crate::list::Written::Image(to.image(), mip, layer));
        let (a, b) = (to.desc(), from.desc());
        let full = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: (a.width >> mip).max(1).min(b.width),
                height: (a.height >> mip).max(1).min(b.height),
            },
        };
        let r = region.unwrap_or(full);
        if r.extent.width == 0 || r.extent.height == 0 {
            return Ok(());
        }
        if a.format == format && b.format == format {
            let layers = |mip, layer| vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: mip,
                base_array_layer: layer,
                layer_count: 1,
            };
            let offset = vk::Offset3D {
                x: r.offset.x,
                y: r.offset.y,
                z: 0,
            };
            let resolve = vk::ImageResolve {
                src_subresource: layers(0, from_layer),
                src_offset: offset,
                dst_subresource: layers(mip, layer),
                dst_offset: offset,
                extent: vk::Extent3D {
                    width: r.extent.width,
                    height: r.extent.height,
                    depth: 1,
                },
            };
            unsafe {
                self.device.raw.cmd_resolve_image(
                    self.raw,
                    from.image(),
                    vk::ImageLayout::GENERAL,
                    to.image(),
                    vk::ImageLayout::GENERAL,
                    &[resolve],
                )
            };
            return Ok(());
        }
        let view = |t: &dyn Texture, mip, layer| {
            ImageView::new(
                t,
                ViewDesc {
                    format: ViewFormat {
                        format,
                        aspect: vk::ImageAspectFlags::COLOR,
                        swizzle: vk::ComponentMapping::default(),
                    },
                    dim: vk::ImageViewType::TYPE_2D,
                    mips: (mip, 1),
                    layers: (layer, 1),
                    min_lod: 0.0,
                },
                ViewUse::Target,
            )
        };
        let (source, target) = (view(from, 0, from_layer)?, view(to, mip, layer)?);
        let attachment = (
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::ImageLayout::GENERAL,
        );
        let range = |mip, layer| vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: mip,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
        };
        let pair = [
            (from.image(), range(0, from_layer), State::ResolveSource),
            (to.image(), range(mip, layer), State::ResolveDest),
        ];
        let barriers = |into: bool| -> Vec<vk::ImageMemoryBarrier2<'static>> {
            pair.iter()
                .map(|&(image, range, state)| {
                    let (s, a, l) = state.usage();
                    let ((ss, sa, sl), (ds, da, dl)) = if into {
                        ((s, a, l), attachment)
                    } else {
                        (attachment, (s, a, l))
                    };
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(ss)
                        .src_access_mask(sa)
                        .dst_stage_mask(ds)
                        .dst_access_mask(da)
                        .old_layout(sl)
                        .new_layout(dl)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(range)
                })
                .collect()
        };
        let mode = if crate::format::is_integer(format) {
            vk::ResolveModeFlags::SAMPLE_ZERO
        } else {
            vk::ResolveModeFlags::AVERAGE
        };
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(source.raw)
            .image_layout(vk::ImageLayout::GENERAL)
            .resolve_mode(mode)
            .resolve_image_view(target.raw)
            .resolve_image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let info = vk::RenderingInfo::default()
            .render_area(r)
            .layer_count(1)
            .color_attachments(&color);
        let d = &self.device.raw;
        unsafe {
            d.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers(true)),
            );
            d.cmd_begin_rendering(self.raw, &info);
            d.cmd_end_rendering(self.raw);
            d.cmd_pipeline_barrier2(
                self.raw,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers(false)),
            );
        }
        self.temporary_views.extend([source, target]);
        Ok(())
    }
}
