//! The renderer of the layer's menu and panels (Dear ImGui's draw lists) into a target, in place
//! of ImGui's DX12 backend: the same work with the same state (alpha blending, no culling, no
//! depth, a scissor each command, textures sampled linearly and clamped), on a pipeline and a
//! small view heap of its own.
//!
//! ImGui asks its renderer to make, update and destroy its textures (the font atlas grows as
//! glyphs are wanted); `larp-imgui`'s bridge passes those requests and the frame's draw lists
//! here as plain data ([`UiFrame`]), and a texture's id here is ImGui's `ImTextureID`.
//!
//! Frames in flight: [`Ui::begin_frame`] takes the next of the renderer's `frames` sets of
//! buffers; the caller makes sure the frame that used that set last has finished, as with the
//! DX12 backend's `NumFramesInFlight`.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;

use crate::descriptor::{DescriptorHeaps, View};
use crate::device::Device;
use crate::error::{Error, Result};
use crate::format::ViewFormat;
use crate::list::{Barrier, Footprint, List, State, Viewport};
use crate::memory::{Buffer, HeapKind, Image, ImageDesc};
use crate::pipeline::{
    Blend, DepthStencil, GraphicsDesc, Pipeline, Rasterizer, ShaderCode, TargetBlend, VertexInput,
};
use crate::root::{RootLayout, RootShape};
use crate::sampler::SamplerDesc;
use crate::view::{ImageView, ViewDesc, ViewUse};

/// `ImDrawVert`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UiVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    /// `0xAABBGGRR`.
    pub color: u32,
}

/// `ImDrawCmd`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UiCommand {
    /// `ClipRect`: left, top, right, bottom, in the display's coordinates.
    pub clip: [f32; 4],
    /// The texture's id ([`Ui::create_texture`]).
    pub texture: u64,
    pub vertex_offset: u32,
    pub index_offset: u32,
    pub count: u32,
}

/// `ImDrawList`.
#[derive(Debug, Clone, Copy)]
pub struct UiList<'a> {
    pub vertices: &'a [UiVertex],
    pub indices: &'a [u16],
    pub commands: &'a [UiCommand],
}

/// `ImDrawData`.
#[derive(Debug, Clone, Copy)]
pub struct UiFrame<'a> {
    pub display_pos: [f32; 2],
    pub display_size: [f32; 2],
    /// `FramebufferScale`: pixels of the target per unit of the display.
    pub scale: [f32; 2],
    pub lists: &'a [UiList<'a>],
}

/// `ImTextureFormat`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiFormat {
    Rgba8,
    /// Coverage alone, read as white with that alpha.
    Alpha8,
}

impl UiFormat {
    fn bytes(self) -> u32 {
        match self {
            UiFormat::Rgba8 => 4,
            UiFormat::Alpha8 => 1,
        }
    }
}

struct UiTexture {
    image: Image,
    _view: Arc<ImageView>,
    format: UiFormat,
}

/// What a frame's commands use, kept until the frame's set comes round again.
#[derive(Default)]
struct Frame {
    /// The upload buffer the frame's vertices, indices, user data and texels are written into,
    /// one after another from the start: kept from one turn of the set to the next, and made
    /// again larger when a frame outgrows it (rather than a buffer and its memory made for
    /// each upload, each present).
    arena: Option<Buffer>,
    /// The bytes of the arena used so far this frame.
    used: u64,
    /// Arenas a frame outgrew, kept until the set comes round (lists of the frame read them).
    buffers: Vec<Buffer>,
    /// Textures destroyed in the frame, with their slots: the slots are emptied and used again
    /// only when the frame's set comes round (lists of earlier frames still read them: the heap
    /// is read as lists run, not as they are recorded).
    retired: Vec<(u32, UiTexture)>,
}

const USER_BYTES: u64 = 256;
/// Each upload starts on this many bytes: enough for a buffer's offset of any use.
const UPLOAD_ALIGN: u64 = 256;
/// The least size of an arena.
const ARENA_LEAST: u64 = 64 << 10;

pub struct Ui {
    device: Arc<Device>,
    heaps: DescriptorHeaps,
    root: Arc<RootLayout>,
    pipelines: Vec<(vk::Format, Pipeline)>,
    /// By id: a slot of the view heap, plus one.
    textures: HashMap<u64, UiTexture>,
    free: Vec<u32>,
    next: u32,
    frames: Vec<Frame>,
    frame: usize,
}

impl Ui {
    /// A renderer with `frames` sets of buffers (frames in flight).
    pub fn new(device: &Arc<Device>, frames: u32) -> Result<Self> {
        let heaps = DescriptorHeaps::new(device, 256, 1)?;
        let sampler = device.sampler(&SamplerDesc {
            filter: 0x15,
            address: [3; 3],
            ..Default::default()
        })?;
        heaps.write_sampler(0, sampler);
        let shape = RootShape {
            user_data_bytes: 32,
            ..Default::default()
        };
        let root = Arc::new(RootLayout::new(device, &heaps, shape)?);
        Ok(Self {
            device: device.clone(),
            heaps,
            root,
            pipelines: Vec::new(),
            textures: HashMap::new(),
            free: Vec::new(),
            next: 0,
            frames: (0..frames.max(1)).map(|_| Frame::default()).collect(),
            frame: 0,
        })
    }

    /// The next frame: its set of buffers, whose last frame has finished, is used again.
    pub fn begin_frame(&mut self) {
        self.frame = (self.frame + 1) % self.frames.len();
        let f = &mut self.frames[self.frame];
        f.buffers.clear();
        f.used = 0;
        for (slot, t) in f.retired.drain(..) {
            self.heaps.null_views(slot, 1);
            self.free.push(slot);
            drop(t);
        }
    }

    fn pipeline(&mut self, format: vk::Format) -> Result<&Pipeline> {
        if let Some(i) = self.pipelines.iter().position(|p| p.0 == format) {
            return Ok(&self.pipelines[i].1);
        }
        let module = |name: &str| {
            larp_spirv::module(name)
                .ok_or_else(|| Error::Other(format!("{name} is not among the modules")))
        };
        let inputs = [
            (0, vk::Format::R32G32_SFLOAT, 0),
            (1, vk::Format::R32G32_SFLOAT, 8),
            (2, vk::Format::R8G8B8A8_UNORM, 16),
        ]
        .map(|(location, format, offset)| VertexInput {
            location,
            slot: 0,
            format,
            offset,
            per_instance: false,
            step_rate: 0,
        });
        let mut blend = Blend::default();
        blend.targets[0] = TargetBlend {
            enable: true,
            src: vk::BlendFactor::SRC_ALPHA,
            dst: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            op: vk::BlendOp::ADD,
            src_alpha: vk::BlendFactor::ONE,
            dst_alpha: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            op_alpha: vk::BlendOp::ADD,
            write_mask: vk::ColorComponentFlags::RGBA,
        };
        let pipeline = Pipeline::graphics(
            &self.device,
            &self.root,
            &GraphicsDesc {
                vertex: Some(ShaderCode {
                    spirv: module("vk.ui.vs")?,
                    wave_size: None,
                }),
                pixel: Some(ShaderCode {
                    spirv: module("vk.ui.ps")?,
                    wave_size: None,
                }),
                inputs: &inputs,
                rasterizer: Rasterizer {
                    cull: vk::CullModeFlags::NONE,
                    ..Default::default()
                },
                depth_stencil: DepthStencil {
                    depth_test: false,
                    depth_write: false,
                    ..Default::default()
                },
                blend,
                targets: &[format],
                ..Default::default()
            },
        )?;
        self.pipelines.push((format, pipeline));
        Ok(&self.pipelines.last().expect("pushed").1)
    }

    /// Bytes on the current frame's upload arena: the buffer and the offset they start at.
    fn upload(&mut self, bytes: &[u8]) -> Result<(vk::Buffer, u64)> {
        let f = &mut self.frames[self.frame];
        let need = bytes.len() as u64;
        let at = f.used.next_multiple_of(UPLOAD_ALIGN);
        let fits = f.arena.as_ref().is_some_and(|a| at + need <= a.size);
        let at = if fits {
            at
        } else {
            let grown = f.arena.as_ref().map_or(0, |a| a.size * 2);
            let size = need.max(grown).max(ARENA_LEAST).next_power_of_two();
            let arena = Buffer::committed(&self.device, HeapKind::Upload, size)?;
            if let Some(old) = f.arena.replace(arena) {
                f.buffers.push(old);
            }
            0
        };
        let a = f.arena.as_ref().expect("made");
        // SAFETY: the frame's set, whose last frame has finished; the range is not yet used in
        // this frame.
        let m = unsafe { a.mapped() }.ok_or_else(|| Error::Other("an unmapped upload".into()))?;
        m[at as usize..(at + need) as usize].copy_from_slice(bytes);
        f.used = at + need;
        Ok((a.raw, at))
    }

    /// The current frame's upload buffer `raw` ([`Ui::upload`]'s).
    fn uploaded(&self, raw: vk::Buffer) -> &Buffer {
        let f = &self.frames[self.frame];
        f.arena
            .iter()
            .chain(&f.buffers)
            .find(|b| b.raw == raw)
            .expect("uploaded this frame")
    }

    /// `ImTextureStatus_WantCreate`: a texture of `pixels` (rows of `width` texels, packed), made
    /// by `list`; its id.
    pub fn create_texture(
        &mut self,
        list: &mut List,
        width: u32,
        height: u32,
        format: UiFormat,
        pixels: &[u8],
    ) -> Result<u64> {
        let slot = match self.free.pop() {
            Some(s) => s,
            None if self.next < self.heaps.views => {
                self.next += 1;
                self.next - 1
            }
            None => return Err(Error::Other("the menu's textures are all in use".into())),
        };
        let vk_format = match format {
            UiFormat::Rgba8 => vk::Format::R8G8B8A8_UNORM,
            UiFormat::Alpha8 => vk::Format::R8_UNORM,
        };
        let made = (|| {
            let image = Image::committed(
                &self.device,
                ImageDesc {
                    dim: vk::ImageType::TYPE_2D,
                    format: vk_format,
                    width,
                    height,
                    depth_or_layers: 1,
                    mips: 1,
                    samples: vk::SampleCountFlags::TYPE_1,
                    render_target: false,
                    depth_stencil: false,
                    unordered_access: false,
                    shader_resource: true,
                },
            )?;
            let view = match format {
                UiFormat::Rgba8 => ImageView::whole(&image, 0, ViewUse::Sampled)?,
                UiFormat::Alpha8 => {
                    use vk::ComponentSwizzle as S;
                    ImageView::new(
                        &image,
                        ViewDesc {
                            format: ViewFormat {
                                format: vk_format,
                                aspect: vk::ImageAspectFlags::COLOR,
                                swizzle: vk::ComponentMapping {
                                    r: S::ONE,
                                    g: S::ONE,
                                    b: S::ONE,
                                    a: S::R,
                                },
                            },
                            dim: vk::ImageViewType::TYPE_2D,
                            mips: (0, 1),
                            layers: (0, 1),
                            min_lod: 0.0,
                        },
                        ViewUse::Sampled,
                    )?
                }
            };
            Ok::<_, Error>((image, Arc::new(view)))
        })();
        let (image, view) = match made {
            Ok(m) => m,
            Err(e) => {
                self.free.push(slot);
                return Err(e);
            }
        };
        self.heaps.write_view(slot, &View::Sampled(view.clone()));
        let texture = UiTexture {
            image,
            _view: view,
            format,
        };
        list.barrier(&[Barrier::Image {
            image: &texture.image,
            before: State::Undefined,
            after: State::CopyDest,
            mips: None,
            layers: None,
        }]);
        let id = u64::from(slot) + 1;
        self.textures.insert(id, texture);
        let pitch = width * format.bytes();
        self.copy_in(list, id, (0, 0, width, height), pitch, pixels)?;
        Ok(id)
    }

    /// `ImTextureStatus_WantUpdates`: the texels of `rect` (x, y, width, height) from `pixels`,
    /// whose rows are `pitch` bytes apart.
    pub fn update_texture(
        &mut self,
        list: &mut List,
        id: u64,
        rect: (u32, u32, u32, u32),
        pitch: u32,
        pixels: &[u8],
    ) -> Result<()> {
        let t = self
            .textures
            .get(&id)
            .ok_or_else(|| Error::Other(format!("no menu texture {id}")))?;
        list.barrier(&[Barrier::Image {
            image: &t.image,
            before: State::ShaderResource,
            after: State::CopyDest,
            mips: None,
            layers: None,
        }]);
        self.copy_in(list, id, rect, pitch, pixels)
    }

    /// Copies `rect`'s texels into the texture (in [`State::CopyDest`]), which is left for
    /// programs to read.
    fn copy_in(
        &mut self,
        list: &mut List,
        id: u64,
        (x, y, width, height): (u32, u32, u32, u32),
        pitch: u32,
        pixels: &[u8],
    ) -> Result<()> {
        let format = self.textures[&id].format;
        let row = (width * format.bytes()) as usize;
        let packed = row.next_multiple_of(4);
        let mut staged = vec![0u8; packed * height as usize];
        for r in 0..height as usize {
            let from = r * pitch as usize;
            let src = pixels
                .get(from..from + row)
                .ok_or_else(|| Error::Other("too few texels for a menu texture".into()))?;
            staged[r * packed..r * packed + row].copy_from_slice(src);
        }
        let (staging, at) = self.upload(&staged)?;
        // (found again by its handle: `upload` borrowed the renderer)
        let staging = self.uploaded(staging);
        let t = &self.textures[&id];
        list.copy_buffer_to_image(
            &t.image,
            (0, 0, vk::ImageAspectFlags::COLOR),
            vk::Offset3D {
                x: x as i32,
                y: y as i32,
                z: 0,
            },
            staging,
            Footprint {
                offset: at,
                row_pitch: packed as u32,
                width,
                height,
                depth: 1,
                slice_height: 0,
            },
        )?;
        list.barrier(&[Barrier::Image {
            image: &t.image,
            before: State::CopyDest,
            after: State::ShaderResource,
            mips: None,
            layers: None,
        }]);
        Ok(())
    }

    /// `ImTextureStatus_WantDestroy`: the texture goes once the frames that may use it have run.
    pub fn destroy_texture(&mut self, id: u64) {
        if let Some(t) = self.textures.remove(&id) {
            self.frames[self.frame].retired.push(((id - 1) as u32, t));
        }
    }

    /// Draws `frame` over `target` (in [`State::RenderTarget`]).
    pub fn draw(&mut self, list: &mut List, target: &ImageView, frame: &UiFrame<'_>) -> Result<()> {
        let [w, h] = frame.display_size;
        let fb = [w * frame.scale[0], h * frame.scale[1]];
        if w <= 0.0 || h <= 0.0 || fb[0] <= 0.0 || fb[1] <= 0.0 {
            return Ok(());
        }
        let commands: usize = frame.lists.iter().map(|l| l.commands.len()).sum();
        if commands == 0 {
            return Ok(());
        }
        // every list's vertices and indices one after another
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for l in frame.lists {
            for v in l.vertices {
                vertices.extend(v.pos[0].to_le_bytes());
                vertices.extend(v.pos[1].to_le_bytes());
                vertices.extend(v.uv[0].to_le_bytes());
                vertices.extend(v.uv[1].to_le_bytes());
                vertices.extend(v.color.to_le_bytes());
            }
            indices.extend(l.indices.iter().flat_map(|i| i.to_le_bytes()));
        }
        if vertices.is_empty() || indices.is_empty() {
            return Ok(());
        }
        // the user data: the display to clip space, and a texture slot each command
        let [left, top] = frame.display_pos;
        let (scale, translate) = (
            [2.0 / w, -2.0 / h],
            [-1.0 - left * 2.0 / w, 1.0 + top * 2.0 / h],
        );
        let mut user = vec![0u8; commands * USER_BYTES as usize];
        let mut at = 0;
        for c in frame.lists.iter().flat_map(|l| l.commands) {
            let row = &mut user[at..at + 20];
            for (k, f) in scale.iter().chain(&translate).enumerate() {
                row[k * 4..k * 4 + 4].copy_from_slice(&f.to_le_bytes());
            }
            let slot = c.texture.saturating_sub(1) as u32;
            row[16..20].copy_from_slice(&slot.to_le_bytes());
            at += USER_BYTES as usize;
        }
        let vertex_bytes = vertices.len() as u64;
        let (vb, vb_at) = self.upload(&vertices)?;
        let (ib, ib_at) = self.upload(&indices)?;
        let (ub, ub_at) = self.upload(&user)?;
        self.pipeline(target.format)?;
        let (vb, ib, ub) = (self.uploaded(vb), self.uploaded(ib), self.uploaded(ub));
        let pipeline = &self
            .pipelines
            .iter()
            .find(|p| p.0 == target.format)
            .expect("made")
            .1;

        list.set_targets(&[Some(target)], None);
        list.set_viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: fb[0],
            height: fb[1],
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
        list.bind(pipeline, &self.heaps);
        list.set_vertex_buffers(0, &[Some((vb, vb_at, vertex_bytes, 20))]);
        list.set_index_buffer(Some((ib, ib_at, vk::WHOLE_SIZE, vk::IndexType::UINT16)));
        let (mut base_vertex, mut base_index, mut n) = (0u32, 0u32, 0u64);
        let mut missing = 0;
        for l in frame.lists {
            for c in l.commands {
                let at = ub_at + n * USER_BYTES;
                n += 1;
                if !self.textures.contains_key(&c.texture) {
                    missing += 1;
                    continue;
                }
                // the clip rectangle in the target's pixels
                let x0 = ((c.clip[0] - left) * frame.scale[0]).max(0.0);
                let y0 = ((c.clip[1] - top) * frame.scale[1]).max(0.0);
                let x1 = ((c.clip[2] - left) * frame.scale[0]).min(fb[0]);
                let y1 = ((c.clip[3] - top) * frame.scale[1]).min(fb[1]);
                if x1 <= x0 || y1 <= y0 || c.count == 0 {
                    continue;
                }
                list.set_scissors(&[vk::Rect2D {
                    offset: vk::Offset2D {
                        x: x0 as i32,
                        y: y0 as i32,
                    },
                    extent: vk::Extent2D {
                        width: (x1 - x0.floor()) as u32,
                        height: (y1 - y0.floor()) as u32,
                    },
                }]);
                list.set_root(ub, at as u32, &[], &[], &[])?;
                list.draw_indexed(
                    c.count,
                    1,
                    base_index + c.index_offset,
                    (base_vertex + c.vertex_offset) as i32,
                    0,
                );
            }
            base_vertex += l.vertices.len() as u32;
            base_index += l.indices.len() as u32;
        }
        if missing > 0 {
            tracing::warn!(missing, "menu draws of textures not made: not drawn");
        }
        Ok(())
    }
}
