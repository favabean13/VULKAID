//! A small render target the draw tests share: a list that cleared it to blue, and its texels
//! read back when the list has run.

use std::sync::Arc;
use std::time::Duration;

use larp_vk::{
    Barrier, Buffer, DescriptorHeaps, Device, Fence, Footprint, HeapKind, Image, ImageDesc,
    ImageView, List, QueueKind, RootLayout, RootShape, ShaderCode, State, ViewUse, Viewport,
    format, vk,
};

pub const SIZE: u32 = 8;

pub fn words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

pub fn code(bytes: &'static [u8]) -> ShaderCode<'static> {
    // (the SPIR-V is copied to words: `include_bytes!` keeps no alignment)
    let words: &'static [u32] = Box::leak(words(bytes).into_boxed_slice());
    ShaderCode {
        spirv: words,
        wave_size: None,
    }
}

pub fn triangle_vs() -> ShaderCode<'static> {
    code(include_bytes!("../shaders/triangle.vs.spv"))
}
pub fn color_ps() -> ShaderCode<'static> {
    code(include_bytes!("../shaders/color.ps.spv"))
}

/// An upload buffer holding `bytes`.
pub fn upload(d: &Arc<Device>, bytes: &[u8]) -> Buffer {
    let b = Buffer::committed(d, HeapKind::Upload, (bytes.len() as u64).max(256)).unwrap();
    // SAFETY: the buffer is new; no queue has it yet.
    let m = unsafe { b.mapped() }.unwrap();
    m.fill(0);
    m[..bytes.len()].copy_from_slice(bytes);
    b
}

/// The user data rows of each draw (`color`, `depth`), 256 bytes apart in one ring.
pub fn ring(d: &Arc<Device>, draws: &[([f32; 4], f32)]) -> Buffer {
    let mut bytes = vec![0u8; 256 * draws.len()];
    for (i, (color, depth)) in draws.iter().enumerate() {
        let at = &mut bytes[256 * i..];
        for (k, f) in color.iter().chain([depth]).enumerate() {
            at[k * 4..k * 4 + 4].copy_from_slice(&f.to_le_bytes());
        }
    }
    upload(d, &bytes)
}

pub fn image(d: &Arc<Device>, format: vk::Format, depth: bool) -> Image {
    Image::committed(
        d,
        ImageDesc {
            dim: vk::ImageType::TYPE_2D,
            format,
            width: SIZE,
            height: SIZE,
            depth_or_layers: 1,
            mips: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: !depth,
            depth_stencil: depth,
            unordered_access: false,
            shader_resource: true,
        },
    )
    .unwrap()
}

/// Everything a test draws with.
pub struct Setup {
    pub d: Arc<Device>,
    pub heaps: DescriptorHeaps,
    pub root: Arc<RootLayout>,
    pub target: Image,
    pub rtv: ImageView,
    pub readback: Buffer,
    pub list: List,
}

pub fn setup() -> Option<Setup> {
    Some(setup_on(super::device()?))
}

/// [`setup`] on `d`.
pub fn setup_on(d: Arc<Device>) -> Setup {
    let heaps = DescriptorHeaps::new(&d, 64, 16).unwrap();
    let shape = RootShape {
        user_data_bytes: 32,
        ..Default::default()
    };
    let root = Arc::new(RootLayout::new(&d, &heaps, shape).unwrap());
    let rgba8 = format::resource(28).unwrap();
    let target = image(&d, rgba8, false);
    let rtv = ImageView::whole(&target, 0, ViewUse::Target).unwrap();
    let readback = Buffer::committed(&d, HeapKind::Readback, u64::from(SIZE * SIZE * 4)).unwrap();
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    list.barrier(&[Barrier::Image {
        image: &target,
        before: State::Undefined,
        after: State::RenderTarget,
        mips: None,
        layers: None,
    }]);
    list.clear_target(
        &rtv,
        vk::ClearColorValue {
            float32: [0.0, 0.0, 1.0, 1.0],
        },
        &[],
    );
    Setup {
        d,
        heaps,
        root,
        target,
        rtv,
        readback,
        list,
    }
}

impl Setup {
    /// Ends the list, runs it, and gives the target's texels as `0xAABBGGRR`, by row.
    pub fn finish(self) -> (Arc<Device>, Vec<u32>) {
        let (d, texels, _) = self.finish_keeping_list();
        (d, texels)
    }

    /// [`Setup::finish`], giving back the list too.
    pub fn finish_keeping_list(mut self) -> (Arc<Device>, Vec<u32>, List) {
        let list = &mut self.list;
        list.barrier(&[Barrier::Image {
            image: &self.target,
            before: State::RenderTarget,
            after: State::CopySource,
            mips: None,
            layers: None,
        }]);
        list.copy_image_to_buffer(
            &self.readback,
            Footprint {
                offset: 0,
                row_pitch: SIZE * 4,
                width: SIZE,
                height: SIZE,
                depth: 1,
                slice_height: 0,
            },
            &self.target,
            (0, 0, vk::ImageAspectFlags::COLOR),
            vk::Offset3D::default(),
        )
        .unwrap();
        list.end().unwrap();
        let done = Fence::new(&self.d, 0).unwrap();
        self.d
            .queue(QueueKind::Graphics)
            .submit(&self.d, &[list.raw], &[], &[(&done, 1)])
            .unwrap();
        assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
        // SAFETY: the copy is done and nothing else maps the buffer.
        let texels = words(unsafe { self.readback.mapped() }.unwrap());
        (self.d.clone(), texels, self.list)
    }

    pub fn whole_viewport(&mut self) {
        self.list.set_viewports(&[Viewport {
            width: SIZE as f32,
            height: SIZE as f32,
            max_depth: 1.0,
            ..Default::default()
        }]);
        self.list.set_scissors(&[vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: SIZE,
                height: SIZE,
            },
        }]);
    }
}

pub const RED: u32 = 0xFF00_00FF;
pub const BLUE: u32 = 0xFFFF_0000;
pub const GREEN: u32 = 0xFF00_FF00;
pub const YELLOW: u32 = 0xFF00_FFFF;

pub fn at(texels: &[u32], x: u32, y: u32) -> u32 {
    texels[(y * SIZE + x) as usize]
}

/// Prints the target as letters, for a failing test's message.
pub fn picture(texels: &[u32]) -> String {
    let mut s = String::new();
    for row in texels.chunks(SIZE as usize) {
        for &t in row {
            s.push(match t {
                RED => 'R',
                BLUE => '.',
                GREEN => 'G',
                YELLOW => 'Y',
                _ => '?',
            });
        }
        s.push('\n');
    }
    s
}
