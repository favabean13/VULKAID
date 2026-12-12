//! Multisample resolves (`ResolveSubresource`): a triangle drawn at four samples, resolved in
//! the target's own format (Vulkan's image resolve) and in its sRGB sibling (a rendering pass's
//! resolve: D3D12 resolves in the format it is given), then read back.

mod common;

use std::time::Duration;

use larp_vk::{
    Barrier, Buffer, Fence, Footprint, GraphicsDesc, HeapKind, Image, ImageDesc, ImageView,
    Pipeline, QueueKind, State, ViewUse, format, vk,
};

use common::target::*;

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[test]
fn samples_are_averaged_in_the_format_the_resolve_names() {
    let Some(mut s) = setup() else { return };
    let rgba8 = format::resource(28).unwrap();
    let srgb = format::resource(29).unwrap();
    let image = |samples, target| {
        Image::committed(
            &s.d,
            ImageDesc {
                dim: vk::ImageType::TYPE_2D,
                format: rgba8,
                width: SIZE,
                height: SIZE,
                depth_or_layers: 1,
                mips: 1,
                samples,
                render_target: target,
                depth_stencil: false,
                unordered_access: false,
                shader_resource: true,
            },
        )
        .unwrap()
    };
    let msaa = image(vk::SampleCountFlags::TYPE_4, true);
    let (plain, gamma) = (
        image(vk::SampleCountFlags::TYPE_1, false),
        image(vk::SampleCountFlags::TYPE_1, true),
    );
    let rtv = ImageView::whole(&msaa, 0, ViewUse::Target).unwrap();
    let pipeline = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(triangle_vs()),
            pixel: Some(color_ps()),
            targets: &[rgba8],
            samples: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let user = ring(&s.d, &[([1.0, 0.0, 0.0, 1.0], 0.5)]);
    let list = &mut s.list;
    let to = |image, before, after| Barrier::Image {
        image,
        before,
        after,
        mips: None,
        layers: None,
    };
    list.barrier(&[
        to(&msaa, State::Undefined, State::RenderTarget),
        to(&plain, State::Undefined, State::ResolveDest),
        to(&gamma, State::Undefined, State::ResolveDest),
    ]);
    list.clear_target(
        &rtv,
        vk::ClearColorValue {
            float32: [0.0, 0.0, 1.0, 1.0],
        },
        &[],
    );
    list.set_targets(&[Some(&rtv)], None);
    s.whole_viewport();
    let list = &mut s.list;
    list.bind(&pipeline, &s.heaps);
    list.set_root(&user, 0, &[], &[], &[]).unwrap();
    list.draw(3, 1, 0, 0);
    list.barrier(&[to(&msaa, State::RenderTarget, State::ResolveSource)]);
    list.resolve(&plain, (0, 0), &msaa, 0, rgba8, None).unwrap();
    list.resolve(&gamma, (0, 0), &msaa, 0, srgb, None).unwrap();
    let back = Buffer::committed(&s.d, HeapKind::Readback, u64::from(SIZE * SIZE * 8)).unwrap();
    list.barrier(&[
        to(&plain, State::ResolveDest, State::CopySource),
        to(&gamma, State::ResolveDest, State::CopySource),
    ]);
    for (i, t) in [&plain, &gamma].into_iter().enumerate() {
        let fp = Footprint {
            offset: u64::from(i as u32 * SIZE * SIZE * 4),
            row_pitch: SIZE * 4,
            width: SIZE,
            height: SIZE,
            depth: 1,
            slice_height: 0,
        };
        list.copy_image_to_buffer(
            &back,
            fp,
            t,
            (0, 0, vk::ImageAspectFlags::COLOR),
            vk::Offset3D::default(),
        )
        .unwrap();
    }
    list.end().unwrap();
    let done = Fence::new(&s.d, 0).unwrap();
    s.d.queue(QueueKind::Graphics)
        .submit(&s.d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
    // SAFETY: the list has run.
    let texels = words(unsafe { back.mapped() }.unwrap());
    let (plain, gamma) = texels.split_at((SIZE * SIZE) as usize);
    let pic = picture(plain);
    // Inside and outside the triangle, all four samples agree: the same in either format.
    assert_eq!(at(plain, 0, 0), RED, "\n{pic}");
    assert_eq!(at(plain, 7, 7), BLUE, "\n{pic}");
    assert_eq!(at(gamma, 0, 0), RED);
    assert_eq!(at(gamma, 7, 7), BLUE);
    // On the edge the samples differ: averaged as stored, or as linear values written back as
    // sRGB.
    let mut edges = 0;
    for (&p, &g) in plain.iter().zip(gamma) {
        let (pr, gr) = (p & 0xFF, g & 0xFF);
        if pr == 0 || pr == 0xFF {
            assert_eq!(p, g);
            continue;
        }
        edges += 1;
        let covered = pr as f32 / 255.0;
        let linear = srgb_to_linear(gr as f32 / 255.0);
        assert!(
            (linear - covered).abs() < 0.02,
            "the sRGB resolve of a texel {covered} covered reads as {linear} ({p:08x}, {g:08x})"
        );
        assert!(gr > pr, "{p:08x} {g:08x}");
    }
    assert!(edges > 0, "no texel on the edge:\n{pic}");
    common::no_validation_errors(&s.d);
}
