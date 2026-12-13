//! Samplers made from D3D12 descriptions and sampled through the heap, typed buffer views,
//! occlusion and timestamp queries resolved into buffers, and indirect draws and dispatches with
//! and without count buffers.
//!
//! The programs are HLSL in `shaders/`, compiled to SPIR-V with DXC:
//! `dxc -spirv -fspv-target-env=vulkan1.3 -T <vs_6_0|ps_6_0|cs_6_0> -E main X.hlsl -Fo X.spv`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::target::*;
use larp_vk::{
    Barrier, Buffer, BufferView, DescriptorHeaps, Device, Fence, Footprint, GraphicsDesc, HeapKind,
    Image, ImageDesc, ImageView, Indirect, List, Pipeline, QueryHeap, QueryKind, QueueKind,
    RootLayout, RootShape, SamplerDesc, State, View, ViewUse, vk,
};

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Runs `list` (ended here) on the graphics queue and waits.
fn run(d: &Arc<Device>, list: &mut List) {
    list.end().unwrap();
    let done = Fence::new(d, 0).unwrap();
    d.queue(QueueKind::Graphics)
        .submit(d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
}

/// The words of a readback buffer whose list has run.
fn read(b: &Buffer) -> Vec<u32> {
    // SAFETY: the list that wrote it has run, and nothing else maps it.
    words(unsafe { b.mapped() }.unwrap())
}

const WHITE: u32 = 0xFFFF_FFFF;

#[test]
fn samplers_are_made_once_and_sample_through_the_heap() {
    let Some(mut s) = setup() else { return };
    let d = s.d.clone();
    // point filtering, the border past the edge, opaque white there
    let border = SamplerDesc {
        filter: 0,
        address: [4; 3],
        border: [1.0; 4],
        ..Default::default()
    };
    let sampler = d.sampler(&border).unwrap();
    assert_eq!(
        sampler,
        d.sampler(&border).unwrap(),
        "one sampler a description"
    );
    assert_ne!(sampler, d.sampler(&SamplerDesc::default()).unwrap());
    // comparison, minimum and maximum, anisotropy, mirror once, a border color of its own
    for desc in [
        SamplerDesc {
            filter: 0x95,
            comparison: 2,
            ..Default::default()
        },
        SamplerDesc {
            filter: 0x115,
            ..Default::default()
        },
        SamplerDesc {
            filter: 0x195,
            ..Default::default()
        },
        SamplerDesc {
            filter: 0x55,
            max_anisotropy: 16,
            address: [5, 2, 1],
            ..Default::default()
        },
        SamplerDesc {
            address: [4; 3],
            border: [0.25, 0.5, 0.75, 1.0],
            ..Default::default()
        },
    ] {
        d.sampler(&desc).unwrap();
    }

    // a texture of two texels, red then green
    let rgba8 = s.target.desc.format;
    let texture = Image::committed(
        &d,
        ImageDesc {
            dim: vk::ImageType::TYPE_2D,
            format: rgba8,
            width: 2,
            height: 1,
            depth_or_layers: 1,
            mips: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: false,
            depth_stencil: false,
            unordered_access: false,
            shader_resource: true,
        },
    )
    .unwrap();
    let srv = std::sync::Arc::new(ImageView::whole(&texture, 0, ViewUse::Sampled).unwrap());
    let texels = upload(&d, &bytes_of(&[RED, GREEN]));
    s.list.barrier(&[Barrier::Image {
        image: &texture,
        before: State::Undefined,
        after: State::CopyDest,
        mips: None,
        layers: None,
    }]);
    s.list
        .copy_buffer_to_image(
            &texture,
            (0, 0, vk::ImageAspectFlags::COLOR),
            vk::Offset3D::default(),
            &texels,
            Footprint {
                offset: 0,
                row_pitch: 256,
                width: 2,
                height: 1,
                depth: 1,
                slice_height: 0,
            },
        )
        .unwrap();
    s.list.barrier(&[Barrier::Image {
        image: &texture,
        before: State::CopyDest,
        after: State::ShaderResource,
        mips: None,
        layers: None,
    }]);
    s.heaps.write_view(0, &View::Sampled(srv.clone()));
    s.heaps.write_sampler(1, sampler);

    let pipeline = Pipeline::graphics(
        &d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(code(include_bytes!("shaders/fullscreen.vs.spv"))),
            pixel: Some(code(include_bytes!("shaders/sample.ps.spv"))),
            targets: &[rgba8],
            ..Default::default()
        },
    )
    .unwrap();
    let user = ring(&d, &[([0.0; 4], 0.0)]);
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    s.list.draw(3, 1, 0, 0);
    let (d, texels) = s.finish();
    for y in 0..SIZE {
        let row: Vec<u32> = (0..SIZE).map(|x| at(&texels, x, y)).collect();
        assert_eq!(
            row,
            [RED, RED, GREEN, GREEN, WHITE, WHITE, WHITE, WHITE],
            "row {y}"
        );
    }
    common::no_validation_errors(&d);
}

/// A device, heaps and a root with 16 bytes of user data, for compute.
fn compute() -> Option<(Arc<Device>, DescriptorHeaps, Arc<RootLayout>, List)> {
    let d = common::device()?;
    let heaps = DescriptorHeaps::new(&d, 16, 4).unwrap();
    let shape = RootShape {
        user_data_bytes: 16,
        ..Default::default()
    };
    let root = Arc::new(RootLayout::new(&d, &heaps, shape).unwrap());
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    Some((d, heaps, root, list))
}

#[test]
fn typed_buffer_views_read_and_write_formats() {
    let Some((d, heaps, root, mut list)) = compute() else {
        return;
    };
    let input = [0x0403_0201, 0x0807_0605, 0xFF00_0000, 0x00FF_00FF];
    let from = upload(&d, &bytes_of(&input));
    let to = Buffer::committed(&d, HeapKind::Default, 256).unwrap();
    let back = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    let srv = std::sync::Arc::new(
        BufferView::new(&from, vk::Format::R8G8B8A8_UNORM, 0, 16, false).unwrap(),
    );
    let uav = std::sync::Arc::new(BufferView::new(&to, vk::Format::R32_UINT, 0, 16, true).unwrap());
    heaps.write_view(0, &View::UniformTexel(srv.clone()));
    heaps.write_view(1, &View::StorageTexel(uav.clone()));
    let program = words(include_bytes!("shaders/texel.cs.spv"));
    let pipeline = Pipeline::compute(&d, &root, &program, None).unwrap();
    let user = upload(&d, &[0; 16]);
    list.barrier(&[Barrier::Buffer {
        buffer: &to,
        before: State::Common,
        after: State::UnorderedAccess,
    }]);
    list.bind(&pipeline, &heaps);
    list.set_root(&user, 0, &[], &[], &[]).unwrap();
    list.dispatch(1, 1, 1);
    list.barrier(&[Barrier::Buffer {
        buffer: &to,
        before: State::UnorderedAccess,
        after: State::CopySource,
    }]);
    list.copy_buffer(&back, 0, &to, 0, 16);
    run(&d, &mut list);
    let expected: Vec<u32> = input.iter().map(|w| w.wrapping_add(1)).collect();
    assert_eq!(read(&back)[..4], expected[..]);
    drop((srv, uav));
    common::no_validation_errors(&d);
}

#[test]
fn queries_count_samples_and_stamp_times() {
    let Some(mut s) = setup() else { return };
    let d = s.d.clone();
    assert!(d.timestamp_frequency() > 0);
    let occlusion = QueryHeap::new(&d, QueryKind::Occlusion, 4).unwrap();
    let binary = QueryHeap::new(&d, QueryKind::BinaryOcclusion, 1).unwrap();
    let stamps = QueryHeap::new(&d, QueryKind::Timestamp, 2).unwrap();
    let results = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    let rgba8 = s.target.desc.format;
    let pipeline = Pipeline::graphics(
        &d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(triangle_vs()),
            pixel: Some(color_ps()),
            targets: &[rgba8],
            ..Default::default()
        },
    )
    .unwrap();
    let user = ring(&d, &[([1.0, 0.0, 0.0, 1.0], 0.5)]);
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    let l = &mut s.list;
    l.end_query(&stamps, 0);
    l.begin_query(&occlusion, 0);
    l.draw(3, 1, 0, 0);
    l.end_query(&occlusion, 0);
    // nothing drawn
    l.begin_query(&occlusion, 1);
    l.end_query(&occlusion, 1);
    l.begin_query(&binary, 0);
    l.draw(3, 1, 0, 0);
    l.end_query(&binary, 0);
    l.end_query(&stamps, 1);
    l.resolve_queries(&occlusion, 0, 2, &results, 0);
    l.resolve_queries(&binary, 0, 1, &results, 16);
    l.resolve_queries(&stamps, 0, 2, &results, 24);
    // the first again, after its resolve, as D3D12 allows
    l.begin_query(&occlusion, 0);
    l.draw(3, 1, 0, 0);
    l.end_query(&occlusion, 0);
    l.resolve_queries(&occlusion, 0, 1, &results, 40);
    let before = d.clock_calibration();
    let (d, _) = s.finish();
    let after = d.clock_calibration();
    let r: Vec<u64> = read(&results)
        .chunks_exact(2)
        .map(|w| u64::from(w[0]) | (u64::from(w[1]) << 32))
        .collect();
    assert_eq!(r[0], 28, "the triangle's samples");
    assert_eq!(r[1], 0, "nothing drawn");
    assert_ne!(r[2], 0, "some drawn");
    assert!(
        r[4] >= r[3] && r[3] != 0,
        "timestamps {} then {}",
        r[3],
        r[4]
    );
    assert_eq!(r[5], 28, "the query used again");
    // The card's clock read with the CPU's, around the list: its timestamps between.
    match (before, after) {
        (Some((card0, cpu0)), Some((card1, cpu1))) => {
            assert!(cpu1 > cpu0, "the CPU's clock {cpu0} then {cpu1}");
            assert!(
                card0 <= r[3] && r[4] <= card1,
                "timestamps {} and {} outside the calibrations {card0} and {card1}",
                r[3],
                r[4]
            );
        }
        _ => eprintln!("no calibrated timestamps"),
    }
    common::no_validation_errors(&d);
}

#[test]
fn indirect_draws_take_their_counts() {
    let Some(mut s) = setup() else { return };
    let d = s.d.clone();
    // a draw at 0, an indexed draw at 16, a mesh dispatch at 48; counts 0 and 5 at 64 and 68
    let mut args = [0u32; 18];
    args[..4].copy_from_slice(&[3, 1, 0, 0]);
    args[4..9].copy_from_slice(&[3, 1, 0, 0, 0]);
    args[12..15].copy_from_slice(&[1, 1, 1]);
    args[16] = 0;
    args[17] = 5;
    let args = upload(&d, &bytes_of(&args));
    let indices = upload(&d, &bytes_of(&[0x0001_0000, 2]));
    let rgba8 = s.target.desc.format;
    let pipeline = Pipeline::graphics(
        &d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(triangle_vs()),
            pixel: Some(color_ps()),
            targets: &[rgba8],
            ..Default::default()
        },
    )
    .unwrap();
    // green where nothing should be drawn, red where something should
    let user = ring(
        &d,
        &[([0.0, 1.0, 0.0, 1.0], 0.5), ([1.0, 0.0, 0.0, 1.0], 0.5)],
    );
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list
        .set_index_buffer(Some((&indices, 0, vk::IndexType::UINT16)));
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    s.list
        .execute_indirect(Indirect::Draw, 16, 1, &args, 0, Some((&args, 64)))
        .unwrap();
    s.list.set_root(&user, 256, &[], &[], &[]).unwrap();
    s.list
        .execute_indirect(Indirect::DrawIndexed, 20, 1, &args, 16, Some((&args, 68)))
        .unwrap();
    s.list
        .execute_indirect(Indirect::Draw, 16, 1, &args, 0, None)
        .unwrap();
    // (kept until the list has run, as D3D12 asks)
    let mesh = d.caps.mesh_shader.then(|| {
        Pipeline::graphics(
            &d,
            &s.root,
            &GraphicsDesc {
                mesh: Some(code(include_bytes!("shaders/triangle.ms.spv"))),
                pixel: Some(color_ps()),
                targets: &[rgba8],
                ..Default::default()
            },
        )
        .unwrap()
    });
    if let Some(mesh) = &mesh {
        s.list.bind(mesh, &s.heaps);
        s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
        s.list
            .execute_indirect(Indirect::Mesh, 12, 1, &args, 48, Some((&args, 64)))
            .unwrap();
        s.list.set_root(&user, 256, &[], &[], &[]).unwrap();
        s.list
            .execute_indirect(Indirect::Mesh, 12, 1, &args, 48, None)
            .unwrap();
    }
    let (d, texels) = s.finish();
    let pic = picture(&texels);
    assert_eq!(texels.iter().filter(|&&t| t == RED).count(), 28, "\n{pic}");
    assert!(!texels.contains(&GREEN), "\n{pic}");
    common::no_validation_errors(&d);
}

#[test]
fn indirect_dispatches_take_their_counts() {
    let Some((d, heaps, root, mut list)) = compute() else {
        return;
    };
    // four records 16 bytes apart (wider than a record), then counts 2 and 9
    let mut args = [0u32; 18];
    for (i, groups) in [2, 3, 5, 7].into_iter().enumerate() {
        args[i * 4..i * 4 + 3].copy_from_slice(&[groups, 1, 1]);
    }
    args[16] = 2;
    args[17] = 9;
    let args = upload(&d, &bytes_of(&args));
    let counters = Buffer::committed(&d, HeapKind::Default, 3 * 256).unwrap();
    let back = Buffer::committed(&d, HeapKind::Readback, 3 * 256).unwrap();
    for slot in 0..3 {
        heaps.write_view(
            slot,
            &View::Bytes {
                buffer: counters.raw,
                address: counters.address,
                offset: u64::from(slot) * 256,
                range: 4,
            },
        );
    }
    let mut user = vec![0u8; 3 * 256];
    for slot in 0..3u32 {
        user[slot as usize * 256..][..4].copy_from_slice(&slot.to_le_bytes());
    }
    let user = upload(&d, &user);
    let program = words(include_bytes!("shaders/count.cs.spv"));
    let pipeline = Pipeline::compute(&d, &root, &program, None).unwrap();
    list.barrier(&[Barrier::Buffer {
        buffer: &counters,
        before: State::Common,
        after: State::CopyDest,
    }]);
    list.fill(&counters, 0, 3 * 256, 0);
    list.barrier(&[Barrier::Buffer {
        buffer: &counters,
        before: State::CopyDest,
        after: State::UnorderedAccess,
    }]);
    list.bind(&pipeline, &heaps);
    for (slot, count) in [(0, Some(64)), (1, None), (2, Some(68))] {
        list.set_root(&user, slot * 256, &[], &[], &[]).unwrap();
        list.execute_indirect(
            Indirect::Dispatch,
            16,
            4,
            &args,
            0,
            count.map(|at| (&args, at)),
        )
        .unwrap();
    }
    list.barrier(&[Barrier::Buffer {
        buffer: &counters,
        before: State::UnorderedAccess,
        after: State::CopySource,
    }]);
    list.copy_buffer(&back, 0, &counters, 0, 3 * 256);
    run(&d, &mut list);
    let w = read(&back);
    assert_eq!(
        [w[0], w[64], w[128]],
        [2 + 3, 2 + 3 + 5 + 7, 2 + 3 + 5 + 7],
        "the first two records; all four; all four (the count past the most)"
    );
    common::no_validation_errors(&d);
}
