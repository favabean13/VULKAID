//! Graphics pipelines drawn into render targets and read back: the orientation D3D12's clip
//! space keeps on Vulkan, winding and culling, depth and stencil, vertex input from several
//! slots with instancing, strips cut by the all-ones index, blending, and mesh programs.
//!
//! The programs are HLSL in `shaders/`, compiled to SPIR-V with DXC:
//! `dxc -spirv -fspv-target-env=vulkan1.3 -T <vs_6_0|ps_6_0|ms_6_5> -E main X.hlsl -Fo X.spv`.

mod common;

use larp_vk::{
    Barrier, Blend, Buffer, DepthStencil, Footprint, GraphicsDesc, HeapKind, ImageView, Pipeline,
    Rasterizer, State, StencilFace, TargetBlend, VertexInput, ViewUse, Viewport, format, vk,
};

use common::target::*;

#[test]
fn a_triangle_lands_where_d3d12_puts_it_and_faces_front() {
    let Some(mut s) = setup() else { return };
    let rgba8 = s.target.desc.format;
    let pipeline = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(triangle_vs()),
            pixel: Some(color_ps()),
            targets: &[rgba8],
            // culls back faces, as D3D12's default: a triangle clockwise on the screen is front
            ..Default::default()
        },
    )
    .unwrap();
    let user = ring(&s.d, &[([1.0, 0.0, 0.0, 1.0], 0.5)]);
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    s.list.draw(3, 1, 0, 0);
    let (d, texels) = s.finish();
    let pic = picture(&texels);
    // y is down from the top in D3D12's viewport, up in its clip space: the top-left half
    assert_eq!(at(&texels, 0, 0), RED, "\n{pic}");
    assert_eq!(at(&texels, 6, 0), RED, "\n{pic}");
    assert_eq!(at(&texels, 0, 6), RED, "\n{pic}");
    assert_eq!(at(&texels, 7, 7), BLUE, "\n{pic}");
    assert_eq!(at(&texels, 6, 6), BLUE, "\n{pic}");
    assert_eq!(texels.iter().filter(|&&t| t == RED).count(), 28, "\n{pic}");
    common::no_validation_errors(&d);
}

#[test]
fn depth_and_stencil_tests_keep_what_is_nearer_and_marked() {
    let Some(mut s) = setup() else { return };
    let rgba8 = s.target.desc.format;
    let ds_format = format::depth(&s.d, 45).unwrap();
    let ds = image(&s.d, ds_format, true);
    let dsv = ImageView::whole(&ds, 0, ViewUse::Depth).unwrap();
    s.list.barrier(&[Barrier::Image {
        image: &ds,
        before: State::Undefined,
        after: State::DepthWrite,
        mips: None,
        layers: None,
    }]);
    s.list.clear_depth(&dsv, Some(1.0), Some(0), &[]);
    let replace = StencilFace {
        pass: vk::StencilOp::REPLACE,
        ..Default::default()
    };
    let equal = StencilFace {
        compare: vk::CompareOp::EQUAL,
        ..Default::default()
    };
    let targets = [rgba8];
    let desc = |stencil: StencilFace| GraphicsDesc {
        vertex: Some(triangle_vs()),
        pixel: Some(color_ps()),
        targets: &targets,
        depth_format: ds_format,
        depth_stencil: DepthStencil {
            stencil_test: true,
            front: stencil,
            back: stencil,
            ..Default::default()
        },
        ..Default::default()
    };
    let marks = Pipeline::graphics(&s.d, &s.root, &desc(replace)).unwrap();
    let marked_only = Pipeline::graphics(&s.d, &s.root, &desc(equal)).unwrap();
    let user = ring(
        &s.d,
        &[
            ([1.0, 0.0, 0.0, 1.0], 0.25),
            ([0.0, 1.0, 0.0, 1.0], 0.5),
            ([1.0, 1.0, 1.0, 1.0], 0.1),
            ([1.0, 1.0, 0.0, 1.0], 0.1),
        ],
    );
    let l = &mut s.list;
    l.set_targets(&[Some(&s.rtv)], Some((&dsv, false)));
    s.whole_viewport();
    let l = &mut s.list;
    // red at 0.25, marking the stencil 1
    l.bind(&marks, &s.heaps);
    l.set_stencil_ref(1);
    l.set_root(&user, 0, &[], &[], &[]).unwrap();
    l.draw(3, 1, 0, 0);
    // green at 0.5: behind
    l.set_root(&user, 256, &[], &[], &[]).unwrap();
    l.draw(3, 1, 0, 0);
    // white at 0.1 where the stencil is 0: nowhere it would draw
    l.bind(&marked_only, &s.heaps);
    l.set_stencil_ref(0);
    l.set_root(&user, 512, &[], &[], &[]).unwrap();
    l.draw(3, 1, 0, 0);
    // yellow at 0.1 where it is 1, in the left half's viewport only
    l.set_stencil_ref(1);
    l.set_viewports(&[Viewport {
        width: (SIZE / 2) as f32,
        height: SIZE as f32,
        max_depth: 1.0,
        ..Default::default()
    }]);
    l.set_root(&user, 768, &[], &[], &[]).unwrap();
    l.draw(3, 1, 0, 0);
    let (d, texels) = s.finish();
    let pic = picture(&texels);
    assert_eq!(at(&texels, 0, 0), YELLOW, "\n{pic}");
    assert_eq!(at(&texels, 6, 0), RED, "\n{pic}");
    assert_eq!(at(&texels, 7, 7), BLUE, "\n{pic}");
    assert!(
        !texels.iter().any(|&t| t == GREEN || t == 0xFFFF_FFFF),
        "\n{pic}"
    );
    drop(dsv);
    drop(ds);
    common::no_validation_errors(&d);
}

/// The depth a flat triangle at 0.25 leaves in a target of DXGI format `dxgi` with a constant
/// bias of `bias`, read back as written (`None` where the device lacks the format or exact
/// bias).
fn biased_depth(dxgi: u32, bias: i32) -> Option<u32> {
    let mut s = setup()?;
    if !s.d.caps.depth_bias_exact {
        eprintln!("skipped: no exact depth bias");
        return None;
    }
    let ds_format = format::depth(&s.d, dxgi)?;
    let ds = image(&s.d, ds_format, true);
    let dsv = ImageView::whole(&ds, 0, ViewUse::Depth).unwrap();
    let back = Buffer::committed(&s.d, HeapKind::Readback, 256 * u64::from(SIZE)).unwrap();
    let targets = [s.target.desc.format];
    let pipeline = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(triangle_vs()),
            pixel: Some(color_ps()),
            targets: &targets,
            depth_format: ds_format,
            rasterizer: Rasterizer {
                depth_bias: bias,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let user = ring(&s.d, &[([1.0, 0.0, 0.0, 1.0], 0.25)]);
    let barrier = |before, after| Barrier::Image {
        image: &ds,
        before,
        after,
        mips: None,
        layers: None,
    };
    s.list
        .barrier(&[barrier(State::Undefined, State::DepthWrite)]);
    s.list.clear_depth(&dsv, Some(1.0), None, &[]);
    s.list.set_targets(&[Some(&s.rtv)], Some((&dsv, false)));
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    s.list.draw(3, 1, 0, 0);
    s.list
        .barrier(&[barrier(State::DepthWrite, State::CopySource)]);
    let footprint = Footprint {
        offset: 0,
        row_pitch: 256,
        width: SIZE,
        height: SIZE,
        depth: 1,
        slice_height: 0,
    };
    let depth = vk::ImageAspectFlags::DEPTH;
    s.list
        .copy_image_to_buffer(
            &back,
            footprint,
            &ds,
            (0, 0, depth),
            vk::Offset3D::default(),
        )
        .unwrap();
    let (d, texels) = s.finish();
    assert_eq!(at(&texels, 0, 0), RED, "\n{}", picture(&texels));
    // SAFETY: the copy is done and nothing else maps the buffer.
    let bytes = unsafe { back.mapped() }.unwrap();
    let texel = if ds_format == vk::Format::D16_UNORM {
        u32::from(u16::from_le_bytes([bytes[0], bytes[1]]))
    } else {
        u32::from_le_bytes(bytes[..4].try_into().unwrap())
    };
    drop(dsv);
    drop(ds);
    common::no_validation_errors(&d);
    Some(texel)
}

#[test]
fn constant_depth_bias_is_counted_in_the_formats_least_step() {
    // D32: 0.25's exponent is -2, so a step is 2^-25 and 64 of them 2^-19.
    if let Some(t) = biased_depth(40, 64) {
        let want = 0.25f32 + 2f32.powi(-19);
        assert_eq!(f32::from_bits(t), want, "{} for {want}", f32::from_bits(t));
    }
    // D16: a step is 2^-16.
    if let Some(t) = biased_depth(55, 300) {
        let want = ((0.25 + 300.0 / 65536.0) * 65535.0f64).round() as u32;
        assert_eq!(t, want);
    }
}

#[test]
fn vertex_slots_instances_cut_strips_and_blending() {
    let Some(mut s) = setup() else { return };
    let rgba8 = s.target.desc.format;
    // slot 0: a strip over the left half; slot 1, per instance: a color and a shift
    let corners: [[f32; 2]; 4] = [[-1.0, 1.0], [0.0, 1.0], [-1.0, -1.0], [0.0, -1.0]];
    let vertices: Vec<u8> = corners
        .iter()
        .flatten()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    let mut instances = Vec::new();
    for (color, shift) in [([100u8, 0, 0, 255], 0.0f32), ([0, 100, 0, 255], 1.0)] {
        instances.extend_from_slice(&color);
        instances.extend(shift.to_le_bytes());
        instances.extend(0.0f32.to_le_bytes());
    }
    // drawn twice: the second strip after the cut
    let indices: Vec<u8> = [0u16, 1, 2, 3, 0xFFFF, 0, 1, 2, 3]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let (vb, ib, inst) = (
        upload(&s.d, &vertices),
        upload(&s.d, &indices),
        upload(&s.d, &instances),
    );
    let inputs = [
        VertexInput {
            location: 0,
            slot: 0,
            format: format::resource(16).unwrap(),
            offset: 0,
            per_instance: false,
            step_rate: 0,
        },
        VertexInput {
            location: 1,
            slot: 1,
            format: format::resource(28).unwrap(),
            offset: 0,
            per_instance: true,
            step_rate: 1,
        },
        VertexInput {
            location: 2,
            slot: 1,
            format: format::resource(16).unwrap(),
            offset: 4,
            per_instance: true,
            step_rate: 1,
        },
    ];
    let add = TargetBlend {
        enable: true,
        src: vk::BlendFactor::ONE,
        dst: vk::BlendFactor::ONE,
        src_alpha: vk::BlendFactor::ONE,
        dst_alpha: vk::BlendFactor::ONE,
        ..Default::default()
    };
    let pipeline = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(code(include_bytes!("shaders/inputs.vs.spv"))),
            pixel: Some(code(include_bytes!("shaders/inputs.ps.spv"))),
            inputs: &inputs,
            strip_cut: true,
            targets: &[rgba8],
            blend: Blend {
                targets: [add; 8],
                ..Default::default()
            },
            depth_stencil: DepthStencil {
                depth_test: false,
                ..Default::default()
            },
            rasterizer: larp_vk::Rasterizer {
                cull: vk::CullModeFlags::NONE,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let user = ring(&s.d, &[([0.0; 4], 0.0)]);
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    let l = &mut s.list;
    l.bind(&pipeline, &s.heaps);
    l.set_root(&user, 0, &[], &[], &[]).unwrap();
    l.set_vertex_buffers(0, &[Some((&vb, 0, vb.size, 8)), Some((&inst, 0, 24, 12))]);
    l.set_index_buffer(Some((&ib, 0, vk::IndexType::UINT16)));
    l.set_topology(vk::PrimitiveTopology::TRIANGLE_STRIP);
    l.draw_indexed(9, 2, 0, 0, 0);
    let (d, texels) = s.finish();
    let pic = picture(&texels);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let want = if x < SIZE / 2 {
                0xFFFF_00C8 // red 200 over the clear's blue
            } else {
                0xFFFF_C800 // green 200
            };
            assert_eq!(
                at(&texels, x, y),
                want,
                "({x}, {y}): {:#x}\n{pic}",
                at(&texels, x, y)
            );
        }
    }
    common::no_validation_errors(&d);
}

#[test]
fn a_mesh_program_draws_as_the_vertex_one_does() {
    let Some(mut s) = setup() else { return };
    if !s.d.caps.mesh_shader {
        eprintln!("skipped: the device has no mesh programs");
        return;
    }
    let rgba8 = s.target.desc.format;
    let pipeline = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            mesh: Some(code(include_bytes!("shaders/triangle.ms.spv"))),
            pixel: Some(color_ps()),
            targets: &[rgba8],
            ..Default::default()
        },
    )
    .unwrap();
    let user = ring(&s.d, &[([1.0, 0.0, 0.0, 1.0], 0.5)]);
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    s.list.draw_mesh(1, 1, 1);
    let (d, texels) = s.finish();
    let pic = picture(&texels);
    assert_eq!(at(&texels, 0, 0), RED, "\n{pic}");
    assert_eq!(at(&texels, 7, 7), BLUE, "\n{pic}");
    assert_eq!(texels.iter().filter(|&&t| t == RED).count(), 28, "\n{pic}");
    assert!(!d.pipeline_cache_data().unwrap().is_empty());
    common::no_validation_errors(&d);
}

#[test]
fn a_pixel_program_reads_a_mesh_programs_per_primitive_outputs() {
    let Some(mut s) = setup() else { return };
    if !s.d.caps.mesh_shader {
        eprintln!("skipped: the device has no mesh programs");
        return;
    }
    let rgba8 = s.target.desc.format;
    // The mesh program writes each triangle's color per primitive at Location 16; the pixel
    // program reads it as an ordinary input at Location 1 (the pipeline links them).
    let pipeline = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            mesh: Some(code(include_bytes!("shaders/prims.ms.spv"))),
            pixel: Some(code(include_bytes!("shaders/prims.ps.spv"))),
            targets: &[rgba8],
            ..Default::default()
        },
    )
    .unwrap();
    let user = ring(&s.d, &[([1.0, 0.0, 0.0, 1.0], 0.5)]);
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    s.list.draw_mesh(1, 1, 1);
    let (d, texels) = s.finish();
    let pic = picture(&texels);
    assert_eq!(at(&texels, 0, 0), RED, "\n{pic}");
    assert_eq!(at(&texels, 7, 7), GREEN, "\n{pic}");
    assert_eq!(texels.iter().filter(|&&t| t == RED).count(), 28, "\n{pic}");
    assert_eq!(
        texels.iter().filter(|&&t| t == GREEN).count(),
        36,
        "\n{pic}"
    );
    common::no_validation_errors(&d);
}

#[test]
fn draw_state_outlives_pipeline_and_pass_changes() {
    let Some(mut s) = setup() else { return };
    let rgba8 = s.target.desc.format;
    let targets = [rgba8];
    let vertex = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(triangle_vs()),
            pixel: Some(color_ps()),
            targets: &targets,
            ..Default::default()
        },
    )
    .unwrap();
    let mesh = s.d.caps.mesh_shader.then(|| {
        Pipeline::graphics(
            &s.d,
            &s.root,
            &GraphicsDesc {
                mesh: Some(code(include_bytes!("shaders/triangle.ms.spv"))),
                pixel: Some(color_ps()),
                targets: &targets,
                ..Default::default()
            },
        )
        .unwrap()
    });
    let user = ring(
        &s.d,
        &[
            ([1.0, 0.0, 0.0, 1.0], 0.5),
            ([0.0, 1.0, 0.0, 1.0], 0.5),
            ([1.0, 1.0, 0.0, 1.0], 0.5),
        ],
    );
    let left = Viewport {
        width: (SIZE / 2) as f32,
        height: SIZE as f32,
        max_depth: 1.0,
        ..Default::default()
    };
    s.whole_viewport();
    let l = &mut s.list;
    l.set_targets(&[Some(&s.rtv)], None);
    // red, in the left half
    l.set_viewports(&[left]);
    l.bind(&vertex, &s.heaps);
    l.set_root(&user, 0, &[], &[], &[]).unwrap();
    l.draw(3, 1, 0, 0);
    // a new pass, green from the mesh pipeline with the views set before either
    l.set_targets(&[Some(&s.rtv)], None);
    if let Some(mesh) = &mesh {
        l.bind(mesh, &s.heaps);
        l.set_root(&user, 256, &[], &[], &[]).unwrap();
        l.draw_mesh(1, 1, 1);
    }
    // yellow from the vertex pipeline again, the same viewport set again (no change)
    l.set_viewports(&[left]);
    l.bind(&vertex, &s.heaps);
    l.set_root(&user, 512, &[], &[], &[]).unwrap();
    l.draw(3, 1, 0, 0);
    let (d, texels) = s.finish();
    let pic = picture(&texels);
    assert_eq!(at(&texels, 0, 0), YELLOW, "\n{pic}");
    assert_eq!(at(&texels, 6, 0), BLUE, "\n{pic}");
    assert_eq!(at(&texels, 7, 7), BLUE, "\n{pic}");
    assert!(!texels.iter().any(|&t| t == RED || t == GREEN), "\n{pic}");
    common::no_validation_errors(&d);
}

#[test]
fn a_destroyed_rings_user_data_set_is_written_again_for_the_next_ring() {
    // Vulkan may give a new buffer the handle of one destroyed: the user data set made for the
    // old ring must not be found for the new one, whose draw would read the old one's freed
    // memory (the menu's panel, drawn from a new upload buffer each frame, flickered so).
    let Some(mut s) = setup() else { return };
    let rgba8 = s.target.desc.format;
    let pipeline = Pipeline::graphics(
        &s.d,
        &s.root,
        &GraphicsDesc {
            vertex: Some(triangle_vs()),
            pixel: Some(color_ps()),
            targets: &[rgba8],
            ..Default::default()
        },
    )
    .unwrap();
    let draw = |s: &mut Setup, user: &Buffer| {
        s.list.set_targets(&[Some(&s.rtv)], None);
        s.whole_viewport();
        s.list.bind(&pipeline, &s.heaps);
        s.list.set_root(user, 0, &[], &[], &[]).unwrap();
        s.list.draw(3, 1, 0, 0);
    };
    let red = ring(&s.d, &[([1.0, 0.0, 0.0, 1.0], 0.5)]);
    draw(&mut s, &red);
    let red_set = s.root.user_set(red.raw).unwrap();
    s.list.end().unwrap();
    let done = larp_vk::Fence::new(&s.d, 0).unwrap();
    s.d.queue(larp_vk::QueueKind::Graphics)
        .submit(&s.d, &[s.list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(
        done.wait(1, Some(std::time::Duration::from_secs(30)))
            .unwrap()
    );
    drop(red);
    // The red ring's set is spare: the next ring's, written for it (the drivers that give a
    // destroyed buffer's handle again would otherwise find it, still reading the red ring; the
    // validation layer gives each buffer a handle of its own, so it is asked for this way).
    let green = ring(&s.d, &[([0.0, 1.0, 0.0, 1.0], 0.5)]);
    assert_eq!(s.root.user_set(green.raw).unwrap(), red_set);
    s.list.begin().unwrap();
    draw(&mut s, &green);
    let (d, texels) = s.finish();
    let pic = picture(&texels);
    assert_eq!(at(&texels, 0, 0), GREEN, "\n{pic}");
    common::no_validation_errors(&d);
}
