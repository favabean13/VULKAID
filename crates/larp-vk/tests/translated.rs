//! Console programs translated by `larp-shader` for Vulkan, run on the device and checked by
//! what they write: the whole chain from GFX10 code to results.

mod common;

use std::sync::Arc;
use std::time::Duration;

use larp_shader::native::{ComputeIo, StageIo};
use larp_shader::{HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};
use larp_vk::{
    Barrier, Buffer, DescriptorHeaps, Fence, Footprint, GraphicsDesc, HeapKind, Image, ImageDesc,
    ImageView, List, PIXEL_SHIFT, Pipeline, QueueKind, RootLayout, RootShape, SHIFT_CBV, SHIFT_SRV,
    SHIFT_UAV, SamplerDesc, ShaderCode, State, View, ViewUse, vk,
};

// GFX10 encodings, as `larp-shader`'s own tests write them.
const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn s_load_dwordx8(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

/// A 2D `image_sample*` of channel R into `vdata`, the address from `vaddr` on, the texture at
/// s[16:23] and the sampler at s[24:27].
const fn image_sample_2d(op: u32, vdata: u8, vaddr: u8) -> [u32; 2] {
    [
        0x3C << 26 | op << 18 | 1 << 8 | 1 << 3,
        6 << 21 | 4 << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// A 2D `image_atomic*` returning the texel before (glc) into `vdata`, which holds the operand;
/// the texel's coordinates from `vaddr` on, the image at s[16:23].
const fn image_atomic_2d(op: u32, vdata: u8, vaddr: u8) -> [u32; 2] {
    [
        0x3C << 26 | op << 18 | 1 << 13 | 1 << 12 | 1 << 8 | 1 << 3,
        4 << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

const IMAGE_ATOMIC_ADD: u32 = 0x11;
const IMAGE_SAMPLE_L_O: u32 = 0x34;
const IMAGE_SAMPLE_LZ_O: u32 = 0x37;
const V_MOV_B32: u16 = 0x001;
const V_ADD_NC_U32: u8 = 0x25;
const V_SUB_NC_U32: u8 = 0x26;

/// A one-thread compute program: root constants in s0..s3, a UAV table in s4.
fn program(body: &[u32]) -> NativeProgram {
    // s[8:11]: the UAV's descriptor, from the table s[4:5] points at
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        postfx: Vec::new(),
    }
}

fn words(buffer: &Buffer) -> Vec<u32> {
    // SAFETY: the queue that wrote it is done, and nothing else maps it.
    unsafe { buffer.mapped() }
        .unwrap()
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

fn upload(device: &Arc<larp_vk::Device>, values: &[u32], bytes: u64) -> Buffer {
    let b = Buffer::committed(device, HeapKind::Upload, bytes).unwrap();
    // SAFETY: the buffer is new; no queue has it yet.
    let m = unsafe { b.mapped() }.unwrap();
    m.fill(0);
    for (i, v) in values.iter().enumerate() {
        m[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    b
}

#[test]
fn a_translated_compute_program_adds_and_stores() {
    // v1 = s0, v2 = s1; v0 = v1 + v2, stored at 0; v3 = v1 - v2, stored at 4
    let mut body = vec![
        vop1(V_MOV_B32, 1, 0),
        vop1(V_MOV_B32, 2, 1),
        vop2(V_ADD_NC_U32, 0, 2, 256 + 1),
    ];
    body.extend_from_slice(&buffer_store_dword(0, 8, 0));
    body.push(vop2(V_SUB_NC_U32, 3, 2, 256 + 1));
    body.extend_from_slice(&buffer_store_dword(3, 8, 4));
    let shader = larp_shader::emit::translate_native_spirv(&program(&body)).expect("translates");
    eprintln!(
        "user data {:?}, root srvs {:?}, root uavs {:?}, {} SPIR-V words",
        shader.user_data,
        shader.root_srvs,
        shader.root_uavs,
        shader.spirv.len()
    );
    let Some(d) = common::device() else { return };

    // The host's side of the binding contract (`larp_shader::emit`'s module notes).
    let heaps = DescriptorHeaps::new(&d, 4096, 16).unwrap();
    let out = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    // SAFETY: the buffer is new; no queue has it yet.
    unsafe { out.mapped() }.unwrap().fill(0xEE);
    const OUT_SLOT: u32 = 7;
    heaps.write_view(
        OUT_SLOT,
        &View::Bytes {
            buffer: out.raw,
            address: out.address,
            offset: 0,
            range: 256,
        },
    );
    // the table's list at byte 0 of t<SLOT_TABLES>: its one entry is the UAV's heap slot
    let tables = upload(&d, &[OUT_SLOT], 256);
    // no byte bias for any slot (t<SLOT_SHIFTS>)
    let shifts = upload(&d, &[], 4096 * 4);
    // the user data: two constants, then the table (its list at byte 0, times 8)
    let user_dwords = shader.user_data_dwords();
    let mut user = vec![0u32; user_dwords as usize];
    for u in &shader.user_data {
        user[u.index as usize] = match (u.slot, u.dword) {
            (0, 0) => 40,
            (0, 1) => 2,
            (0, _) => 0,
            (1, _) => 0,
            other => panic!("user data of an unknown parameter {other:?}"),
        };
    }
    let ring = upload(&d, &user, 4096);

    let views: Vec<(u8, &Buffer)> = shader
        .root_srvs
        .iter()
        .map(|&s| match s {
            larp_shader::emit::SLOT_TABLES => (s, &tables),
            larp_shader::emit::SLOT_SHIFTS => (s, &shifts),
            other => panic!("a root SRV {other} the test does not bind"),
        })
        .collect();
    let shape = RootShape {
        user_data_bytes: (user_dwords * 4).max(16),
        srvs: shader.root_srvs.clone(),
        uavs: shader.root_uavs.clone(),
        cbvs: shader.root_cbvs.clone(),
        ..Default::default()
    };
    assert!(shader.root_uavs.is_empty() && shader.root_cbvs.is_empty());
    let root = Arc::new(RootLayout::new(&d, &heaps, shape).unwrap());
    let pipeline = Pipeline::compute(&d, &root, &shader.spirv, None).unwrap();

    let mut list = List::new(&d, QueueKind::Compute).unwrap();
    list.begin().unwrap();
    list.bind(&pipeline, &heaps);
    let srvs: Vec<_> = views.iter().map(|&(s, b)| (s, b, 0, b.size)).collect();
    list.set_root(&ring, 0, &[], &srvs, &[]).unwrap();
    list.dispatch(1, 1, 1);
    list.barrier(&[Barrier::Buffer {
        buffer: &out,
        before: State::UnorderedAccess,
        after: State::Common,
    }]);
    list.end().unwrap();
    let done = Fence::new(&d, 0).unwrap();
    d.queue(QueueKind::Compute)
        .submit(&d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
    let got = words(&out);
    assert_eq!(got[0], 42, "s0 + s1");
    assert_eq!(got[1], 38, "s0 - s1");
    assert_eq!(got[2], 0xEEEE_EEEE, "nothing else written");
    common::no_validation_errors(&d);
}

/// A heap whose title slots are mapped onto the host's (`larp_shader::emit::view_map`): a
/// program that picks its UAV from the heap at title slot 5 reaches the view at the host
/// slot the map gives (7), not the one at slot 5.
#[test]
fn a_heap_index_goes_through_the_slot_map() {
    const TITLE_SLOT: u32 = 5;
    const HOST_SLOT: u32 = 7;
    // v1 = s0, v2 = s1; v0 = v1 + v2, stored at 0 of the heap's view at TITLE_SLOT
    let mut body = vec![
        vop1(V_MOV_B32, 1, 0),
        vop1(V_MOV_B32, 2, 1),
        vop2(V_ADD_NC_U32, 0, 2, 256 + 1),
    ];
    body.extend_from_slice(&buffer_store_dword(0, 8, 0));
    let mut native = program(&body);
    // s[8:11] from byte TITLE_SLOT * 32 of the heap s[4:5] points at
    let mut code: Vec<u32> = native
        .code
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    code[2] |= TITLE_SLOT * 32;
    native.code = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    native.layout[1].root = RootType::ResourceHeap;
    native.used[0].root = RootType::ResourceHeap;
    larp_shader::emit::set_view_map(true);
    let shader = larp_shader::emit::translate_native_spirv(&native);
    larp_shader::emit::set_view_map(false);
    let shader = shader.expect("translates");
    // (a raw store: the map of raw access, `SLOT_SLOTS_RAW`, which names typed buffer views'
    // raw twins)
    assert!(
        shader
            .root_srvs
            .contains(&larp_shader::emit::SLOT_SLOTS_RAW),
        "{:?}",
        shader.root_srvs
    );
    let Some(d) = common::device() else { return };

    let heaps = DescriptorHeaps::new(&d, 4096, 16).unwrap();
    let out = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    let wrong = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    for b in [&out, &wrong] {
        // SAFETY: the buffer is new; no queue has it yet.
        unsafe { b.mapped() }.unwrap().fill(0xEE);
        let slot = if std::ptr::eq(b, &out) {
            HOST_SLOT
        } else {
            TITLE_SLOT
        };
        heaps.write_view(
            slot,
            &View::Bytes {
                buffer: b.raw,
                address: b.address,
                offset: 0,
                range: 256,
            },
        );
    }
    // the map: every title slot at host slot 0 but TITLE_SLOT, at HOST_SLOT
    let mut map = vec![0u32; TITLE_SLOT as usize + 1];
    map[TITLE_SLOT as usize] = HOST_SLOT;
    let slots = upload(
        &d,
        &map,
        u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4,
    );
    let zeros = upload(&d, &[], 4096 * 4);
    let user_dwords = shader.user_data_dwords();
    let mut user = vec![0u32; user_dwords as usize];
    for u in &shader.user_data {
        user[u.index as usize] = match (u.slot, u.dword) {
            (0, 0) => 40,
            (0, 1) => 2,
            _ => 0,
        };
    }
    let ring = upload(&d, &user, 4096);
    let srvs: Vec<(u8, &Buffer, u64, u64)> = shader
        .root_srvs
        .iter()
        .map(|&s| {
            let b = if s == larp_shader::emit::SLOT_SLOTS_RAW {
                &slots
            } else {
                &zeros
            };
            (s, b, 0, b.size)
        })
        .collect();
    let shape = RootShape {
        user_data_bytes: (user_dwords * 4).max(16),
        srvs: shader.root_srvs.clone(),
        uavs: shader.root_uavs.clone(),
        cbvs: shader.root_cbvs.clone(),
        ..Default::default()
    };
    let root = Arc::new(RootLayout::new(&d, &heaps, shape).unwrap());
    let pipeline = Pipeline::compute(&d, &root, &shader.spirv, None).unwrap();
    let mut list = List::new(&d, QueueKind::Compute).unwrap();
    list.begin().unwrap();
    list.bind(&pipeline, &heaps);
    list.set_root(&ring, 0, &[], &srvs, &[]).unwrap();
    list.dispatch(1, 1, 1);
    list.barrier(&[
        Barrier::Buffer {
            buffer: &out,
            before: State::UnorderedAccess,
            after: State::Common,
        },
        Barrier::Buffer {
            buffer: &wrong,
            before: State::UnorderedAccess,
            after: State::Common,
        },
    ]);
    list.end().unwrap();
    let done = Fence::new(&d, 0).unwrap();
    d.queue(QueueKind::Compute)
        .submit(&d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
    assert_eq!(
        words(&out)[0],
        42,
        "stored through the host slot the map gives"
    );
    assert_eq!(
        words(&wrong)[0],
        0xEEEE_EEEE,
        "the host slot of the title's number is not written"
    );
    common::no_validation_errors(&d);
}

/// One thread: root constants in s0 and s1, the UAV table in s4, a table of an image `view`
/// (SRV or UAV) in s6, and with an SRV the sampler table in s2.
fn image_program(view: ResourceType, body: &[u32]) -> NativeProgram {
    let mut words = vec![s_mov_b32(3, 0x80), s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(&s_load_dwordx8(16, 6));
    words.extend_from_slice(&s_load_dwordx4(24, 2));
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    let table = |user_data, slot| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let used = |kind, dwords, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            table(4, 1),
            table(6, 2),
            table(2, 3),
        ],
        used: [
            used(ResourceType::Uav, 4, 4, 1),
            used(view, 8, 6, 2),
            used(ResourceType::Sampler, 4, 2, 3),
        ][..if view == ResourceType::Srv { 3 } else { 2 }]
            .to_vec(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 7 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        postfx: Vec::new(),
    }
}

/// Sample offsets the program computes are an operand Vulkan takes on gathers alone, so the
/// translation moves the coordinates by them in texels of the level sampled: the same texels as
/// constant offsets, on each level.
#[test]
fn translated_samples_take_offsets_known_at_run_time() {
    // v1: the offset (s1), v2, v3: u (s0) and v = 0.5, v4: level 1
    let mut body = vec![
        vop1(V_MOV_B32, 1, 1),
        vop1(V_MOV_B32, 2, 0),
        vop1(V_MOV_B32, 3, 240),
        vop1(V_MOV_B32, 4, 242),
    ];
    // level 0 with the offset from s1 into v5, level 1 into v6
    body.extend_from_slice(&image_sample_2d(IMAGE_SAMPLE_LZ_O, 5, 1));
    body.extend_from_slice(&image_sample_2d(IMAGE_SAMPLE_L_O, 6, 1));
    // level 0 with the constant offset 2 into v7
    body.push(vop1(V_MOV_B32, 1, 128 + 2));
    body.extend_from_slice(&image_sample_2d(IMAGE_SAMPLE_LZ_O, 7, 1));
    for (k, v) in [5u8, 6, 7].into_iter().enumerate() {
        body.extend_from_slice(&buffer_store_dword(v, 8, 4 * k as u16));
    }
    let shader =
        larp_shader::emit::translate_native_spirv(&image_program(ResourceType::Srv, &body))
            .expect("translates");
    let Some(d) = common::device() else { return };

    // an 8x1 R32_FLOAT texture of two levels: 10, 20 .. 80, then 100 .. 400
    let texture = Image::committed(
        &d,
        ImageDesc {
            dim: vk::ImageType::TYPE_2D,
            format: vk::Format::R32_SFLOAT,
            width: 8,
            height: 1,
            depth_or_layers: 1,
            mips: 2,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: false,
            depth_stencil: false,
            unordered_access: false,
            shader_resource: true,
        },
    )
    .unwrap();
    let level0: Vec<u32> = (1..=8).map(|n| (10.0 * n as f32).to_bits()).collect();
    let level1: Vec<u32> = (1..=4).map(|n| (100.0 * n as f32).to_bits()).collect();
    let texels = upload(&d, &[level0, vec![0; 120], level1].concat(), 1024);
    let srv = std::sync::Arc::new(ImageView::whole(&texture, 0, ViewUse::Sampled).unwrap());
    let sampler = SamplerDesc {
        filter: 0,
        ..Default::default()
    };
    // u at the first texel's center, the offset 2
    let constants = [0.0625f32.to_bits(), 2];
    let out = run_image_program(
        &d,
        &shader,
        View::Sampled(srv.clone()),
        Some(&sampler),
        constants,
        |list| {
            list.barrier(&[Barrier::Image {
                image: &texture,
                before: State::Undefined,
                after: State::CopyDest,
                mips: None,
                layers: None,
            }]);
            for (mip, offset, width) in [(0, 0, 8), (1, 512, 4)] {
                let footprint = Footprint {
                    offset,
                    row_pitch: 256,
                    width,
                    height: 1,
                    depth: 1,
                    slice_height: 0,
                };
                let at = vk::Offset3D::default();
                list.copy_buffer_to_image(
                    &texture,
                    (mip, 0, vk::ImageAspectFlags::COLOR),
                    at,
                    &texels,
                    footprint,
                )
                .unwrap();
            }
            list.barrier(&[Barrier::Image {
                image: &texture,
                before: State::CopyDest,
                after: State::ShaderResource,
                mips: None,
                layers: None,
            }]);
        },
    );
    let got: Vec<f32> = out[..3].iter().map(|&w| f32::from_bits(w)).collect();
    assert_eq!(
        got,
        [30.0, 300.0, 30.0],
        "level 0 and 1 two texels on, and the constant offset"
    );
    common::no_validation_errors(&d);
}

/// Runs `shader` (of [`image_program`]) once: `prepare` records what comes first, the image
/// table holds `view` and the sampler table the sampler of `sampler`, the root constants are
/// `constants`. The words the program wrote.
fn run_image_program(
    d: &Arc<larp_vk::Device>,
    shader: &larp_shader::emit::HostShader,
    view: View,
    sampler: Option<&SamplerDesc>,
    constants: [u32; 2],
    prepare: impl FnOnce(&mut List),
) -> Vec<u32> {
    let heaps = DescriptorHeaps::new(d, 4096, 16).unwrap();
    let out = Buffer::committed(d, HeapKind::Readback, 256).unwrap();
    // SAFETY: the buffer is new; no queue has it yet.
    unsafe { out.mapped() }.unwrap().fill(0xEE);
    const OUT_SLOT: u32 = 7;
    const IMAGE_SLOT: u32 = 9;
    const SAMPLER_SLOT: u32 = 3;
    heaps.write_view(
        OUT_SLOT,
        &View::Bytes {
            buffer: out.raw,
            address: out.address,
            offset: 0,
            range: 256,
        },
    );
    heaps.write_view(IMAGE_SLOT, &view);
    if let Some(desc) = sampler {
        heaps.write_sampler(SAMPLER_SLOT, d.sampler(desc).unwrap());
    }
    // the UAV table's list at byte 0, the image table's at byte 16
    let tables = upload(d, &[OUT_SLOT, 0, 0, 0, IMAGE_SLOT], 256);
    let shifts = upload(d, &[], 4096 * 4);
    let mut user = vec![0u32; shader.user_data_dwords() as usize];
    for u in &shader.user_data {
        user[u.index as usize] = match (u.slot, u.dword) {
            (0, k @ 0..2) => constants[k as usize],
            (0, _) | (1, _) => 0,
            (2, _) => 16 * 8,
            // a sampler table: its first descriptor's index times 16
            (3, _) => SAMPLER_SLOT * 16,
            other => panic!("user data of an unknown parameter {other:?}"),
        };
    }
    let ring = upload(d, &user, 4096);
    let srvs: Vec<_> = shader
        .root_srvs
        .iter()
        .map(|&s| match s {
            larp_shader::emit::SLOT_TABLES => (s, &tables, 0, tables.size),
            larp_shader::emit::SLOT_SHIFTS => (s, &shifts, 0, shifts.size),
            other => panic!("a root SRV {other} the test does not bind"),
        })
        .collect();
    let shape = RootShape {
        user_data_bytes: (shader.user_data_dwords() * 4).max(16),
        srvs: shader.root_srvs.clone(),
        uavs: shader.root_uavs.clone(),
        cbvs: shader.root_cbvs.clone(),
        ..Default::default()
    };
    let root = Arc::new(RootLayout::new(d, &heaps, shape).unwrap());
    let pipeline = Pipeline::compute(d, &root, &shader.spirv, None).unwrap();

    let mut list = List::new(d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    prepare(&mut list);
    list.bind(&pipeline, &heaps);
    list.set_root(&ring, 0, &[], &srvs, &[]).unwrap();
    list.dispatch(1, 1, 1);
    list.barrier(&[Barrier::Buffer {
        buffer: &out,
        before: State::UnorderedAccess,
        after: State::Common,
    }]);
    list.end().unwrap();
    let done = Fence::new(d, 0).unwrap();
    d.queue(QueueKind::Graphics)
        .submit(d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
    words(&out)
}

/// Image atomics address an image declared with the format Vulkan wants of them (`R32ui` here):
/// each returns the texel before it, and the image keeps their sum.
#[test]
fn translated_image_atomics_add() {
    // v1, v2: texel (1, 0); v5 = 5 then 7 added there, the values before back in v5 and v6
    let mut body = vec![
        vop1(V_MOV_B32, 1, 128 + 1),
        vop1(V_MOV_B32, 2, 128),
        vop1(V_MOV_B32, 5, 0),
        vop1(V_MOV_B32, 6, 1),
    ];
    body.extend_from_slice(&image_atomic_2d(IMAGE_ATOMIC_ADD, 5, 1));
    body.extend_from_slice(&image_atomic_2d(IMAGE_ATOMIC_ADD, 6, 1));
    // image_load v7, v[1:2]: the sum
    body.extend_from_slice(&[0x3C << 26 | 1 << 12 | 1 << 8 | 1 << 3, 4 << 16 | 7 << 8 | 1]);
    for (k, v) in [5u8, 6, 7].into_iter().enumerate() {
        body.extend_from_slice(&buffer_store_dword(v, 8, 4 * k as u16));
    }
    let shader =
        larp_shader::emit::translate_native_spirv(&image_program(ResourceType::Uav, &body))
            .expect("translates");
    let Some(d) = common::device() else { return };
    let texture = Image::committed(
        &d,
        ImageDesc {
            dim: vk::ImageType::TYPE_2D,
            format: vk::Format::R32_UINT,
            width: 4,
            height: 1,
            depth_or_layers: 1,
            mips: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: false,
            depth_stencil: false,
            unordered_access: true,
            shader_resource: false,
        },
    )
    .unwrap();
    let uav = std::sync::Arc::new(ImageView::whole(&texture, 0, ViewUse::Storage).unwrap());
    let texels = upload(&d, &[100, 200, 300, 400], 256);
    let out = run_image_program(
        &d,
        &shader,
        View::Storage(uav.clone()),
        None,
        [5, 7],
        |list| {
            list.barrier(&[Barrier::Image {
                image: &texture,
                before: State::Undefined,
                after: State::CopyDest,
                mips: None,
                layers: None,
            }]);
            let footprint = Footprint {
                offset: 0,
                row_pitch: 256,
                width: 4,
                height: 1,
                depth: 1,
                slice_height: 0,
            };
            list.copy_buffer_to_image(
                &texture,
                (0, 0, vk::ImageAspectFlags::COLOR),
                vk::Offset3D::default(),
                &texels,
                footprint,
            )
            .unwrap();
            list.barrier(&[Barrier::Image {
                image: &texture,
                before: State::CopyDest,
                after: State::UnorderedAccess,
                mips: None,
                layers: None,
            }]);
        },
    );
    assert_eq!(
        out[..3],
        [200, 205, 212],
        "the values before each add, then the sum"
    );
    common::no_validation_errors(&d);
}

/// A translated pixel program: its user data at the pixel stage's binding, its target 0 the
/// color from its four root constants, drawn over the target behind a vertex program of its own.
#[test]
fn a_translated_pixel_program_draws_its_constants() {
    use common::target::*;
    // v0..v3 = s0..s3; exp mrt0 v0, v1, v2, v3 done vm
    let mut words: Vec<u32> = (0..4u8).map(|i| vop1(V_MOV_B32, i, u16::from(i))).collect();
    words.extend_from_slice(&[
        0xF800_0000 | 1 << 12 | 1 << 11 | 0xF,
        3 << 24 | 2 << 16 | 1 << 8,
    ]);
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 4,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: Vec::new(),
        // v0, v1: the perspective barycentrics at the pixel's center
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 2,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        postfx: Vec::new(),
    };
    let shader = larp_shader::emit::translate_native_spirv(&native).expect("translates");
    assert!(
        shader.root_srvs.is_empty() && shader.root_uavs.is_empty() && shader.root_cbvs.is_empty()
    );
    let Some(mut s) = setup() else { return };
    let d = s.d.clone();
    let root = Arc::new(
        RootLayout::new(
            &d,
            &s.heaps,
            RootShape {
                user_data_bytes: 32,
                pixel_user_data_bytes: (shader.user_data_dwords() * 4).next_multiple_of(16),
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let pipeline = Pipeline::graphics(
        &d,
        &root,
        &GraphicsDesc {
            vertex: Some(code(include_bytes!("shaders/fullscreen.vs.spv"))),
            pixel: Some(ShaderCode {
                spirv: &shader.spirv,
                wave_size: None,
            }),
            targets: &[s.target.desc.format],
            ..Default::default()
        },
    )
    .unwrap();
    // the four constants: opaque green
    let user = ring(&d, &[([0.0, 1.0, 0.0, 1.0], 0.0)]);
    s.list.set_targets(&[Some(&s.rtv)], None);
    s.whole_viewport();
    s.list.bind(&pipeline, &s.heaps);
    s.list.set_root(&user, 0, &[], &[], &[]).unwrap();
    s.list.draw(3, 1, 0, 0);
    let (d, texels) = s.finish();
    assert!(texels.iter().all(|&t| t == GREEN), "{}", picture(&texels));
    common::no_validation_errors(&d);
}

/// Every VALU, VOPC, SALU and MUBUF opcode the translator takes, alone after an image load, and
/// every MIMG opcode on a sampled and on a storage image: each translation makes a compute
/// pipeline on the device with no validation message, so every capability the SPIR-V declares is
/// one the device enables, and its bindings are the root layout's.
#[test]
fn every_translated_op_makes_a_pipeline() {
    // image_load v5, v[1:2] of the image at s[16:23]; the op; buffer_store_dword v0
    let load = [0x3C << 26 | 1 << 12 | 1 << 8 | 1 << 3, 4 << 16 | 5 << 8 | 1];
    let mut programs: Vec<(String, ResourceType, Vec<u32>)> = Vec::new();
    let mut with_load = |name: String, body: &[u32]| {
        // v0 = 0, v1, v2 = s0, s1 (in a pixel program they would be the barycentrics otherwise)
        let mut words = vec![
            vop1(V_MOV_B32, 0, 128),
            vop1(V_MOV_B32, 1, 0),
            vop1(V_MOV_B32, 2, 1),
        ];
        words.extend_from_slice(&load);
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8, 0));
        programs.push((name, ResourceType::Srv, words));
    };
    for op in 0..0x80u16 {
        with_load(format!("vop1 {op:#x}"), &[vop1(op, 0, 256 + 5)]);
    }
    for op in 0..0x40u8 {
        with_load(format!("vop2 {op:#x}"), &[vop2(op, 0, 3, 256 + 5)]);
    }
    for op in 0x140..0x400u32 {
        let vop3 = [0x35 << 26 | op << 16, 3 << 18 | 2 << 9 | (256 + 5)];
        with_load(format!("vop3 {op:#x}"), &vop3);
    }
    for op in 0..0x100u32 {
        let vopc = 0x7C00_0000 | op << 17 | 3 << 9 | (256 + 5);
        with_load(format!("vopc {op:#x}"), &[vopc, vop2(0x01, 0, 5, 256 + 3)]);
    }
    for op in 0..0x40u32 {
        let sop2 = 0x8000_0000 | op << 23 | 12 << 16 | 1 << 8;
        with_load(format!("sop2 {op:#x}"), &[sop2, vop1(V_MOV_B32, 0, 12)]);
    }
    for op in 0..0x50u32 {
        let sop1 = 0xBE80_0000 | 12 << 16 | op << 8;
        with_load(format!("sop1 {op:#x}"), &[sop1, vop1(V_MOV_B32, 0, 12)]);
    }
    for op in 0..0x80u32 {
        let mubuf = [
            0x38 << 26 | op << 18 | 1 << 14 | 16,
            0x80 << 24 | 2 << 16 | 5 << 8 | 1,
        ];
        with_load(
            format!("mubuf {op:#x}"),
            &[mubuf[0], mubuf[1], vop1(V_MOV_B32, 0, 256 + 5)],
        );
    }
    for op in 0..0x80u32 {
        for (view, sampler) in [(ResourceType::Srv, 6u32 << 21), (ResourceType::Uav, 0)] {
            let mimg = [
                0x3C << 26 | op << 18 | 1 << 13 | 1 << 8 | 1 << 3,
                sampler | 4 << 16 | 5 << 8 | 1,
            ];
            let mut words = vec![
                vop1(V_MOV_B32, 1, 0),
                vop1(V_MOV_B32, 2, 1),
                vop1(V_MOV_B32, 3, 128),
            ];
            words.extend_from_slice(&mimg);
            words.push(vop1(V_MOV_B32, 0, 256 + 5));
            words.extend_from_slice(&buffer_store_dword(0, 8, 0));
            programs.push((format!("mimg {op:#x} {view:?}"), view, words));
        }
    }
    let shaders: Vec<_> = programs
        .iter()
        .filter_map(|(name, view, body)| {
            let shader =
                larp_shader::emit::translate_native_spirv(&image_program(*view, body)).ok()?;
            Some((name, shader))
        })
        .collect();
    // the same as pixel programs exporting v0 to target 0, behind a vertex program of their own
    let pixels: Vec<_> = programs
        .iter()
        .filter_map(|(name, view, body)| {
            let native = as_pixel(image_program(*view, body));
            let shader = larp_shader::emit::translate_native_spirv(&native).ok()?;
            Some((name, shader))
        })
        .collect();
    eprintln!(
        "{} and {} of {} programs translate",
        shaders.len(),
        pixels.len(),
        programs.len()
    );
    let Some(d) = common::device() else { return };
    let heaps = DescriptorHeaps::new(&d, 4096, 16).unwrap();
    let mut failed = Vec::new();
    for (name, shader) in &shaders {
        let before = d.validation_errors();
        let shape = RootShape {
            user_data_bytes: (shader.user_data_dwords() * 4).max(16),
            srvs: shader.root_srvs.clone(),
            uavs: shader.root_uavs.clone(),
            cbvs: shader.root_cbvs.clone(),
            ..Default::default()
        };
        let made = RootLayout::new(&d, &heaps, shape)
            .and_then(|root| Pipeline::compute(&d, &Arc::new(root), &shader.spirv, None));
        if let Err(e) = made {
            failed.push(format!("{name}: {e}"));
        } else if d.validation_errors() != before {
            failed.push(format!("{name}: validation messages (above)"));
        }
    }
    let vertex = common::target::code(include_bytes!("shaders/fullscreen.vs.spv"));
    for (name, shader) in &pixels {
        let before = d.validation_errors();
        // the pixel stage's root views, PIXEL_SHIFT on
        let pushed = shader
            .root_srvs
            .iter()
            .map(|&r| {
                (
                    PIXEL_SHIFT + SHIFT_SRV + u32::from(r),
                    vk::DescriptorType::STORAGE_BUFFER,
                )
            })
            .chain(shader.root_uavs.iter().map(|&r| {
                (
                    PIXEL_SHIFT + SHIFT_UAV + u32::from(r),
                    vk::DescriptorType::STORAGE_BUFFER,
                )
            }))
            .chain(shader.root_cbvs.iter().map(|&r| {
                (
                    PIXEL_SHIFT + SHIFT_CBV + u32::from(r),
                    vk::DescriptorType::UNIFORM_BUFFER,
                )
            }))
            .collect();
        let shape = RootShape {
            user_data_bytes: 16,
            pixel_user_data_bytes: (shader.user_data_dwords() * 4).next_multiple_of(16).max(16),
            pushed,
            ..Default::default()
        };
        let made = RootLayout::new(&d, &heaps, shape).and_then(|root| {
            let desc = GraphicsDesc {
                vertex: Some(vertex),
                pixel: Some(ShaderCode {
                    spirv: &shader.spirv,
                    wave_size: None,
                }),
                targets: &[vk::Format::R8G8B8A8_UNORM],
                ..Default::default()
            };
            Pipeline::graphics(&d, &Arc::new(root), &desc)
        });
        if let Err(e) = made {
            failed.push(format!("pixel {name}: {e}"));
        } else if d.validation_errors() != before {
            failed.push(format!("pixel {name}: validation messages (above)"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// `native` (of [`image_program`]) as a pixel program that exports v0 to target 0 at its end.
fn as_pixel(mut native: NativeProgram) -> NativeProgram {
    native.stage = HwStage::Ps;
    // v0, v1: the perspective barycentrics at the pixel's center
    native.io = StageIo::Ps {
        inputs: Vec::new(),
        input_addr: 2,
        db_shader_control: 0,
        patches: Vec::new(),
    };
    native.code.truncate(native.code.len() - 4);
    // exp mrt0 v0, v0, v0, v0 done vm; s_endpgm
    for w in [0xF800_0000 | 1 << 12 | 1 << 11 | 0xF, 0, S_ENDPGM] {
        native.code.extend_from_slice(&u32::to_le_bytes(w));
    }
    native
}

/// An `image_*` of channel R on the image at s[16:23] (the sampler at s[24:27] for samples): data
/// in `vdata`, the address from `vaddr` on, `dim` GFX10's (0 1D, 1 2D, 2 3D).
const fn image_op(op: u32, dim: u32, vdata: u8, vaddr: u8) -> [u32; 2] {
    [
        0x3C << 26 | op << 18 | 1 << 8 | dim << 3,
        6 << 21 | 4 << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// An `image_store` of v[`vdata`:`vdata`+3] (all channels) to the image at s[16:23], the address
/// from `vaddr` on.
const fn image_store(dim: u32, vdata: u8, vaddr: u8) -> [u32; 2] {
    let [w0, w1] = image_op(0x08, dim, vdata, vaddr);
    [w0 | 0xF << 8, w1]
}

const IMAGE_LOAD: u32 = 0x00;
const IMAGE_SAMPLE_LZ: u32 = 0x27;

/// A one-level texture of `width` x `height` x `depth` texels of 32 bits (`depth` slices of a 3D
/// one, else 1D or 2D by `height`) and the texels of `texel(x, y, z)`, laid out for
/// [`fill_volume`].
fn volume(
    d: &Arc<larp_vk::Device>,
    format: vk::Format,
    (width, height, depth): (u32, u32, u32),
    unordered: bool,
    texel: impl Fn(u32, u32, u32) -> u32,
) -> (Image, Buffer, Footprint) {
    let dim = match (height, depth) {
        (1, 1) => vk::ImageType::TYPE_1D,
        (_, 1) => vk::ImageType::TYPE_2D,
        _ => vk::ImageType::TYPE_3D,
    };
    let image = Image::committed(
        d,
        ImageDesc {
            dim,
            format,
            width,
            height,
            depth_or_layers: depth,
            mips: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            render_target: false,
            depth_stencil: false,
            unordered_access: unordered,
            shader_resource: !unordered,
        },
    )
    .unwrap();
    // rows of 256 bytes, `height` rows a slice
    let footprint = Footprint {
        offset: 0,
        row_pitch: 256,
        width,
        height,
        depth,
        slice_height: height,
    };
    let mut words = vec![0u32; (64 * height * depth) as usize];
    for z in 0..depth {
        for y in 0..height {
            for x in 0..width {
                words[(64 * (z * height + y) + x) as usize] = texel(x, y, z);
            }
        }
    }
    let bytes = 4 * words.len() as u64;
    (image, upload(d, &words, bytes), footprint)
}

/// Records the copy of `texels` into `image`, which then waits in `after`.
fn fill_volume(
    list: &mut List,
    image: &Image,
    texels: &Buffer,
    footprint: Footprint,
    after: State,
) {
    list.barrier(&[Barrier::Image {
        image,
        before: State::Undefined,
        after: State::CopyDest,
        mips: None,
        layers: None,
    }]);
    list.copy_buffer_to_image(
        image,
        (0, 0, vk::ImageAspectFlags::COLOR),
        vk::Offset3D::default(),
        texels,
        footprint,
    )
    .unwrap();
    list.barrier(&[Barrier::Image {
        image,
        before: State::CopyDest,
        after,
        mips: None,
        layers: None,
    }]);
}

/// `image`'s texels (left in [`State::UnorderedAccess`]) as `footprint` lays them out.
fn read_volume(d: &Arc<larp_vk::Device>, image: &Image, footprint: Footprint) -> Vec<u32> {
    let bytes = 256 * u64::from(footprint.height * footprint.depth);
    let out = Buffer::committed(d, HeapKind::Readback, bytes).unwrap();
    let mut list = List::new(d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    list.barrier(&[Barrier::Image {
        image,
        before: State::UnorderedAccess,
        after: State::CopySource,
        mips: None,
        layers: None,
    }]);
    list.copy_image_to_buffer(
        &out,
        footprint,
        image,
        (0, 0, vk::ImageAspectFlags::COLOR),
        vk::Offset3D::default(),
    )
    .unwrap();
    list.barrier(&[Barrier::Buffer {
        buffer: &out,
        before: State::CopyDest,
        after: State::Common,
    }]);
    list.end().unwrap();
    let done = Fence::new(d, 0).unwrap();
    d.queue(QueueKind::Graphics)
        .submit(d, &[list.raw], &[], &[(&done, 1)])
        .unwrap();
    assert!(done.wait(1, Some(Duration::from_secs(30))).unwrap());
    words(&out)
}

/// Samples of 1D and 3D textures (a title's tone curves and colour cubes) read the texel at their
/// coordinates, each on its own axis.
#[test]
fn translated_samples_of_1d_and_3d_textures_read_their_texels() {
    // v1: u (s0); 1D: the sample into v5
    let mut body = vec![vop1(V_MOV_B32, 1, 0)];
    body.extend_from_slice(&image_op(IMAGE_SAMPLE_LZ, 0, 5, 1));
    body.extend_from_slice(&buffer_store_dword(5, 8, 0));
    let one = larp_shader::emit::translate_native_spirv(&image_program(ResourceType::Srv, &body))
        .expect("translates");
    // v1, v2, v3: u (s0), v (s1), w = 0.5; 3D: the sample into v5
    let mut body = vec![
        vop1(V_MOV_B32, 1, 0),
        vop1(V_MOV_B32, 2, 1),
        vop1(V_MOV_B32, 3, 240),
    ];
    body.extend_from_slice(&image_op(IMAGE_SAMPLE_LZ, 2, 5, 1));
    body.extend_from_slice(&buffer_store_dword(5, 8, 0));
    let three = larp_shader::emit::translate_native_spirv(&image_program(ResourceType::Srv, &body))
        .expect("translates");
    let Some(d) = common::device() else { return };
    let sampler = SamplerDesc {
        filter: 0,
        ..Default::default()
    };
    let float = |v: u32| (v as f32).to_bits();

    // 8 texels, 10 .. 80; u at the third texel's center
    let (texture, texels, footprint) =
        volume(&d, vk::Format::R32_SFLOAT, (8, 1, 1), false, |x, _, _| {
            float(10 * (x + 1))
        });
    let srv = Arc::new(ImageView::whole(&texture, 0, ViewUse::Sampled).unwrap());
    let out = run_image_program(
        &d,
        &one,
        View::Sampled(srv.clone()),
        Some(&sampler),
        [0.3125f32.to_bits(), 0],
        |list| fill_volume(list, &texture, &texels, footprint, State::ShaderResource),
    );
    assert_eq!(f32::from_bits(out[0]), 30.0, "the 1D texture's third texel");

    // 4x4x4 texels, x + 10y + 100z; (u, v, w) in texel (1, 3, 2)
    let (texture, texels, footprint) =
        volume(&d, vk::Format::R32_SFLOAT, (4, 4, 4), false, |x, y, z| {
            float(x + 10 * y + 100 * z)
        });
    let srv = Arc::new(ImageView::whole(&texture, 0, ViewUse::Sampled).unwrap());
    let out = run_image_program(
        &d,
        &three,
        View::Sampled(srv.clone()),
        Some(&sampler),
        [0.375f32.to_bits(), 0.875f32.to_bits()],
        |list| fill_volume(list, &texture, &texels, footprint, State::ShaderResource),
    );
    assert_eq!(
        f32::from_bits(out[0]),
        231.0,
        "the 3D texture's texel (1, 3, 2)"
    );
    common::no_validation_errors(&d);
}

/// Loads and stores of 1D and 3D storage images (how a title makes its tone curves and colour
/// cubes) reach the texel at their coordinates.
#[test]
fn translated_loads_and_stores_of_1d_and_3d_images_reach_their_texels() {
    // 1D: the load of texel 3 into v5, s0 (v6) stored at texel 5 (v12)
    let mut body = vec![
        vop1(V_MOV_B32, 1, 128 + 3),
        vop1(V_MOV_B32, 12, 128 + 5),
        vop1(V_MOV_B32, 6, 0),
    ];
    body.extend_from_slice(&image_op(IMAGE_LOAD, 0, 5, 1));
    body.extend_from_slice(&image_store(0, 6, 12));
    body.extend_from_slice(&buffer_store_dword(5, 8, 0));
    let one = larp_shader::emit::translate_native_spirv(&image_program(ResourceType::Uav, &body))
        .expect("translates");
    // 3D: the load of texel (1, 3, 2) into v5, s0 (v6) stored at texel (2, 1, 3) (v[12:14])
    let mut body = vec![
        vop1(V_MOV_B32, 1, 128 + 1),
        vop1(V_MOV_B32, 2, 128 + 3),
        vop1(V_MOV_B32, 3, 128 + 2),
        vop1(V_MOV_B32, 12, 128 + 2),
        vop1(V_MOV_B32, 13, 128 + 1),
        vop1(V_MOV_B32, 14, 128 + 3),
        vop1(V_MOV_B32, 6, 0),
    ];
    body.extend_from_slice(&image_op(IMAGE_LOAD, 2, 5, 1));
    body.extend_from_slice(&image_store(2, 6, 12));
    body.extend_from_slice(&buffer_store_dword(5, 8, 0));
    let three = larp_shader::emit::translate_native_spirv(&image_program(ResourceType::Uav, &body))
        .expect("translates");
    let Some(d) = common::device() else { return };

    let (image, texels, footprint) =
        volume(&d, vk::Format::R32_UINT, (8, 1, 1), true, |x, _, _| {
            100 * (x + 1)
        });
    let uav = Arc::new(ImageView::whole(&image, 0, ViewUse::Storage).unwrap());
    let out = run_image_program(
        &d,
        &one,
        View::Storage(uav.clone()),
        None,
        [4242, 0],
        |list| fill_volume(list, &image, &texels, footprint, State::UnorderedAccess),
    );
    assert_eq!(out[0], 400, "the 1D image's texel 3");
    let texels = read_volume(&d, &image, footprint);
    assert_eq!(
        texels[..8],
        [100, 200, 300, 400, 500, 4242, 700, 800],
        "the store at texel 5 alone"
    );

    let texel = |x: u32, y: u32, z: u32| x + 10 * y + 100 * z;
    let (image, upload, footprint) = volume(&d, vk::Format::R32_UINT, (4, 4, 4), true, texel);
    let uav = Arc::new(ImageView::whole(&image, 0, ViewUse::Storage).unwrap());
    let out = run_image_program(
        &d,
        &three,
        View::Storage(uav.clone()),
        None,
        [4242, 0],
        |list| fill_volume(list, &image, &upload, footprint, State::UnorderedAccess),
    );
    assert_eq!(out[0], 231, "the 3D image's texel (1, 3, 2)");
    let texels = read_volume(&d, &image, footprint);
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                let want = if (x, y, z) == (2, 1, 3) {
                    4242
                } else {
                    texel(x, y, z)
                };
                assert_eq!(
                    texels[(64 * (4 * z + y) + x) as usize],
                    want,
                    "texel ({x}, {y}, {z})"
                );
            }
        }
    }
    common::no_validation_errors(&d);
}
