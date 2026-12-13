//! Ray-tracing structures built from D3D12 descriptions and found by ray queries: bottom levels
//! of indexed triangles, top levels of D3D12 instance descriptions, structures read from the
//! view heap and as root SRVs, compaction, clones and updates in place.
//!
//! The programs are HLSL in `shaders/`, compiled to SPIR-V with DXC:
//! `dxc -spirv -fspv-target-env=vulkan1.3 -T cs_6_5 -E main [-D ROOT] rays.cs.hlsl -Fo X.spv`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::target::{upload, words};
use larp_vk::{
    Barrier, Buffer, BuildInputs, CopyMode, DescriptorHeaps, Device, Fence, Geometry, HeapKind,
    Level, List, Pipeline, PrebuildInfo, QueueKind, RootLayout, RootShape, State, Structure,
    Triangles, View,
};

/// Two triangles in the plane z = 1 over the square (0, 0)..(2, 2): the first below its
/// diagonal x + y = 2, the second above it; both clockwise seen from below (+z ahead, +y up).
const SQUARE: [[f32; 3]; 4] = [
    [0.0, 0.0, 1.0],
    [0.0, 2.0, 1.0],
    [2.0, 0.0, 1.0],
    [2.0, 2.0, 1.0],
];
const INDICES: [u16; 6] = [0, 1, 2, 1, 3, 2];

const PREFER_FAST_TRACE: u32 = 0x4;
const ALLOW_UPDATE: u32 = 0x1;
const ALLOW_COMPACTION: u32 = 0x2;
const PERFORM_UPDATE: u32 = 0x20;
const OPAQUE: u32 = 0x1;

const MISS: [u32; 4] = [u32::MAX; 4];

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// The square's vertices moved by `dz`, and its indices.
fn square(d: &Arc<Device>, dz: f32) -> (Buffer, Buffer) {
    let v: Vec<f32> = SQUARE
        .iter()
        .flat_map(|p| [p[0], p[1], p[2] + dz])
        .collect();
    let i: Vec<u8> = INDICES.iter().flat_map(|i| i.to_le_bytes()).collect();
    (upload(d, &f32s(&v)), upload(d, &i))
}

fn triangles(vertices: &Buffer, indices: &Buffer) -> [Geometry; 1] {
    [Geometry::Triangles(Triangles {
        flags: OPAQUE,
        transform: 0,
        index_format: 57,
        vertex_format: 6,
        index_count: 6,
        vertex_count: 4,
        indices: indices.address,
        vertices: vertices.address,
        vertex_stride: 12,
    })]
}

/// `D3D12_RAYTRACING_INSTANCE_DESC`s: each `(instance ID, translation, bottom level)`.
fn instances(d: &Arc<Device>, of: &[(u32, [f32; 3], u64)]) -> Buffer {
    let mut bytes = Vec::new();
    for &(id, [x, y, z], bottom) in of {
        bytes.extend(f32s(&[
            1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, z,
        ]));
        bytes.extend((id | 0xFF << 24).to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(bottom.to_le_bytes());
    }
    upload(d, &bytes)
}

/// A structure of `size` bytes in a buffer of its own, at 256 bytes in.
fn structure(d: &Arc<Device>, size: u64, level: Level) -> (Buffer, Structure) {
    let buffer = Buffer::committed(d, HeapKind::Default, size + 256).unwrap();
    let s = Structure::new(&buffer, 256, size, level).unwrap();
    assert_eq!(
        s.address,
        buffer.address + 256,
        "a structure's address is its range's"
    );
    (buffer, s)
}

struct Rays {
    d: Arc<Device>,
    heaps: DescriptorHeaps,
    root: Arc<RootLayout>,
    list: List,
    scratch: Buffer,
}

fn rays() -> Option<Rays> {
    let d = common::device()?;
    if !d.caps.ray_query {
        eprintln!("skipped: the device has no ray queries");
        return None;
    }
    let heaps = DescriptorHeaps::new(&d, 16, 4).unwrap();
    let shape = RootShape {
        user_data_bytes: 64,
        structures: vec![0],
        ..Default::default()
    };
    let root = Arc::new(RootLayout::new(&d, &heaps, shape).unwrap());
    let mut list = List::new(&d, QueueKind::Graphics).unwrap();
    list.begin().unwrap();
    let scratch = Buffer::committed(&d, HeapKind::Default, 4 << 20).unwrap();
    Some(Rays {
        d,
        heaps,
        root,
        list,
        scratch,
    })
}

impl Rays {
    /// Scratch for the `n`th build of a list.
    fn scratch(&self, n: u64) -> u64 {
        (self.scratch.address + n * (1 << 20)).next_multiple_of(256)
    }

    fn run(&mut self) {
        self.list.end().unwrap();
        let done = Fence::new(&self.d, 0).unwrap();
        self.d
            .queue(QueueKind::Graphics)
            .submit(&self.d, &[self.list.raw], &[], &[(&done, 1)])
            .unwrap();
        assert!(done.wait(1, Some(Duration::from_secs(60))).unwrap());
        self.list.begin().unwrap();
    }

    /// Rays along +z from `origins` through `top` (from the heap, or as a root SRV): what each
    /// hit.
    fn trace(
        &mut self,
        top: &std::sync::Arc<Structure>,
        origins: [[f32; 3]; 4],
        root_srv: bool,
    ) -> Vec<[u32; 4]> {
        let d = self.d.clone();
        let hits = Buffer::committed(&d, HeapKind::Default, 256).unwrap();
        let back = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
        let user: Vec<f32> = origins
            .iter()
            .flat_map(|o| [o[0], o[1], o[2], 0.0])
            .collect();
        let user = upload(&d, &f32s(&user));
        self.heaps.write_view(0, &View::Structure(top.clone()));
        self.heaps.write_view(
            1,
            &View::Bytes {
                buffer: hits.raw,
                address: hits.address,
                offset: 0,
                range: 64,
            },
        );
        let program = if root_srv {
            words(include_bytes!("shaders/rays.root.cs.spv"))
        } else {
            words(include_bytes!("shaders/rays.cs.spv"))
        };
        let pipeline = Pipeline::compute(&d, &self.root, &program, None).unwrap();
        let l = &mut self.list;
        l.barrier(&[
            Barrier::Uav,
            Barrier::Buffer {
                buffer: &hits,
                before: State::Common,
                after: State::UnorderedAccess,
            },
        ]);
        l.bind(&pipeline, &self.heaps);
        l.set_root(&user, 0, &[], &[], &[]).unwrap();
        if root_srv {
            l.set_root_structures(&[(0, top.as_ref())]).unwrap();
        }
        l.dispatch(1, 1, 1);
        l.barrier(&[Barrier::Buffer {
            buffer: &hits,
            before: State::UnorderedAccess,
            after: State::CopySource,
        }]);
        l.copy_buffer(&back, 0, &hits, 0, 64);
        self.run();
        // SAFETY: the list has run; nothing else maps the buffer.
        let w = words(unsafe { back.mapped() }.unwrap());
        w[..16]
            .chunks_exact(4)
            .map(|h| h.try_into().unwrap())
            .collect()
    }

    /// A top level of `of`, built.
    fn top(
        &mut self,
        of: &[(u32, [f32; 3], u64)],
        scratch: u64,
    ) -> (Buffer, Buffer, std::sync::Arc<Structure>) {
        let d = self.d.clone();
        let records = instances(&d, of);
        let inputs = BuildInputs::Top {
            flags: PREFER_FAST_TRACE,
            instances: records.address,
            count: of.len() as u32,
            pointers: false,
        };
        let info = d.prebuild(&inputs).unwrap();
        let (buffer, top) = structure(&d, info.result, Level::Top);
        let scratch = self.scratch(scratch);
        self.list.barrier(&[Barrier::Uav]);
        self.list
            .build_structure(&top, &inputs, None, scratch, None)
            .unwrap();
        (records, buffer, std::sync::Arc::new(top))
    }
}

fn hit(id: u32, t: f32, primitive: u32) -> [u32; 4] {
    [id, t.to_bits(), 1, primitive]
}

#[test]
fn rays_find_instances_of_built_structures() {
    let Some(mut r) = rays() else { return };
    let d = r.d.clone();
    let (vertices, indices) = square(&d, 0.0);
    let geometries = triangles(&vertices, &indices);
    let inputs = BuildInputs::Bottom {
        flags: PREFER_FAST_TRACE,
        geometries: &geometries,
    };
    let info = d.prebuild(&inputs).unwrap();
    assert!(info.result > 0 && info.result.is_multiple_of(256) && info.scratch > 0);
    let (_b, bottom) = structure(&d, info.result, Level::Bottom);
    let scratch = r.scratch(0);
    r.list
        .build_structure(&bottom, &inputs, None, scratch, None)
        .unwrap();
    let (_i, _t, top) = r.top(
        &[
            (7, [0.0; 3], bottom.address),
            (9, [10.0, 0.0, 1.0], bottom.address),
        ],
        1,
    );
    let origins = [
        [0.5, 0.5, 0.0],
        [3.0, 3.0, 0.0],
        [10.5, 0.5, 0.0],
        [1.5, 0.75, 0.0],
    ];
    let expected = vec![hit(7, 1.0, 0), MISS, hit(9, 2.0, 0), hit(7, 1.0, 1)];
    assert_eq!(
        r.trace(&top, origins, false),
        expected,
        "from the view heap"
    );
    assert_eq!(r.trace(&top, origins, true), expected, "as a root SRV");
    common::no_validation_errors(&d);
}

#[test]
fn structures_compact_clone_and_update_in_place() {
    let Some(mut r) = rays() else { return };
    let d = r.d.clone();
    let (vertices, indices) = square(&d, 0.0);
    let geometries = triangles(&vertices, &indices);
    let flags = ALLOW_UPDATE | ALLOW_COMPACTION;
    let inputs = BuildInputs::Bottom {
        flags,
        geometries: &geometries,
    };
    let info: PrebuildInfo = d.prebuild(&inputs).unwrap();
    let (_b, bottom) = structure(&d, info.result, Level::Bottom);
    let sizes = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    let scratch = r.scratch(0);
    r.list
        .build_structure(&bottom, &inputs, None, scratch, Some((&sizes, 8)))
        .unwrap();
    r.run();
    // SAFETY: the list has run; nothing else maps the buffer.
    let compacted = {
        let w = words(unsafe { sizes.mapped() }.unwrap());
        u64::from(w[2]) | u64::from(w[3]) << 32
    };
    assert!(
        compacted > 0 && compacted <= info.result,
        "compacted {compacted} of {}",
        info.result
    );

    // a compacted copy and a clone, then the first moved 5 further away in place
    let (_c, small) = structure(&d, compacted, Level::Bottom);
    let (_k, clone) = structure(&d, info.result, Level::Bottom);
    r.list
        .copy_structure(&small, &bottom, CopyMode::Compact)
        .unwrap();
    r.list
        .copy_structure(&clone, &bottom, CopyMode::Clone)
        .unwrap();
    r.list.barrier(&[Barrier::Uav]);
    let (moved, moved_indices) = square(&d, 5.0);
    let geometries = triangles(&moved, &moved_indices);
    let update = BuildInputs::Bottom {
        flags: flags | PERFORM_UPDATE,
        geometries: &geometries,
    };
    assert!(d.prebuild(&update).unwrap().update_scratch > 0);
    let scratch = r.scratch(1);
    r.list
        .build_structure(&bottom, &update, None, scratch, None)
        .unwrap();
    let (_i, _t, top) = r.top(
        &[
            (1, [0.0; 3], small.address),
            (2, [10.0, 0.0, 0.0], clone.address),
            (3, [20.0, 0.0, 0.0], bottom.address),
        ],
        2,
    );
    let hits = r.trace(
        &top,
        [
            [0.5, 0.5, 0.0],
            [10.5, 0.5, 0.0],
            [20.5, 0.5, 0.0],
            [3.0, 3.0, 0.0],
        ],
        false,
    );
    assert_eq!(hits, [hit(1, 1.0, 0), hit(2, 1.0, 0), hit(3, 6.0, 0), MISS]);
    common::no_validation_errors(&d);
}
