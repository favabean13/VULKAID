//! Root signatures and the root binder, as `larp-gpu` drives them: a [`RootSignature`] matched
//! to each pipeline's bindings ([`RootSignature::layout`]), root constants and root views set
//! per bind point, and flushed before each draw or dispatch ([`List::flush_root`]).
//!
//! A draw, a dispatch of `scale.cs` (root constants, a root SRV and two root UAVs), and a
//! second draw with new root constants: the dispatch computes with its own arguments, and the
//! second draw reads its own though the dispatch ran between (with descriptor heaps, the push
//! data both bind points share is the draw's again).

mod common;

use std::sync::Arc;

use larp_vk::reflect::{self, Bound};
use larp_vk::{
    Barrier, Buffer, DescriptorHeaps, GraphicsDesc, HeapKind, Kind, Pipeline, Pushed, Resolve,
    RootArg, RootDesc, RootParam, RootSignature, SRV, State, UAV, Viewport, vk,
};

use common::target::*;

/// Root views by address, and upload memory from a ring.
struct Resolver<'a> {
    buffers: &'a [&'a Buffer],
    ring: &'a Buffer,
    used: u64,
}

impl Resolve for Resolver<'_> {
    fn table(&mut self, _: u64, _: u32, _: vk::DescriptorType) -> larp_vk::Result<Pushed> {
        Err(larp_vk::Error::Other("no tables in this test".into()))
    }

    fn address(&mut self, va: u64, _: vk::DescriptorType, _: u32) -> larp_vk::Result<Pushed> {
        let b = self
            .buffers
            .iter()
            .find(|b| (b.address..b.address + b.size).contains(&va))
            .expect("a root view of one of the test's buffers");
        Ok(Pushed::Buffer {
            buffer: b.raw,
            address: b.address,
            offset: va - b.address,
            range: b.size - (va - b.address),
        })
    }

    fn upload(&mut self, bytes: u64) -> larp_vk::Result<(vk::Buffer, u64, u32, *mut u8)> {
        let at = self.used.next_multiple_of(256);
        self.used = at + bytes;
        assert!(self.used <= self.ring.size, "the ring is large enough");
        // SAFETY: the ring is mapped for the test's life; each upload is a range of its own.
        let p = unsafe { self.ring.mapped() }.unwrap().as_mut_ptr();
        // SAFETY: inside the ring, as asserted.
        Ok((self.ring.raw, self.ring.address, at as u32, unsafe {
            p.add(at as usize)
        }))
    }
}

/// Every program's bindings, merged as `larp-gpu` merges them.
fn bound(programs: &[&[u32]]) -> Vec<Bound> {
    let mut all: Vec<Bound> = programs
        .iter()
        .flat_map(|w| reflect::bound(w).expect("well-formed SPIR-V"))
        .collect();
    all.sort_unstable_by_key(|b| (b.set, b.binding, std::cmp::Reverse(b.bytes)));
    all.dedup_by_key(|b| (b.set, b.binding));
    all
}

fn constants(count: u32) -> RootParam {
    RootParam {
        kind: Kind::Constants {
            reg: 0,
            space: 0,
            count,
        },
        vis: 0,
    }
}

fn view(ty: u32, reg: u32) -> RootParam {
    RootParam {
        kind: Kind::View {
            ty,
            reg,
            space: 0,
            flags: 0,
        },
        vis: 0,
    }
}

fn floats(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[test]
fn a_draw_after_a_dispatch_reads_its_own_root_arguments() {
    let Some(mut s) = setup() else { return };
    let d = s.d.clone();
    let heaps = Arc::new(DescriptorHeaps::new(&d, 64, 16).unwrap());
    let desc = |params| RootDesc {
        version: 1,
        flags: 0,
        params,
        samplers: Vec::new(),
    };
    // A round trip through the serialized form, as roots reach `larp-gpu`.
    let gfx_desc = desc(vec![constants(5)]);
    let parsed = RootDesc::parse(&gfx_desc.serialize()).unwrap();
    assert_eq!(parsed.params, gfx_desc.params);
    let gfx = RootSignature::new(&heaps, parsed).unwrap();
    let cmp = RootSignature::new(
        &heaps,
        desc(vec![constants(1), view(SRV, 0), view(UAV, 0), view(UAV, 1)]),
    )
    .unwrap();

    let (vs, ps) = (triangle_vs(), color_ps());
    let gfx_layout = gfx.layout(&bound(&[vs.spirv, ps.spirv])).unwrap();
    let rgba8 = s.target.desc.format;
    let targets = [rgba8];
    let draw = Pipeline::graphics(
        &d,
        &gfx_layout.vk,
        &GraphicsDesc {
            vertex: Some(vs),
            pixel: Some(ps),
            targets: &targets,
            ..Default::default()
        },
    )
    .unwrap();
    let cs = code(include_bytes!("shaders/scale.cs.spv"));
    let cmp_layout = cmp.layout(&bound(&[cs.spirv])).unwrap();
    let dispatch = Pipeline::compute(&d, &cmp_layout.vk, cs.spirv, None).unwrap();

    let src_words: Vec<u32> = (0..64).map(|i| i * 3).collect();
    let src = upload(
        &d,
        &src_words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let dst = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    let table = Buffer::committed(&d, HeapKind::Readback, 256).unwrap();
    let ring = Buffer::committed(&d, HeapKind::Upload, 1 << 16).unwrap();
    let buffers = [&src, &dst, &table];
    let mut resolve = Resolver {
        buffers: &buffers,
        ring: &ring,
        used: 0,
    };

    let half = |x: u32| Viewport {
        x: x as f32,
        width: (SIZE / 2) as f32,
        height: SIZE as f32,
        max_depth: 1.0,
        ..Default::default()
    };
    s.whole_viewport();
    let l = &mut s.list;
    l.use_heaps(heaps.view_bind(), heaps.sampler_bind());
    l.set_targets(&[Some(&s.rtv)], None);
    let (params, dwords, _) = gfx.shape();
    l.root_signature(false, params, dwords as usize);
    let (params, dwords, _) = cmp.shape();
    l.root_signature(true, params, dwords as usize);

    // red, in the left half
    l.set_viewports(&[half(0)]);
    l.root_constants(false, 0, 0, &floats(&[1.0, 0.0, 0.0, 1.0, 0.5]));
    l.bind_root(&draw, &gfx_layout.map);
    l.flush_root(false, &mut resolve).unwrap();
    l.draw(3, 1, 0, 0);

    // dst[i] = src[i] * 2 + 5, table[i] = i + 5
    l.root_constants(true, 0, 0, &[5]);
    l.root_arg(true, 1, RootArg::Address(src.address));
    l.root_arg(true, 2, RootArg::Address(dst.address));
    l.root_arg(true, 3, RootArg::Address(table.address));
    l.bind_root(&dispatch, &cmp_layout.map);
    l.flush_root(true, &mut resolve).unwrap();
    l.dispatch(1, 1, 1);
    l.barrier(&[
        Barrier::Buffer {
            buffer: &dst,
            before: State::UnorderedAccess,
            after: State::Common,
        },
        Barrier::Buffer {
            buffer: &table,
            before: State::UnorderedAccess,
            after: State::Common,
        },
    ]);

    // green, in the right half: the same pipeline, its own constants
    l.set_targets(&[Some(&s.rtv)], None);
    l.set_viewports(&[half(SIZE / 2)]);
    l.root_constants(false, 0, 0, &floats(&[0.0, 1.0, 0.0, 1.0]));
    l.bind_root(&draw, &gfx_layout.map);
    l.flush_root(false, &mut resolve).unwrap();
    l.draw(3, 1, 0, 0);

    let (d, texels) = s.finish();
    let pic = picture(&texels);
    assert_eq!(at(&texels, 0, 0), RED, "\n{pic}");
    assert_eq!(at(&texels, SIZE / 2, 0), GREEN, "\n{pic}");
    assert_eq!(at(&texels, 7, 7), BLUE, "\n{pic}");
    // SAFETY: the list has run; nothing else maps the buffers.
    let (got, tab) = unsafe { (words(dst.mapped().unwrap()), words(table.mapped().unwrap())) };
    for i in 0..64 {
        assert_eq!(got[i], src_words[i] * 2 + 5, "dst[{i}]");
        assert_eq!(tab[i], i as u32 + 5, "table[{i}]");
    }
    common::no_validation_errors(&d);
}
