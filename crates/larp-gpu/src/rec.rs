//! Commands the layer records on a host list's Vulkan list itself (`larp_vk::List`), with the
//! Vulkan buffers and images of the resources they name: copies, resolves, clears, queries and
//! ray-tracing structures. What `larp-d3d`'s list did with them, without its D3D12 types: a
//! step of moving `larp-gpu` off `larp-d3d` (`docs/vulkan-port.md`).

use larp_d3d::{ID3D12GraphicsCommandList, ID3D12Resource};

/// Runs `f` on the open Vulkan list of `list`; what fails (`what` names the command) is left
/// out with a warning, as a closed list's commands are.
pub(crate) fn on<R>(
    list: &ID3D12GraphicsCommandList,
    what: &'static str,
    f: impl FnOnce(&mut larp_vk::List) -> larp_vk::Result<R>,
) -> Option<R> {
    match list.direct(|d| f(d.vk())) {
        Some(Ok(r)) => Some(r),
        Some(Err(e)) => {
            tracing::warn!(what, error = %e, "command left out");
            None
        }
        None => {
            tracing::warn!(what, "a command on a closed list: left out");
            None
        }
    }
}

fn buffer<'a>(r: &'a ID3D12Resource, what: &str) -> larp_vk::Result<&'a larp_vk::Buffer> {
    r.native()
        .buffer()
        .ok_or_else(|| larp_vk::Error::Other(format!("{what}: not a buffer")))
}

fn texture<'a>(r: &'a ID3D12Resource, what: &str) -> larp_vk::Result<&'a dyn larp_vk::Texture> {
    r.native()
        .texture()
        .ok_or_else(|| larp_vk::Error::Other(format!("{what}: not a texture")))
}

/// `bytes` of `from` at `from_offset` to `to` at `to_offset` (`CopyBufferRegion`).
pub(crate) fn copy_buffer(
    list: &ID3D12GraphicsCommandList,
    to: &ID3D12Resource,
    to_offset: u64,
    from: &ID3D12Resource,
    from_offset: u64,
    bytes: u64,
) {
    on(list, "a buffer copy", |l| {
        l.copy_buffer(
            buffer(to, "a copy's destination")?,
            to_offset,
            buffer(from, "a copy's source")?,
            from_offset,
            bytes,
        );
        Ok(())
    });
}

/// All of `from` to `to` (`CopyResource`): buffers to the smaller's size, textures of one
/// shape.
pub(crate) fn copy_resource(
    list: &ID3D12GraphicsCommandList,
    to: &ID3D12Resource,
    from: &ID3D12Resource,
) {
    on(list, "a resource copy", |l| {
        match (to.native().buffer(), from.native().buffer()) {
            (Some(t), Some(f)) => {
                l.copy_buffer(t, 0, f, 0, t.size.min(f.size));
                Ok(())
            }
            _ => l.copy_resource(
                texture(to, "a copy's destination")?,
                texture(from, "a copy's source")?,
            ),
        }
    });
}

/// One end of a texture copy (`D3D12_TEXTURE_COPY_LOCATION`): a texture's subresource by
/// number, or bytes placed in a buffer.
#[derive(Clone, Copy)]
pub(crate) enum Loc<'a> {
    Sub(&'a ID3D12Resource, u32),
    Placed(&'a ID3D12Resource, larp_vk::Placed),
}

/// `CopyTextureRegion`: `region` of `from` (all of it with `None`) to `to` at texel `at`.
pub(crate) fn copy_texture_region(
    list: &ID3D12GraphicsCommandList,
    to: Loc<'_>,
    at: [u32; 3],
    from: Loc<'_>,
    region: Option<larp_vk::Box3>,
) {
    on(list, "a texture copy", |l| match (to, from) {
        (Loc::Sub(t, ti), Loc::Sub(f, fi)) => l.copy_texture_region(
            texture(t, "a copy's destination")?,
            ti,
            at,
            texture(f, "a copy's source")?,
            fi,
            region,
        ),
        (Loc::Sub(t, ti), Loc::Placed(f, placed)) => l.copy_placed_to_texture(
            texture(t, "a copy's destination")?,
            ti,
            at,
            buffer(f, "a copy's source")?,
            placed,
            region,
        ),
        (Loc::Placed(t, placed), Loc::Sub(f, fi)) => l.copy_texture_to_placed(
            buffer(t, "a copy's destination")?,
            placed,
            at,
            texture(f, "a copy's source")?,
            fi,
            region,
        ),
        (Loc::Placed(..), Loc::Placed(..)) => Err(larp_vk::Error::Other(
            "a copy between two footprints".to_owned(),
        )),
    });
}

/// A D3D12 box as `larp-vk`'s.
#[cfg(feature = "diagnostics")]
pub(crate) fn box3(b: &larp_d3d::D3D12_BOX) -> larp_vk::Box3 {
    larp_vk::Box3 {
        left: b.left,
        top: b.top,
        front: b.front,
        right: b.right,
        bottom: b.bottom,
        back: b.back,
    }
}

/// A placed footprint as `larp-vk`'s.
pub(crate) fn placed(f: &larp_d3d::D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> larp_vk::Placed {
    larp_vk::Placed {
        offset: f.Offset,
        width: f.Footprint.Width,
        height: f.Footprint.Height,
        depth: f.Footprint.Depth,
        row_pitch: f.Footprint.RowPitch,
    }
}

/// `ResolveSubresource`: subresource `from_sub` of multisampled `from` averaged into `to_sub`
/// of `to`, read as DXGI `format`; `region` (from the corner) or all of it.
pub(crate) fn resolve(
    list: &ID3D12GraphicsCommandList,
    to: &ID3D12Resource,
    to_sub: u32,
    from: &ID3D12Resource,
    from_sub: u32,
    format: u32,
    region: Option<[u32; 2]>,
) {
    on(list, "a resolve", |l| {
        let (t, f) = (
            texture(to, "a resolve's destination")?,
            texture(from, "a resolve's source")?,
        );
        let (mip, layer, _) = larp_vk::subresource(t, to_sub);
        let (_, from_layer, _) = larp_vk::subresource(f, from_sub);
        let format = larp_vk::format::resource(format)
            .and_then(|i| larp_vk::format::view(format, i))
            .map_or(t.desc().format, |v| v.format);
        let region = region.map(|[width, height]| larp_vk::vk::Rect2D {
            offset: larp_vk::vk::Offset2D::default(),
            extent: larp_vk::vk::Extent2D { width, height },
        });
        l.resolve(t, (mip, layer), f, from_layer, format, region)
    });
}

/// `BeginQuery` (`begin`) or `EndQuery` of query `index` of `heap`.
pub(crate) fn query(
    list: &ID3D12GraphicsCommandList,
    heap: &larp_d3d::ID3D12QueryHeap,
    index: u32,
    begin: bool,
) {
    on(list, "a query", |l| {
        if begin {
            l.begin_query(heap.native(), index);
        } else {
            l.end_query(heap.native(), index);
        }
        Ok(())
    });
}

/// `ResolveQueryData`: `count` results of `heap` from `first` into buffer `to` at `offset`.
pub(crate) fn resolve_queries(
    list: &ID3D12GraphicsCommandList,
    heap: &larp_d3d::ID3D12QueryHeap,
    first: u32,
    count: u32,
    to: &ID3D12Resource,
    offset: u64,
) {
    on(list, "a query resolve", |l| {
        l.resolve_queries(
            heap.native(),
            first,
            count,
            buffer(to, "query results")?,
            offset,
        );
        Ok(())
    });
}

/// `SetMarker`: a debug label.
pub(crate) fn marker(list: &ID3D12GraphicsCommandList, text: &str) {
    on(list, "a marker", |l| {
        l.marker(text);
        Ok(())
    });
}

/// The buffer at GPU address `va` and the offset in it.
fn at(
    l: &larp_vk::List,
    va: u64,
    what: &str,
) -> larp_vk::Result<(std::sync::Arc<larp_vk::Resource>, u64)> {
    l.device()
        .buffer_at(va)
        .ok_or_else(|| larp_vk::Error::Other(format!("no buffer at {what}'s address {va:#x}")))
}

/// `WriteBufferImmediate`: each value to its address (4 bytes each).
pub(crate) fn write_immediate(list: &ID3D12GraphicsCommandList, writes: &[(u64, u32)]) {
    on(list, "immediate writes", |l| {
        let found = writes
            .iter()
            .map(|&(va, v)| Ok((at(l, va, "a write")?, v)))
            .collect::<larp_vk::Result<Vec<_>>>()?;
        let writes = found
            .iter()
            .map(|((r, o), v)| Ok((buffer_of(r, "a write")?, *o, *v)))
            .collect::<larp_vk::Result<Vec<_>>>()?;
        l.write_immediate(&writes)
    });
}

fn buffer_of<'a>(r: &'a larp_vk::Resource, what: &str) -> larp_vk::Result<&'a larp_vk::Buffer> {
    r.buffer()
        .ok_or_else(|| larp_vk::Error::Other(format!("{what}: not a buffer")))
}

/// `BuildRaytracingAccelerationStructure` of `d`; its compacted size (8 bytes) to address
/// `compacted` where not 0.
pub(crate) fn build_structure(
    list: &ID3D12GraphicsCommandList,
    d: &larp_d3d::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    compacted: u64,
) {
    on(list, "a ray-tracing structure build", |l| {
        let level = if d.Inputs.Type.0 == 0 {
            larp_vk::Level::Top
        } else {
            larp_vk::Level::Bottom
        };
        let (dest, offset) = at(l, d.DestAccelerationStructureData, "a structure")?;
        let to = dest.structure(offset, level)?;
        let from = match d.SourceAccelerationStructureData {
            0 => None,
            va => {
                let (r, o) = at(l, va, "a source structure")?;
                Some(r.structure(o, level)?)
            }
        };
        let compacted = match compacted {
            0 => None,
            va => Some(at(l, va, "a compacted size")?),
        };
        let compacted = compacted
            .as_ref()
            .map(|(r, o)| Ok((buffer_of(r, "a compacted size")?, *o)))
            .transpose()?;
        let mut geometries = Vec::new();
        // SAFETY: the caller's description, whose arrays live through the call.
        let inputs = unsafe { build_inputs(&d.Inputs, &mut geometries) };
        l.build_structure(
            &to,
            &inputs,
            from.as_deref(),
            d.ScratchAccelerationStructureData,
            compacted,
        )
    });
}

/// `CopyRaytracingAccelerationStructure` from the structure at address `from` to `to`,
/// compacted or a clone.
pub(crate) fn copy_structure(list: &ID3D12GraphicsCommandList, to: u64, from: u64, compact: bool) {
    on(list, "a ray-tracing structure copy", |l| {
        let (r, o) = at(l, from, "a source structure")?;
        let source = r
            .existing_structure(o)
            .ok_or_else(|| larp_vk::Error::Other("a copy of a structure never built".to_owned()))?;
        let (r, o) = at(l, to, "a structure copy")?;
        let dest = r.structure(o, source.level)?;
        let mode = if compact {
            larp_vk::CopyMode::Compact
        } else {
            larp_vk::CopyMode::Clone
        };
        l.copy_structure(&dest, &source, mode)
    });
}

/// A build's inputs as `larp-vk`'s; bottom levels' geometries into `geometries`.
///
/// # Safety
/// `d`'s arrays (of descriptions or pointers to them) hold `NumDescs` entries.
unsafe fn build_inputs<'a>(
    d: &larp_d3d::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    geometries: &'a mut Vec<larp_vk::Geometry>,
) -> larp_vk::BuildInputs<'a> {
    const POINTERS: i32 = 1;
    let flags = d.Flags.0 as u32;
    if d.Type.0 == 0 {
        return larp_vk::BuildInputs::Top {
            flags,
            // SAFETY: the union's member a top level has.
            instances: unsafe { d.Anonymous.InstanceDescs },
            count: d.NumDescs,
            pointers: d.DescsLayout.0 == POINTERS,
        };
    }
    geometries.reserve(d.NumDescs as usize);
    for i in 0..d.NumDescs as usize {
        // SAFETY: the caller's array, of descriptions or of pointers to them.
        let g = unsafe {
            if d.DescsLayout.0 == POINTERS {
                &**d.Anonymous.ppGeometryDescs.add(i)
            } else {
                &*d.Anonymous.pGeometryDescs.add(i)
            }
        };
        let flags = g.Flags.0 as u32;
        // SAFETY: the union's member the type names.
        geometries.push(unsafe {
            if g.Type.0 == 0 {
                let t = &g.Anonymous.Triangles;
                larp_vk::Geometry::Triangles(larp_vk::Triangles {
                    flags,
                    transform: t.Transform3x4,
                    index_format: t.IndexFormat.0 as u32,
                    vertex_format: t.VertexFormat.0 as u32,
                    index_count: t.IndexCount,
                    vertex_count: t.VertexCount,
                    indices: t.IndexBuffer,
                    vertices: t.VertexBuffer.StartAddress,
                    vertex_stride: t.VertexBuffer.StrideInBytes,
                })
            } else {
                let a = &g.Anonymous.AABBs;
                larp_vk::Geometry::Aabbs(larp_vk::Aabbs {
                    flags,
                    count: a.AABBCount,
                    address: a.AABBs.StartAddress,
                    stride: a.AABBs.StrideInBytes,
                })
            }
        });
    }
    larp_vk::BuildInputs::Bottom { flags, geometries }
}

/// A barrier the layer records on its own resources (`D3D12_RESOURCE_BARRIER`).
#[derive(Clone, Copy)]
pub(crate) enum Bar<'a> {
    /// All of a resource from one D3D12 state to another.
    Move(
        &'a ID3D12Resource,
        larp_d3d::D3D12_RESOURCE_STATES,
        larp_d3d::D3D12_RESOURCE_STATES,
    ),
    /// Unordered accesses before against those after.
    Uav,
    /// All work before against all after (a resource another now overlaps).
    Aliasing,
}

/// `ResourceBarrier`: `bars`, as one barrier on the list's next command.
pub(crate) fn barrier(list: &ID3D12GraphicsCommandList, bars: &[Bar<'_>]) {
    /// Barriers converted at once on the stack.
    const AT_ONCE: usize = 16;
    // (COMMON and PRESENT are one: the back buffers are ordinary images)
    let state = |s: larp_d3d::D3D12_RESOURCE_STATES| match larp_vk::State::from_d3d12(s.0 as u32) {
        larp_vk::State::Present => larp_vk::State::Common,
        s => s,
    };
    on(list, "a barrier", |l| {
        for chunk in bars.chunks(AT_ONCE) {
            let mut out = [larp_vk::Barrier::Uav; AT_ONCE];
            let mut n = 0;
            for b in chunk {
                out[n] = match *b {
                    Bar::Move(r, before, after) => {
                        let (before, after) = (state(before), state(after));
                        let native = r.native();
                        if let Some(buffer) = native.buffer() {
                            larp_vk::Barrier::Buffer {
                                buffer,
                                before,
                                after,
                            }
                        } else if let Some(image) = native.texture() {
                            larp_vk::Barrier::Image {
                                image,
                                before,
                                after,
                                mips: None,
                                layers: None,
                            }
                        } else {
                            continue;
                        }
                    }
                    Bar::Uav => larp_vk::Barrier::Uav,
                    Bar::Aliasing => larp_vk::Barrier::Aliasing,
                };
                n += 1;
            }
            l.barrier(&out[..n]);
        }
        Ok(())
    });
}

/// The render-target or depth-stencil view in the slot `at`.
fn target_view(
    at: larp_d3d::D3D12_CPU_DESCRIPTOR_HANDLE,
    what: &str,
) -> larp_vk::Result<std::sync::Arc<larp_vk::ImageView>> {
    // SAFETY: the layer's handles are slots of its live heaps.
    match unsafe { larp_d3d::descriptor::read(at.ptr) } {
        larp_vk::Desc::Target { view, .. } => Ok(view),
        _ => Err(larp_vk::Error::Other(format!("not a {what} view"))),
    }
}

/// D3D12's rectangles as Vulkan's.
fn rects(rects: Option<&[larp_d3d::RECT]>) -> Vec<larp_vk::vk::Rect2D> {
    rects
        .unwrap_or(&[])
        .iter()
        .map(|r| {
            let (x, y) = (r.left.max(0), r.top.max(0));
            larp_vk::vk::Rect2D {
                offset: larp_vk::vk::Offset2D { x, y },
                extent: larp_vk::vk::Extent2D {
                    width: (r.right - x).max(0) as u32,
                    height: (r.bottom - y).max(0) as u32,
                },
            }
        })
        .collect()
}

/// `ClearRenderTargetView`: the target in the slot `at` (an integer format's as integers).
pub(crate) fn clear_target(
    list: &ID3D12GraphicsCommandList,
    at: larp_d3d::D3D12_CPU_DESCRIPTOR_HANDLE,
    color: &[f32; 4],
    within: Option<&[larp_d3d::RECT]>,
) {
    on(list, "a target clear", |l| {
        let view = target_view(at, "render-target")?;
        let value = if larp_vk::format::is_integer(view.format) {
            larp_vk::vk::ClearColorValue {
                uint32: color.map(|c| c as i64 as u32),
            }
        } else {
            larp_vk::vk::ClearColorValue { float32: *color }
        };
        l.clear_target(&view, value, &rects(within));
        Ok(())
    });
}

/// `ClearDepthStencilView`: depth (`flags` 1) and stencil (2) of the view in the slot `at`.
pub(crate) fn clear_depth(
    list: &ID3D12GraphicsCommandList,
    at: larp_d3d::D3D12_CPU_DESCRIPTOR_HANDLE,
    flags: u32,
    depth: f32,
    stencil: u8,
    within: Option<&[larp_d3d::RECT]>,
) {
    on(list, "a depth clear", |l| {
        let view = target_view(at, "depth-stencil")?;
        l.clear_depth(
            &view,
            (flags & 1 != 0).then_some(depth),
            (flags & 2 != 0).then_some(stencil),
            &rects(within),
        );
        Ok(())
    });
}

/// `Map`: where the processor sees `buffer`'s bytes, into `data` (an error for a texture or
/// a buffer in memory the processor cannot reach). Mapping is persistent: nothing unmaps.
pub(crate) fn map(buffer: &ID3D12Resource, data: &mut *mut std::ffi::c_void) -> windows::core::Result<()> {
    // SAFETY: the mapping lives as long as the buffer; the caller uses it as D3D12's.
    match buffer.native().buffer().and_then(|b| unsafe { b.mapped() }) {
        Some(bytes) => {
            *data = bytes.as_mut_ptr().cast();
            Ok(())
        }
        None => Err(windows::core::Error::from_hresult(windows::core::HRESULT(0x8007_0057_u32 as i32))),
    }
}
