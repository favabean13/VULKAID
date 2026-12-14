//! The D3D12 facade end to end on the system's Vulkan (lavapipe in CI). Compute: a device, buffers on
//! the three heap types, a root signature serialized and made again, a compute pipeline, a
//! list that copies, binds root constants, root views and a descriptor table and dispatches,
//! a queue and a fence.

use std::ffi::c_void;
use std::mem::ManuallyDrop;

use larp_d3d::*;

const N: u32 = 256;

/// The device, validated; `None` where the system has no Vulkan.
fn device() -> Option<ID3D12Device> {
    unsafe {
        let mut debug: Option<ID3D12Debug> = None;
        D3D12GetDebugInterface(&mut debug).unwrap();
        debug.unwrap().EnableDebugLayer();
        let mut device: Option<ID3D12Device> = None;
        match D3D12CreateDevice(None::<&IDXGIAdapter>, D3D_FEATURE_LEVEL_12_0, &mut device) {
            Ok(()) => device,
            Err(e) => {
                eprintln!("skipped: {e}");
                None
            }
        }
    }
}

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, bytes: u64, uav: bool) -> ID3D12Resource {
    let props = D3D12_HEAP_PROPERTIES {
        Type: heap,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if uav {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    unsafe {
        device
            .CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut out,
            )
            .unwrap()
    };
    out.unwrap()
}

fn mapped(r: &ID3D12Resource) -> *mut u32 {
    let mut p: *mut c_void = std::ptr::null_mut();
    unsafe { r.Map(0, None, Some(&mut p)).unwrap() };
    p.cast()
}

/// Root parameters: 0 one constant at b0, 1 a root SRV at t0, 2 a root UAV at u0, 3 a table of
/// one UAV at u1.
/// The compute test's root signature: made from its bytes, or (`direct`) from its description
/// with the same bytes alongside (`ID3D12Device::create_root_signature`).
fn root_signature(device: &ID3D12Device, direct: bool) -> ID3D12RootSignature {
    let range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 1,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut blob: Option<ID3DBlob> = None;
    unsafe {
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
        let blob = blob.unwrap();
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        if direct {
            let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 { Desc_1_0: desc },
            };
            let (root, made) = device.create_root_signature(&versioned).unwrap();
            assert_eq!(made, bytes, "the bytes made alongside are those serialized");
            return root;
        }
        device.CreateRootSignature(0, bytes).unwrap()
    }
}

#[test]
fn compute_through_d3d12() {
    compute_through(false);
}

/// The dispatch's state and the dispatch recorded under one lock, as `larp-gpu` records them
/// (`ID3D12GraphicsCommandList::direct`).
#[test]
fn compute_through_the_direct_path() {
    compute_through(true);
}

fn compute_through(direct: bool) {
    let Some(device) = device() else { return };
    let bytes = u64::from(N) * 4;
    let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, bytes, false);
    let src = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, bytes, false);
    let dst = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, bytes, true);
    let table = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, bytes, true);
    let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes * 2, false);
    let words = unsafe { std::slice::from_raw_parts_mut(mapped(&upload), N as usize) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = i as u32 * 3;
    }

    let root = root_signature(&device, direct);
    let code = include_bytes!("shaders/scale.cs.spv");
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }.unwrap();
    drop(ManuallyDrop::into_inner(pso_desc.pRootSignature));

    // The table's UAV, in a shader-visible heap.
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 4,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .unwrap();
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: N,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    let increment =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) }
            as usize;
    let mut cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    cpu.ptr += increment; // slot 1: the table starts there
    unsafe { device.CreateUnorderedAccessView(&table, None::<&ID3D12Resource>, Some(&uav), cpu) };
    let mut gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
    gpu.ptr += increment as u64;

    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    // The card's clock and the CPU's, read together, where the device calibrates them.
    let (mut card, mut cpu) = (0, 0);
    if unsafe { queue.GetClockCalibration(&mut card, &mut cpu) }.is_ok() {
        assert!(card != 0 && cpu != 0);
        assert!(unsafe { queue.GetTimestampFrequency() }.unwrap() > 0);
    }
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso) }
            .unwrap();
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();

    let uav_barrier = |r: &ID3D12Resource| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: ManuallyDrop::new(Some(r.clone())),
            }),
        },
    };
    let transition = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(r.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };

    unsafe {
        list.CopyBufferRegion(&src, 0, &upload, 0, bytes);
        list.ResourceBarrier(&[transition(
            &src,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        )]);
        if direct {
            let (src, dst) = (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress());
            list.direct(|d| {
                d.heaps([&heap].into_iter());
                d.root_signature(true, &root);
                d.pipeline(&pso);
                d.constants(true, 0, &[7], 0);
                d.view(true, 1, src);
                d.view(true, 2, dst);
                d.table(true, 3, gpu.ptr);
                d.dispatch(N / 64, 1, 1);
            })
            .unwrap();
        } else {
            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetComputeRoot32BitConstant(0, 7, 0);
            list.SetComputeRootShaderResourceView(1, src.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, dst.GetGPUVirtualAddress());
            list.SetComputeRootDescriptorTable(3, gpu);
            list.Dispatch(N / 64, 1, 1);
        }
        list.ResourceBarrier(&[
            uav_barrier(&dst),
            transition(
                &dst,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            transition(
                &table,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
        ]);
        list.CopyBufferRegion(&readback, 0, &dst, 0, bytes);
        list.CopyBufferRegion(&readback, bytes, &table, 0, bytes);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, HANDLE::default()).unwrap();
        assert_eq!(fence.GetCompletedValue(), 1);
    }

    let out = unsafe { std::slice::from_raw_parts(mapped(&readback), 2 * N as usize) };
    for i in 0..N as usize {
        assert_eq!(out[i], i as u32 * 3 * 2 + 7, "dst[{i}]");
        assert_eq!(out[N as usize + i], i as u32 + 7, "table[{i}]");
    }
    assert_eq!(unsafe { device.GetDeviceRemovedReason() }, Ok(()));
    assert_eq!(
        device.vk().validation_errors(),
        0,
        "validation errors (printed above)"
    );
}

/// A root signature of four constants at b0, for the pixel stage, with an input layout.
fn pixel_constants(device: &ID3D12Device) -> ID3D12RootSignature {
    let params = [D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 4,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 1,
        pParameters: params.as_ptr(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
        ..Default::default()
    };
    let mut blob: Option<ID3DBlob> = None;
    unsafe {
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).unwrap();
        let blob = blob.unwrap();
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes).unwrap()
    }
}

/// A 16 by 16 target cleared to blue, its left half drawn orange by two triangles from a vertex
/// buffer, read back through a placed footprint.
#[test]
fn draw_through_d3d12() {
    draw_through(false);
}

/// [`draw_through_d3d12`], then a dispatch and a draw of the right half in green with the same
/// pipeline: the second draw's root constants reach its own bind point, though its pipeline was
/// not bound again (with descriptor heaps, the push data both points share is the draw's again).
#[test]
fn a_draw_after_a_dispatch_reads_its_own_root_arguments() {
    draw_through(true);
}

/// A dispatch of the compute test's program, for [`draw_through`]: its root signature,
/// pipeline, view heap, buffers and table.
struct Dispatch {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    buffers: [ID3D12Resource; 3],
    table: D3D12_GPU_DESCRIPTOR_HANDLE,
}

impl Dispatch {
    fn new(device: &ID3D12Device) -> Self {
        let bytes = u64::from(N) * 4;
        let root = root_signature(device, false);
        let code = include_bytes!("shaders/scale.cs.spv");
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        let pso = unsafe { device.CreateComputePipelineState(&desc) }.unwrap();
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .unwrap();
        let buffers = [
            buffer(device, D3D12_HEAP_TYPE_UPLOAD, bytes, false),
            buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, true),
            buffer(device, D3D12_HEAP_TYPE_DEFAULT, bytes, true),
        ];
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: N,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        unsafe {
            device.CreateUnorderedAccessView(&buffers[2], None::<&ID3D12Resource>, Some(&uav), cpu)
        };
        let table = unsafe { heap.GetGPUDescriptorHandleForHeapStart() };
        Self {
            root,
            pso,
            heap,
            buffers,
            table,
        }
    }

    /// Records the dispatch on `list`, whose graphics pipeline stays set, and whose view heap is
    /// set already (setting heaps binds every pipeline again).
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList, graphics: &ID3D12PipelineState) {
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRoot32BitConstant(0, 7, 0);
            list.SetComputeRootShaderResourceView(1, self.buffers[0].GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, self.buffers[1].GetGPUVirtualAddress());
            list.SetComputeRootDescriptorTable(3, self.table);
            list.Dispatch(N / 64, 1, 1);
            // (the graphics pipeline state again, as D3D12 has one of each)
            list.SetPipelineState(graphics);
        }
    }
}

fn draw_through(between: bool) {
    const SIZE: u32 = 16;
    const PITCH: u32 = 256;
    let Some(device) = device() else { return };
    let root = pixel_constants(&device);
    let (vs, ps) = (
        include_bytes!("shaders/flat.vs.spv"),
        include_bytes!("shaders/flat.ps.spv"),
    );
    let elements = [D3D12_INPUT_ELEMENT_DESC {
        SemanticName: PCSTR::from_raw(c"POSITION".as_ptr().cast()),
        SemanticIndex: 0,
        Format: DXGI_FORMAT_R32G32_FLOAT,
        InputSlot: 0,
        AlignedByteOffset: 0,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        InstanceDataStepRate: 0,
    }];
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs.as_ptr().cast(),
            BytecodeLength: vs.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: ps.as_ptr().cast(),
            BytecodeLength: ps.len(),
        },
        SampleMask: u32::MAX,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: elements.as_ptr(),
            NumElements: 1,
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    desc.RasterizerState.DepthClipEnable = BOOL(1);
    let blend = &mut desc.BlendState.RenderTarget[0];
    blend.SrcBlend = D3D12_BLEND_ONE;
    blend.DestBlend = D3D12_BLEND_ZERO;
    blend.BlendOp = D3D12_BLEND_OP_ADD;
    blend.SrcBlendAlpha = D3D12_BLEND_ONE;
    blend.DestBlendAlpha = D3D12_BLEND_ZERO;
    blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    blend.RenderTargetWriteMask = 0xf;
    let pso: ID3D12PipelineState = unsafe { device.CreateGraphicsPipelineState(&desc) }.unwrap();
    drop(ManuallyDrop::into_inner(desc.pRootSignature));

    let target: ID3D12Resource = {
        let props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(SIZE),
            Height: SIZE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut out = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut out,
                )
                .unwrap()
        };
        out.unwrap()
    };
    let rtvs: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            NumDescriptors: 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })
    }
    .unwrap();
    let rtv = unsafe { rtvs.GetCPUDescriptorHandleForHeapStart() };
    unsafe { device.CreateRenderTargetView(&target, None, rtv) };

    // Two triangles over the left half (x from -1 to 0), then two over the right half.
    let quad: [[f32; 2]; 12] = [
        [-1.0, -1.0],
        [0.0, -1.0],
        [-1.0, 1.0],
        [0.0, -1.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [0.0, -1.0],
        [1.0, -1.0],
        [0.0, 1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ];
    let vertices = buffer(
        &device,
        D3D12_HEAP_TYPE_UPLOAD,
        size_of_val(&quad) as u64,
        false,
    );
    unsafe { std::ptr::copy_nonoverlapping(quad.as_ptr().cast::<u32>(), mapped(&vertices), 24) };
    let readback = buffer(
        &device,
        D3D12_HEAP_TYPE_READBACK,
        u64::from(PITCH * SIZE),
        false,
    );
    let dispatch = between.then(|| Dispatch::new(&device));

    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pso) }
            .unwrap();
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let orange = [1.0f32, 0.5, 0.0, 1.0];
    // The target's contents discarded first (a texture barrier from no layout), in the barrier
    // that waits for nothing before it.
    let discard = D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_NONE,
        SyncAfter: D3D12_BARRIER_SYNC_RENDER_TARGET,
        AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_RENDER_TARGET,
        LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
        LayoutAfter: D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        pResource: ManuallyDrop::new(Some(target.clone())),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: u32::MAX,
            ..Default::default()
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAGS::default(),
    };
    unsafe {
        list.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: &discard,
            },
        }]);
        drop(ManuallyDrop::into_inner(discard.pResource));
        list.ClearRenderTargetView(rtv, &[0.0, 0.0, 1.0, 1.0], None);
        list.OMSetRenderTargets(1, Some(&rtv), false, None);
        if let Some(dispatch) = &dispatch {
            list.SetDescriptorHeaps(&[Some(dispatch.heap.clone())]);
        }
        list.SetGraphicsRootSignature(&root);
        list.SetGraphicsRoot32BitConstants(0, 4, orange.as_ptr().cast(), 0);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: SIZE as f32,
            Height: SIZE as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: SIZE as i32,
            bottom: SIZE as i32,
        }]);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.IASetVertexBuffers(
            0,
            Some(&[D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: vertices.GetGPUVirtualAddress(),
                SizeInBytes: size_of_val(&quad) as u32,
                StrideInBytes: 8,
            }]),
        );
        list.DrawInstanced(6, 1, 0, 0);
        // A list holds no reference to the buffers it reads (as on D3D12, where larp-gpu counts
        // a buffer's references to know nothing but its owner has it); a clone is one.
        assert_eq!(vertices.references(), 1);
        let held = vertices.clone();
        assert_eq!(vertices.references(), 2);
        assert_eq!(ID3D12Object(held.object()).references(), 2);
        drop(held);
        if let Some(dispatch) = &dispatch {
            dispatch.record(&list, &pso);
            let green = [0.0f32, 1.0, 0.0, 1.0];
            list.SetGraphicsRoot32BitConstants(0, 4, green.as_ptr().cast(), 0);
            list.DrawInstanced(6, 1, 6, 0);
        }
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(target.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_RENDER_TARGET,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        }]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: SIZE,
                        Height: SIZE,
                        Depth: 1,
                        RowPitch: PITCH,
                    },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(target.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        drop(ManuallyDrop::into_inner(to.pResource));
        drop(ManuallyDrop::into_inner(from.pResource));
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, HANDLE::default()).unwrap();
    }
    let texels =
        unsafe { std::slice::from_raw_parts(mapped(&readback), (PITCH * SIZE / 4) as usize) };
    let at = |x: u32, y: u32| texels[(y * PITCH / 4 + x) as usize];
    // RGBA bytes, little-endian: orange 255,128,0,255 and blue 0,0,255,255.
    let (orange, blue, green) = (0xff00_80ffu32, 0xffff_0000u32, 0xff00_ff00u32);
    let right = if between { green } else { blue };
    for y in [0, SIZE / 2, SIZE - 1] {
        assert_eq!(at(1, y), orange, "left at row {y}");
        assert_eq!(at(SIZE - 2, y), right, "right at row {y}");
    }
    assert_eq!(
        device.vk().validation_errors(),
        0,
        "validation errors (printed above)"
    );
}

/// Typed views of a buffer at ever new places into one slot (a ring's): the views no slot holds
/// are retired, so the buffer keeps a bounded number however many were made.
#[test]
fn typed_views_no_slot_holds_are_retired() {
    let Some(device) = device() else { return };
    let ring = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 1 << 16, false);
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
    .unwrap();
    let slot = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
    let view = |first: u64| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: 64,
                ..Default::default()
            },
        },
    };
    // A queue, so that retired views wait for its work.
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    for first in 0..2000 {
        unsafe { device.CreateShaderResourceView(&ring, Some(&view(first * 4)), slot) };
    }
    let kept = ring.views_kept();
    assert!(kept <= 512, "{kept} views kept of 2000 made");
    // The one the slot holds is kept: made again, it is the same view.
    unsafe { device.CreateShaderResourceView(&ring, Some(&view(1999 * 4)), slot) };
    assert_eq!(ring.views_kept(), kept);
    drop(queue);
    assert_eq!(
        device.vk().validation_errors(),
        0,
        "validation errors (printed above)"
    );
}

#[test]
fn shader_visible_heaps_past_the_devices_limit_are_refused() {
    let Some(device) = device() else { return };
    let make = |n: u32| unsafe {
        device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: n,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    };
    // larp-gpu's probe: 2^21 views where the host takes them, else 1,000,000 (D3D12's least
    // for tier 1 and 2, and what lavapipe and NVIDIA's Vulkan both take).
    if make(1 << 21).is_ok() {
        eprintln!("this device takes 2^21 views in one heap");
    }
    assert!(make(u32::MAX).is_err());
    let heap = make(1_000_000).unwrap();
    assert_eq!(unsafe { heap.GetDesc() }.NumDescriptors, 1_000_000);
}

#[test]
fn a_list_released_while_its_submission_runs_keeps_its_commands() {
    let Some(device) = device() else { return };
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })
    }
    .unwrap();
    let from = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 4096, false);
    let to = buffer(&device, D3D12_HEAP_TYPE_READBACK, 4096, false);
    unsafe { std::slice::from_raw_parts_mut(mapped(&from), 1024).fill(7) };
    let allocator: ID3D12CommandAllocator =
        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.unwrap();
    let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let done: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    unsafe {
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .unwrap();
        list.CopyBufferRegion(&to, 0, &from, 0, 4096);
        list.Close().unwrap();
        // Held at the gate: the list is released while its submission waits to run, as an
        // application may (what it recorded is the allocator's).
        queue.Wait(&gate, 1).unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&done, 1).unwrap();
        drop(list);
        gate.Signal(1).unwrap();
        done.SetEventOnCompletion(1, HANDLE::default()).unwrap();
        assert_eq!(done.GetCompletedValue(), 1);
        let out = std::slice::from_raw_parts(mapped(&to), 1024);
        assert!(out.iter().all(|&b| b == 7));
        // The allocator, reset, records the next list on the commands it got back.
        allocator.Reset().unwrap();
        let again: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .unwrap();
        again.Close().unwrap();
    }
    drop(queue);
    assert_eq!(
        device.vk().validation_errors(),
        0,
        "validation errors (printed above)"
    );
}

#[test]
fn a_queue_waits_for_a_fence_another_queue_of_its_kind_signals_later() {
    let Some(device) = device() else { return };
    // Two direct queues on one Vulkan queue would stop for good here: the device must have a
    // second queue of the graphics family (lavapipe has one queue).
    if device.vk().spare(larp_vk::QueueKind::Graphics).is_empty() {
        eprintln!("skipped: the device has one graphics queue");
        return;
    }
    let make = || -> ID3D12CommandQueue {
        unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .unwrap()
    };
    let (first, second) = (make(), make());
    let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let done: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    unsafe {
        // The first waits for what the second signals only afterwards.
        first.Wait(&gate, 1).unwrap();
        first.Signal(&done, 1).unwrap();
        second.Signal(&gate, 1).unwrap();
        let start = std::time::Instant::now();
        while done.GetCompletedValue() < 1 {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "the first queue still waits: the two share a Vulkan queue"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    drop((first, second));
    assert_eq!(
        device.vk().validation_errors(),
        0,
        "validation errors (printed above)"
    );
}

#[test]
fn first_layouts_of_new_textures_hold_no_queue_on_another_queues_wait() {
    let Some(device) = device() else { return };
    if device.vk().spare(larp_vk::QueueKind::Graphics).is_empty() {
        eprintln!("skipped: the device has one graphics queue");
        return;
    }
    let make = || -> ID3D12CommandQueue {
        unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .unwrap()
    };
    let texture = || {
        let mut out: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 64,
                        Height: 64,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut out,
                )
                .unwrap()
        };
        out.unwrap()
    };
    let (first, second) = (make(), make());
    let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let done: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let _textures = (texture(), texture());
    unsafe {
        // The first queue's next batch makes the textures ready, and waits for the gate; the
        // second queue's next batch waits for the textures to be ready, and signals the gate.
        first.Wait(&gate, 1).unwrap();
        first.Signal(&done, 1).unwrap();
        second.Signal(&gate, 1).unwrap();
        let start = std::time::Instant::now();
        while done.GetCompletedValue() < 1 {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "the queues wait for each other"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    drop((first, second));
    assert_eq!(
        device.vk().validation_errors(),
        0,
        "validation errors (printed above)"
    );
}
