# Native Vulkan port

Goal: bandaid runs the title on Vulkan itself, on Windows, with no D3D12 on the host and no
translation layer (Proton, vkd3d-proton) under it. This file is the plan and the record of where the
port stands.

## What changes and what stays

The title speaks D3D12.X. Nothing about that changes: `larp-hle` still hands the title its device,
`larp-gpu` still implements the D3D12.X objects the title calls (devices, lists, heaps, root
signatures, pipelines, queries), and `larp-shader` still decodes the console's GFX10 programs. What the
port replaces is the **host** side, everything bandaid itself asks of the PC's graphics API:

| Part | Today | Port |
|---|---|---|
| Title programs (`larp-shader`) | GFX10 → IR → an in-memory DXIL module (`emit::bitcode::Module`) → DXIL container | the same module → SPIR-V (`emit::spirv`), so all of `lower.rs`, the rules by hash and the ray-query sites stay shared |
| Replacement programs (`shaders/replace/`) | dxc → DXIL (`apps/larp/build.rs`) | dxc `-spirv` (`scripts/compile_spirv.py`, same binding rule as the translator) |
| The layer's own programs (`mvfg.hlsl`, NIS, HLSL strings in `host.rs`, `indirect.rs`, `rt.rs`, `rrdecode.rs`, `planes.rs`, `postfx.rs`) | `D3DCompile` (FXC, cs_5_1) at run time | compiled to SPIR-V at build time by `larp-spirv`'s build script (the strings moved to `crates/larp-gpu/shaders/`, which the D3D12 path reads with `include_str!`; the one `format!` parameter, `rrdecode`'s root signature, a define) |
| The host API (`larp-gpu`, ~153k lines, 67 files touch D3D12) | D3D12 + DXGI | Vulkan 1.3 (below) |
| Memory allocator | D3D12 Memory Allocator | Vulkan Memory Allocator |
| Swap chain, HDR, pacing | DXGI, Reflex through NVAPI | `VK_KHR_swapchain` on a window's surface (`raw-window-handle`: Win32, X11, Wayland), `VK_EXT_swapchain_colorspace` + `VK_EXT_hdr_metadata`, `VK_NV_low_latency2` |
| Upscalers and frame generation | NGX D3D12, FidelityFX D3D12, Streamline D3D12, DittoSR | NGX Vulkan, FidelityFX SDK Vulkan backend, Streamline Vulkan, DittoSR (no Vulkan path known: dropped until it has one) |
| F10 menu, F9 panel | Dear ImGui D3D12 backend | Dear ImGui Vulkan backend (`imgui_impl_vulkan`, same version, in `third-party/`) |
| Crash breadcrumbs | DRED, Aftermath D3D12 | `VK_EXT_device_fault`, `VK_NV_device_diagnostic_checkpoints`, Aftermath Vulkan |
| CPU-visible card memory | NVAPI CVV (`LARP_CVV`) | `DEVICE_LOCAL | HOST_VISIBLE` memory types (resizable BAR): no vendor API |

## Host requirements

Vulkan 1.3 with: `descriptorIndexing` (update-after-bind, partially bound, runtime arrays),
`VK_EXT_descriptor_buffer` (or `VK_EXT_mutable_descriptor_type` as the fallback), `bufferDeviceAddress`,
`scalarBlockLayout`, `shaderInt64`, `shaderInt16`/`shaderFloat16` (the translator's 16-bit paths),
`VK_EXT_subgroup_size_control` (32-lane waves; 64 where the console program needs them),
`VK_KHR_shader_maximal_reconvergence`, `VK_EXT_mesh_shader`, `VK_KHR_acceleration_structure` +
`VK_KHR_ray_query`, `VK_EXT_external_memory_host` (the title's memory seen by the card in place),
`VK_EXT_robustness2` (`robustBufferAccess2`, `nullDescriptor`: D3D12 reads zeros past a view's end
and through a null view, and the translation relies on both), `timelineSemaphore`, `synchronization2`, `dynamicRendering`, `VK_EXT_extended_dynamic_state` 1-3,
sparse binding and residency (reserved resources), `VK_EXT_shader_demote_to_helper_invocation`,
`VK_KHR_shader_quad_control` where present, `VK_EXT_shader_image_atomic_int64`,
storage images without format.

That is any current NVIDIA (RTX 20 and later) or AMD (RX 6000 and later) driver on Windows; Intel Arc
lacks some of it (64-bit image atomics) and would need fallbacks. Buffer views and root views begin
on 16 bytes (D3D12's rule for raw views, which `larp-gpu` keeps): a driver whose
`minStorageBufferOffsetAlignment` is more than 16 (Intel's Windows driver, 64) is warned of when the
device opens, as such views would read from the wrong place (NVIDIA's is 16, AMD's 4).
Where the driver has `VK_EXT_depth_bias_control` with `depthBiasExact`, a pipeline's constant
depth bias is counted in its depth format's least step and added as is, as D3D12 has it (shadow
maps biased as on the console's PC version); without it the driver's own step stands. *Checked:*
D32 and D16 targets read back on lavapipe.

## The host side, D3D12 → Vulkan

| D3D12 as `larp-gpu` uses it | Vulkan |
|---|---|
| `ID3D12Device`, queues (direct, compute, copy) | `VkDevice`, a graphics, an async compute and a transfer queue family |
| `ID3D12Fence` | timeline semaphores (CPU waits: `vkWaitSemaphores`) |
| command allocators, lists | command pools (one per recording thread and frame), command buffers |
| shader-visible CBV/SRV/UAV heap of 1,000,000 views, directly indexed (SM 6.6) | one descriptor buffer (or one update-after-bind mutable descriptor set) holding sampled images, storage images, uniform/storage texel buffers, storage buffers and uniform buffers at the same index: the SPIR-V reads `set 2, binding 0` as an array of each type |
| sampler heap, directly indexed | `set 3, binding 0`: a sampler descriptor buffer |
| root signature | one pipeline layout per stage kind: user data in push constants (`b0, space0`), root views as 64-bit buffer device addresses beside it, static samplers as immutable samplers in `set 0` |
| root constants beyond the push-constant limit (128 bytes is all that is guaranteed; 256 on current desktop drivers) | the user data in a per-draw ring buffer, its address in push constants |
| `CreatePlacedResource`, `CreateHeap` | `VkDeviceMemory` per heap, `vkBind{Buffer,Image}Memory` at the offset |
| `OpenExistingHeapFromAddress` (title memory) | `VK_EXT_external_memory_host` import of the same pages |
| reserved resources, `UpdateTileMappings` | sparse resources, `vkQueueBindSparse` |
| `ResourceBarrier` with resource states (70 call sites) | `vkCmdPipelineBarrier2`; image layouts tracked per subresource by the layer (D3D12 states carry no layout) |
| `OMSetRenderTargets`, clears | dynamic rendering (`vkCmdBeginRendering`), `vkCmdClearAttachments` / `vkCmdClearColorImage` |
| graphics and mesh pipeline states | pipelines with the D3D12-shaped state dynamic (extended dynamic state 3), formats from the PSO description; `VkPipelineCache` beside the translation cache |
| `ExecuteIndirect` with command signatures | `vkCmdDrawIndirectCount`, `vkCmdDispatchIndirect`, `vkCmdDrawMeshTasksIndirectCountEXT`. Every signature the layer makes has one argument and no root arguments (`draw.rs`'s `host_signature`), so none changes root constants per draw and nothing needs `VK_EXT_device_generated_commands` |
| query heaps, `ResolveQueryData` | query pools, `vkCmdCopyQueryPoolResults` |
| `WriteBufferImmediate` | `vkCmdUpdateBuffer` / `vkCmdFillBuffer` (ordered by a barrier), `VK_AMD_buffer_marker` where present |
| `BuildRaytracingAccelerationStructure` | `vkCmdBuildAccelerationStructuresKHR` (the layer already builds the host structures from the title's: `rt.rs`, `bvh.rs`) |
| `IDXGISwapChain`, `Present` | `VkSwapchainKHR` on `vkCreateWin32SurfaceKHR`, `vkQueuePresentKHR` |

The translated programs' binding contract (`larp_shader::emit`'s module comment) changes in one place:
registers become Vulkan bindings by a fixed rule, the same one `scripts/compile_spirv.py` applies to the
replacement programs:

- register space N → descriptor set N; binding = register + 0 (b), + 256 (t), + 512 (u), + 768 (s);
- `ResourceDescriptorHeap` → set 2, binding 0; `SamplerDescriptorHeap` → set 3, binding 0. Every
  view type the program reads through the heap is its own runtime array at that one binding
  (sampled and storage images per dimension and texel type, texel buffers, and raw and structured
  buffers as arrays of `{ uint[] }` storage blocks): the descriptor buffer or mutable descriptor set
  must hold each type at the heap index;
- user data (`b0, space0`): a uniform block of `uvec4` rows at set 0, binding 0 (not push constants:
  the title's root constants pass the 128 bytes Vulkan guarantees; the host fills it per draw from a
  ring buffer, or as an inline uniform block where it fits);
- root CBVs, SRVs and UAVs of root parameter n: `b<n>`, `t<n>`, `u<n>` in space 1 → set 1 at
  bindings n, 256 + n, 512 + n (a uniform block of 64 KiB, and `{ uint[] }` storage blocks); the
  ray-tracing structure of a ray-query site is `t<n>` there too;
- immediate samplers `s<n>, space0` → set 0, binding 768 + n (immutable samplers);
- stage inputs and outputs: `Location` = the signature register, `Component` = its first column;
  pixel targets at `Location` = the target number; a mesh program's per-primitive outputs at
  `Location` 16 + register, `PerPrimitiveEXT`. A pixel program behind a mesh program must read those
  inputs `PerPrimitiveEXT` too: the host links the pair by name (`larp_vk`'s `link.rs`).

## How it is built, in order

Each milestone builds and is checked on its own. Milestones 1 and 2 are checked offline (any OS, no
GPU). From milestone 3 on, each needs Windows, a GPU and the game to check.

1. **Replacement and layer programs to SPIR-V.** `scripts/compile_spirv.py` (replacements) and
   `larp-spirv` (the layer's). *Check:* every file compiles and passes `spirv-val`.
2. **The translator's SPIR-V backend** (`larp-shader`, `emit::spirv`, `emit::to_spirv`): the module
   `lower.rs` builds is written as SPIR-V instead of DXIL; control flow structured (merge and
   continue blocks), phis kept, each `dx.op` class mapped. *Check:* synthetic console programs
   (the tests' GFX10 assembler) translate to modules `spirv-val` accepts; then, with the game's
   programs, `larp translate --spirv` over the whole cache (the census reports which fail).
3. **A Vulkan device beside D3D12** (`larp-gpu`, feature `vulkan`): instance, device, queues,
   allocator, Win32 surface and swap chain, the overlay drawn with ImGui's Vulkan backend. *Check:*
   bandaid starts, shows the F10 menu over a cleared screen.
4. **Resources and memory**: heaps, placed and committed resources, title memory imported, the fed
   heap's copies, the texture paths, sparse resources. *Check:* the title's loading screen.
5. **Descriptors and pipelines**: the descriptor buffers, pipeline layouts, compute and graphics and
   mesh pipelines from the SPIR-V backend, barriers with layout tracking, dynamic rendering.
   *Check:* the menu, then the first scene.
6. **Ray tracing, indirect execution, queries.** *Check:* the city with shadows and reflections; the
   performance panel's timings.
7. **Presentation and the rest**: HDR, pacing and low latency, DLSS, FSR, frame generation,
   breadcrumbs. *Check:* each switch of the README.
8. **D3D12 removed** from the host side (or kept as a build feature while Vulkan is proven).

## Status

- [x] 1. `scripts/compile_spirv.py`: all 95 programs compile (85 replacements, 8 MVFG passes, NIS SDR
  and HDR) with dxc 1.10.2611 and pass `spirv-val --target-env vulkan1.3 --scalar-block-layout`. Six
  replacements needed `ret.x` → `ret` in their SPIRV-Cross `spvTextureSize(Texture1D ...)` helper (a
  scalar's swizzle as an `out` argument crashes dxc's SPIR-V backend); their DXIL is byte-identical.
  `[WaveSize(32)]` gives a warning: the host asks for 32-lane subgroups at pipeline creation.
- [ ] 2. SPIR-V backend for the translator: written, checked on synthetic programs; the game's
  programs not run through it yet.
  - `emit::spirv`: the module writer and `spirv::cfg`, which structures the translator's reducible
    control flow (merge and continue blocks, one exit per loop, selection merges by post-dominance,
    funnels where a region leaves to several places) and repairs SSA values whose definitions no
    longer dominate their uses. Fuzzed on random structured programs and random reducible graphs
    (`cargo test -p larp-shader spirv`; `LARP_CFG_CASES` and `LARP_CFG_BUDGET` for more).
  - `emit::bitcode::to_spirv`: every `dx.op` the translator emits, with D3D's semantics kept where
    Vulkan's differ (saturating float-to-integer conversion with NaN as 0, `firstbithigh` from the
    top, bit-field widths and offsets masked to 5 bits, vertex and instance numbers less their base,
    `SV_Position.w` as 1/w, `discard` as demote-to-helper, `GetAttributeAtVertex` through
    `SPV_KHR_fragment_shader_barycentric`, sample offsets known only at run time folded into the
    coordinates in texels of the level sampled, as Vulkan takes such offsets on gathers alone, and
    images that atomics address declared `R32ui`/`R32i`/`R32f`/`R64ui`/`R64i`). Float adds and
    multiplies are `NoContraction` (D3D does not fuse them; `LARP_SPIRV_CONTRACT=1` lets the
    driver).
  - Entry points: `emit::translate_spirv` and `translate_quad_masked_spirv` (a `HostShader` whose
    `spirv` holds the module), `rect_list_gs_spirv`.
  - Checks: the `int_image_load_tests` programs through the whole translator, among them every
    VALU, VOPC, SALU, MUBUF, DS and MIMG opcode alone, and DPP16, DPP8 and SDWA forms, in a
    compute, a pixel and a vertex program, in waves of 32 and of 64; a translated compute program sampling with
    run-time offsets and one adding to a texel through image atomics, run on a device
    (`larp-vk`'s `tests/translated.rs`); programs of every
    stage (vertex, pixel, compute, mesh, geometry) and every operation family built on the emitter
    directly; all pass `spirv-val --target-env vulkan1.3 --scalar-block-layout`.
  - Next: with the game's shader book, `LARP_BOOK=<file> cargo test -p larp-shader --release
    the_book_writes_valid_spirv -- --ignored --nocapture` translates every program for Vulkan and
    lists the commonest failures (`LARP_SPIRV_DUMP=<dir>` keeps the invalid modules).
- [x] 1b. The layer's programs: the 14 HLSL strings of `host.rs`, `indirect.rs`, `planes.rs`,
  `postfx.rs`, `rrdecode.rs` and `rt.rs` are files in `crates/larp-gpu/shaders/` (the D3D12 path reads
  the same text with `include_str!`). `larp-spirv`'s build script compiles them, `mvfg.hlsl`'s eight
  passes and NIS's two into 27 modules with a dxc that writes SPIR-V (`LARP_DXC_SPIRV`, `DXC`,
  `VULKAN_SDK`, the path), else takes the committed copies in `crates/larp-spirv/prebuilt/`
  (`LARP_SPIRV_PREBUILT=write` refreshes them; a build with dxc writes the same bytes). Root views of
  space 0 (t and u registers) are moved to set 1, where `larp-vk` pushes root views. *Checked:* all
  pass `spirv-val`, and a device under validation takes each (`cargo test -p larp-spirv`).
- [ ] 3-5. **`larp-vk`**, the host crate, written D3D12-shaped so that `larp-gpu`'s calls move over one
  for one, and tested on Mesa's lavapipe under the Khronos validation layer (`cargo test -p larp-vk`,
  every test fails on a validation error):
  - synchronization as D3D12 has it, checked by the layer's synchronization validation as well
    (`VK_KHRONOS_VALIDATION_VALIDATE_SYNC=true cargo test -p larp-vk -- --test-threads 1`, and
    `-p larp-d3d`; all pass): a `ResourceBarrier` call is one global memory barrier plus image
    barriers only where a layout changes (images stay in `GENERAL`); transfers into the same
    place are ordered as D3D12 orders them (a barrier only where one meets an earlier one's
    writes, as vkd3d-proton does); a queue's batches run one after another, each waiting for the
    one before on the queue's timeline, as `ExecuteCommandLists` calls do;
  - draw state set again only where it changed: viewports, scissors and the fixed state outlive
    pipeline changes (every graphics pipeline has them as dynamic state), the vertex input is
    set after each, and none of it allocates;
  - device and three queues, timeline-semaphore fences, heaps with placed buffers and images, the
    view and sampler heaps (mutable descriptors, or `VK_EXT_descriptor_heap`'s heaps), root
    layouts (user data in a dynamic uniform block, root views pushed; or mapped onto pushed
    data), barriers from D3D12 resource states;
  - compute pipelines (a translated GFX10 program runs and its stores are read back), graphics and
    mesh pipelines from a D3D12 pipeline description's state with dynamic rendering, image views,
    clears, viewports kept in D3D12's orientation, vertex and index buffers, texture copies, DXGI
    formats, a pipeline cache;
  - swap chains on window or headless surfaces: tearing, HDR10 and its metadata, frame latency,
    resize; a minimized window has none (the old one retired, Reflex's calls skipped and its mode
    kept for the next), and `Present` shows nothing and says `DXGI_STATUS_OCCLUDED`, a success,
    as DXGI does, until the window is shown again;
  - samplers from D3D12 descriptions (each made once and kept by the device: comparison, minimum
    and maximum, anisotropy, standard and custom border colors), typed buffer views, occlusion and
    timestamp query heaps resolved into buffers (reset after each resolve, as D3D12's need not be),
    the card's clock calibrated against `QueryPerformanceCounter` (`GetClockCalibration`, from
    `VK_KHR_calibrated_timestamps` or `EXT`'s: the overlay's and Tracy's card timings),
    and `ExecuteIndirect` of draws, indexed draws, mesh and compute dispatches with or without a
    count buffer (a dispatch count, which Vulkan lacks, through `larp-spirv`'s
    `vk.count_dispatch`);
  - ray-tracing structures from D3D12 build descriptions (indexed triangles, AABBs, instance
    descriptions as they are), build sizes, builds and updates in place, clones and compaction,
    compacted sizes, structures in the view heap and as root SRVs. *Checked:* ray queries find
    the instances, distances, primitives and front faces D3D12 gives;
  - crash breadcrumbs in place of device-removed data's (`DeviceOptions::breadcrumbs` or
    `LARP_VK_BREADCRUMBS=1`): each list marks the commands it begins and ends, by the pipeline's
    stages with `VK_AMD_buffer_marker`, else (NVIDIA) as the driver's checkpoints
    (`VK_NV_device_diagnostic_checkpoints`: nothing waits for them, so a crash happens as it
    does without breadcrumbs; after a loss each queue says the command its work began past and
    the one before which it all finished, `Device::lost_checkpoints`), else by buffer writes
    that close passes and wait; after a loss each list in flight says which of its commands
    were running, and `VK_EXT_device_fault` gives the fault's addresses (or the driver's reason
    for giving none). *Checked* here with buffer writes only (lavapipe has none of the three
    extensions); the checkpoints' markers' encoding by a unit test.
  - a command list released while its submission runs gives its Vulkan list back to its
    allocator (D3D12's commands are the allocator's memory; an application may release the
    list once submitted): dropped with the list, its command pool and breadcrumbs were
    destroyed under the running submission (a fault writing to a freed page). *Checked:* a list
    released while its submission waits at a fence copies what it recorded, under validation.
  - a root layout's user data set (set 0, made once per ring buffer and found by the ring's
    handle) goes with its ring: a destroyed buffer's handle may be given to the next one, which
    then found the old set and read the destroyed buffer's memory (the F9 panel, whose renderer
    made new upload buffers each frame, flickered). The set is kept spare and written for the
    next ring; a list forgets the set it bound at `begin`. *Checked:* a destroyed ring's set is
    the next ring's, and draws read the new ring, under validation.
  - the menu's renderer writes a frame's vertices, indices, user data and texels into one upload
    buffer per frame in flight, kept and grown as needed (it made three buffers, with their
    memory, at each present).
  - D3D12's fence events on a lost device: the thread that sets them took `vkWaitSemaphores`'
    `VK_ERROR_DEVICE_LOST` for a timeout, so an event a thread waited on was never set and the
    title stopped with no line in the log (the game's watchdog then crashed it). Now the device
    is removed (with its fault report and breadcrumbs) and every event set, and
    `GetCompletedValue` removes it too. An event not set after 10 s is said once, with the
    fence's value and, with breadcrumbs on, the lists the GPU has begun and not ended.
  - each D3D12 queue runs on a Vulkan queue of its own (the kind's first, then spare queues of
    its family: `larp_d3d::device_options` opens four of each): D3D12's queues run apart, so one
    may wait at a fence another signals only later; on one Vulkan queue that wait stops both for
    good (the layer's graphics and compute host queues, both direct, shared one and deadlocked:
    a fence one short, nothing running). Where a family has no queue left two share one, said
    once. *Checked* on a device with a second graphics queue (lavapipe has one: skipped).
  - validation's findings in play: a swap chain image's first move to presentable runs in its
    first present's submission, once acquired (not at creation); a user data set's pool holds
    descriptors for its static samplers; a sampler heap leaves 2048 of the device's samplers for
    a root signature's static ones (a pipeline layout counts both); compute derivatives
    (`VK_KHR_compute_shader_derivatives`, else NV's) are enabled for the replacement programs DXC
    compiled; the translator decorates a pixel program's integer built-in `Flat` once, however
    often it is loaded.
  - a barrier that discards an image's contents (from `State::Undefined`, as at a swap chain's
    acquire) changes its layout once the stages of the image's next use are done with it:
    with no source stages the change was ordered after nothing, the acquire's wait included.
  - the menu's renderer (`larp_vk::Ui`) in place of ImGui's DX12 backend, with ImGui's texture
    requests; `larp-imgui`'s bridge hands it the frame (feature `vulkan`: `Ui::new_vulkan`,
    `Ui::record_vulkan`, `cpp/draw_data.cpp`). *Checked:* real ImGui 1.93.1 frames (built with
    g++, ImGui's own font in place of DirectWrite's) drawn through it on lavapipe, three frames,
    under validation; the bridge's D3D12 parts need Windows to build.
  - what the upscalers' and frame generation's libraries are given on Vulkan (`larp_vk::sdk`):
    the device's handles (`Device::handles`) for NGX's `NVSDK_NGX_VULKAN_*` and AMD's
    `ffxCreateBackendVKDesc`, the instance and device extensions NGX asks for
    (`DeviceOptions::extra_*_extensions`, each enabled where the system has it), spare queues of
    their own for a library that submits itself, with each queue's lock (`Queue::hold`), a list to
    record into (`List::record_external`: no pass open; afterwards no pipeline is bound and the
    draw state is set again, as `larp-gpu`'s `after_foreign` expects), images handed over in an
    exact layout and taken back (`List::hand_over`, `take_back`), and resources as each names
    them: `NVSDK_NGX_Resource_VK` from views, `FfxApiResource` from images with
    `ffxApiGetSurfaceFormatVK`'s formats and the runtime's state for each of ours. The loader can
    be another library (`DeviceOptions::loader`, `LARP_VK_LOADER`): Streamline's
    `sl.interposer.dll`, which on Vulkan hooks the instance, device and swap chain made through
    it. *Checked:* a stand-in library's commands mid-list under validation, the handles, the
    extensions, the queue plan (unit-tested on several cards' families: lavapipe has one queue),
    and the structures' layouts against the headers'. Not checked here: the libraries themselves
    (they need an NVIDIA or AMD card). Their side in `larp-gpu` (`dlss.rs`, `ffx.rs`, `fsr.rs`,
    `fsrfg.rs`, `dlssfg.rs`, `skodar.rs`) is on these paths (below, under 6-8). On Vulkan:
    - DLSS, ray reconstruction and DLSS frame generation: NGX's Vulkan exports. Paths are
      `wchar_t`, which is UTF-32 off Windows (`sdk::ngx::wide`). The parameter maps' table of
      virtual functions is ordered by the Itanium ABI on Linux, not MSVC's, so `dlss.rs`'s
      `Layout` check must be run there.
    - FSR: AMD's Vulkan runtime (`amd_fidelityfx_vk.dll`; on Linux a build of the SDK's sources).
      FSR 4 exists for D3D12 alone, so Vulkan gets FSR 3.1's upscaler and frame generation.
    - Streamline exists for Windows only. Elsewhere frame generation is NGX's, which is already
      the default.
    - DittoSR is dropped (no Vulkan runtime).
  - the memory allocator: `TextureHeaps` replaces D3D12 Memory Allocator under `texheap.rs`,
    in Rust and with the shim's rules (`d3d12ma/shim.cpp`). Heaps are of one size, in two pools
    (textures of 128 KiB or less apart from the rest). A heap is made with the budget's leave,
    and past it only where no heap has room, which the result says. A texture larger than a heap
    gets one of its own. A piece goes back when its texture drops, and the counts match
    `larp_d3d12ma_bytes` and `_blocks`. Within a pool the piece is the best fit at the alignment
    the driver gives, and freed ranges join. An empty heap goes back while its pool keeps another
    empty one. `Device::memory_budget` (`VK_EXT_memory_budget`) stands in for DXGI's
    `QueryVideoMemoryInfo` in `cardmem.rs`. *Checked:* the bookkeeping by unit tests, including
    2,000 random textures taken and given back; pools, counts and the past-target path on a
    device; three textures in one heap keeping their own texels through copies; the budget on
    lavapipe. The layer's buffer heaps (`heaps.rs`) are its own code over placed buffers, which
    `larp-vk` has.
  - the rest of the list's D3D12 operations `larp-gpu` calls:
    - copies between textures (`List::copy_image`, `copy_resource`), with depth or stencil to
      and from color through a buffer of the list's own;
    - resolves (`List::resolve`) in the format named, an sRGB resolve averaging linear values
      as on D3D12;
    - `WriteBufferImmediate` (`List::write_immediate`);
    - markers and events as `VK_EXT_debug_utils` labels (`List::marker`, `begin_event`,
      `end_event`; `Device::set_name`), on wherever the loader has the extension;
    - reserved buffers and their tile mappings (`Buffer::reserved`, `Queue::map_tiles`: 64 KiB
      tiles, `Caps::sparse_buffers` and `sparse_strict` for tiers 1 and 2).

    *Checked* by readback under validation: depth to color and back, BC1 blocks to 8-byte
    texels, four-sample edges resolved both ways, and a heap's tile remapped elsewhere in a
    reserved buffer bringing its bytes. Copies between buffers and textures keep D3D12's
    footprints: a box of a volume's rows steps from slice to slice by the footprint's height
    (`Footprint::slice_height`), and the small mips of block-compressed textures, whose
    footprints are whole blocks, copy only as far as the mip reaches (Vulkan refuses more): a
    BC1 mip chain to, between and from textures, and rows of a volume both ways.
  - mesh pipelines link a pixel program's inputs to the mesh program's per-primitive outputs by
    name (`link.rs`): each moves to the output's `Location` and is decorated `PerPrimitiveEXT`,
    as D3D12's links by semantic. *Checked:* two triangles colored per primitive; with the link
    off the test fails.
  - the title's memory read in place (`inplace.rs`): `Heap::from_host` imports the process's
    own pages (`VK_EXT_external_memory_host`) at an address and length aligned to
    `Device::host_alignment`. Vulkan imports by address, so a section is imported through a view
    of it, which must stay mapped while the heap lives. As on D3D12 only buffers are placed there;
    images are refused. *Checked:* the card copies out what the CPU wrote and fills bytes the CPU
    then reads where they lie, with nothing copied in between. A buffer made without the import's
    handle type is caught by validation.
  - Reflex (`reflex.rs`) through `VK_NV_low_latency2` with `VK_KHR_present_id`, which is the
    swap chain's on Vulkan: `Swapchain::set_low_latency` (`NvAPI_D3D_SetSleepMode`, kept across
    a resize), `latency_sleep` (`NvAPI_D3D_Sleep`: the driver signals a timeline the call waits
    on), `latency_marker` (`NvAPI_D3D_SetLatencyMarker`), and `present_frame`, whose present and
    submission carry the frame's number. Where the device has no such extension each does
    nothing, as where NVAPI is missing. *Checked:* the path without the extension on lavapipe
    (frames shown, no sleep, markers ignored, no validation errors). The path with it needs an
    NVIDIA card.
- [ ] 6-8. **`larp-gpu` on Vulkan**, through `larp-d3d`: the D3D12 and DXGI interfaces `larp-gpu`
  calls, under the `windows` crate's names, over `larp-vk`. No D3D12 runtime, no Proton or vkd3d.
  - `larp-d3d`: devices, queues (waits held to the next batch, every batch signalling the queue's
    timeline), allocators and lists, committed, placed, reserved and pooled resources, views and
    heaps, root signatures read from their RTS0 bytes and fitted to each pipeline by its SPIR-V's
    bindings, compute, graphics and mesh pipelines (descriptions and streams), queries, command
    signatures, fences with events, debug markers; DXGI factories and adapters from the Vulkan
    devices, outputs from the monitors (HDR from the display configuration), swap chains whose
    back buffers are textures blitted into the acquired image at `Present`. *Checked* on
    lavapipe under validation: a compute dispatch with root constants, root views and a table,
    and a draw with an input layout, a clear and a copy back (`cargo test -p larp-d3d`).
    Typed buffer views are kept by their buffer once made; those no descriptor slot holds are
    retired whenever a buffer's views double (a ring viewed at ever new places would keep them
    all), destroyed once every queue has run what was sent before (the layer writes heap slots
    while programs read them), and lists hold the views they push until they are reset
    (*checked:* 2,000 views into one slot keep fewer than 512). Fence events wait in one thread
    a device, which also waits for a timeline each new event signals, so an event asked for
    during a wait is looked at at once.
  - `larp-gpu` and the `larp` program build for Windows against it (no D3D12MA, no `D3DCompile`):
    the layer's shaders are `larp-spirv`'s modules, textures are pooled by `larp-vk`'s
    `TextureHeaps`, and buffer views take 64-bit offsets as they are.
  - The title's programs go to pipelines as SPIR-V (`translate_spirv`, the shader cache's
    `shader.spv` entries, magic `VSH2`); each translation carries its stage's signature
    (`HostShader::signature`), from which the rectangle lists' geometry stage
    (`rect_list_gs_for`) and the quad mask's pixel stage (`quad_mask_ps_for`) are made.
  - Replacement shaders are SPIR-V: `apps/larp/build.rs` compiles them with the binding rule
    (pixel stages shifted as the translator's) into `target/shader-replace/<hash>.<stage>.spv`,
    and the layer checks their bindings from the module's own (`larp_vk::reflect`).
  - SDK modules on their Vulkan paths: DLSS and DLSS frame generation through NGX's Vulkan
    exports (the extensions NGX names asked for before the device is made), FSR and FSR frame
    generation through FidelityFX's Vulkan backend (`amd_fidelityfx_vk.dll`), each image handed
    over in the layout the SDK expects and taken back (`List::hand_over`, `take_back`). Skodar
    (DLSS frame generation shown by Streamline) loads Vulkan for the host device from
    `sl.interposer.dll` (`larp-gpu`'s `gpu::use_loader`), as Streamline's manual-hooking guide has it for
    Vulkan: its `vkCreateDevice` adds what its features need, its swap chain calls make and present
    the host's swap chain, and depth, motion vectors and the HUD-less colour are tagged as images
    with views (layout `GENERAL`). A device the interposer cannot make is made again with the
    system's loader, Skodar off. Not checked on a card yet. 1.2.2's own Streamline backend, which
    did the same through D3D12 proxies, is gone: `LARP_FG_BACKEND=streamline` chooses Skodar.
  - Pipelines are kept between runs in a `VkPipelineCache` (`vulkan.cache`, with `vulkan.names`
    for warming), checked against the device's cache id and dropped whole when the card or driver
    changed; below it the driver keeps compiled code in its own disk cache, which is what makes a
    pipeline seen before quick. The device's cache is held whole in memory (601.6 MB for 2,566
    pipelines), so it keeps only the pipelines drawn with and compute pipelines.
    With `warm_up = all` (the default, `LARP_WARM=all`) the start makes every listed pipeline
    (the title's ~84,000, ~90,000 with quad mask variants) while the menu is held: a graphics
    pipeline (or variant) no draw has asked for is made without the device's cache
    (`larp_vk::uncached`), so only the driver's disk cache keeps it, and released; `vulkan.warmed`
    lists those made so for this build and driver, and the next start passes over them
    (`larp-gpu` `pipeline/warmed.rs`). A draw that asks for one later makes it again from the
    driver's cache, skipped meanwhile. Translations are kept compressed in memory (zlib level 4,
    about 3.4 times smaller) and read back when a pipeline is made. Compiles in the normal path took
    some 40 to 70 ms (mean of 5 s) on an RTX 3080 (621.47); the 6 to 10 s compiles seen with
    pipeline binaries were the capture's. `warm_up = used` (`LARP_WARM=used`) makes compute
    pipelines and the graphics ones earlier runs drew with (some 4,000) and the rest at their
    first draw.
  - `LARP_VK_BINARIES=1` keeps title pipelines pipeline by pipeline as `VK_KHR_pipeline_binary`'s
    binaries (`larp_vk::binaries`, `larp-gpu` `pipeline/binaries.rs`: `vulkan.bins`,
    `.idx`, `.id`, `.warm`), given back only to a create info with the driver's same global key.
    Off by default: on NVIDIA a pipeline's binaries were some 1.8 MB compressed (165 GB for all),
    and capturing them bypasses the driver's disk cache, so every pipeline was compiled cold.
    Without it, binaries an earlier run kept are deleted.
    The log's `queued` is what the workers were handed, `not_queued_until_drawn` what waits.
  - Ray tracing's structure memory (the title's blocks) is made whole, never reserved: Vulkan
    builds no acceleration structure in a buffer with sparse residency, and a run that did lost
    the card in a pass of traces (an instruction-pointer fault, one unmapped page). The
    positions' pool, read as a storage buffer, stays reserved.
  - Dual-source blending: where target 0 blends with `SRC1` factors, the pixel program's output
    at `Location` 1 (`SV_Target1`) moves to `Location` 0, `Index` 1 at pipeline creation
    (`link::dual_source`), as Vulkan reads the second source.
  - A root SRV or UAV whose offset in its buffer is off `minStorageBufferOffsetAlignment` (16 on
    NVIDIA; D3D12 asks 4) is read from below by the program; such a binding is said once per
    pipeline and binding, by name. The first it named was ours: the indirect clamp's output
    slots were packed 12 bytes apart, so one at 24 was written from 16 and the dispatches it
    drove read their group counts shifted (the card was lost some 45 s into the world's load,
    in the same dispatches every run). A list's indirect slots are on 256 bytes now, and the
    clamp's sources rebased past 4 GiB too.
    A pipeline the cache lacks takes the driver some 2 s to compile (one worker); the cache is
    saved every 30 s while the title is held at its menu for them, once when the hold ends, every
    2 minutes in play and at the end, so a first start closed early keeps what it compiled. Every
    5 s while pipelines are made the log says how many, how many came from the cache, and the
    compiles' mean time (`pipelines the last 5 s`).
  - No D3D12 or DXGI of the system in the build: no Agility SDK, no PIX, the ImGui bridge draws
    through `larp_vk::Ui` only (the menu preview on a headless device), the launcher's window
    on a `larp-vk` swap chain, and `larp translate --pipelines` makes its pipelines from SPIR-V
    with `larp-vk`'s root signatures and pipelines (`LARP_SOFTWARE=1` on a software device; a
    test makes one on lavapipe).
    *Checked:* `bandaid.exe`, `bandaid-launcher.exe` and `larp-gpu`'s tests build and link for
    `x86_64-pc-windows-gnu` with MinGW, the C++ included, and neither program imports `d3d12.dll`
    or `dxgi.dll` (Vulkan's loader is opened at run time). Not run: Wine cannot run them here.
  - Barriers on compute and copy lists name only the stages and accesses their queue's family
    has (`larp_vk::list::queue_masks`): the title names graphics stages there, which Vulkan
    forbids and NVIDIA's driver crashed on. Buffers and images are shared by every queue family
    (`CONCURRENT`), as D3D12 shares resources between queues with no ownership transfers.
  - An interface's bits are its object's address (`larp_d3d::Shared`, an `Arc` held by the
    address `Arc::into_raw` gives), as a COM pointer's are: the layer fills `pResource` of
    barriers and copy locations both by copying an interface and with its `as_raw`, and an
    `Arc` read from an `as_raw` named the object 16 bytes off (the texture barriers' discarded
    images were garbage, which NVIDIA's driver crashed on in `vkCmdPipelineBarrier2`, and texture
    copies read their resources wrong).
  - The view heap's limit on NVIDIA: one descriptor set takes about 1,048,576 views (on D3D12,
    NVIDIA's driver capped shader-visible heaps at 1,000,000 as well, `PORTABLE_VIEWS`), so the
    title's 1,245,184 slots are cut to 606,782 and the rest read null, as they were there.
    `VK_EXT_descriptor_buffer` does not lift it: its layouts cannot be update-after-bind, so the
    per-stage limits (`maxPerStageDescriptorSampledImages`, 1,048,576 on NVIDIA) still bound the
    heap, and vkd3d-proton keeps its heaps at 1,000,000 with it. `VK_EXT_descriptor_heap`
    (heaps sized by `maxResourceHeapSize`) does not lift it far on NVIDIA either: 32 MiB of
    32-byte views is 1,048,576, less the driver's reserved range, so 1,045,551 views
    (`DescriptorHeaps::most_views`), and the card's texture header pool is 2^20 besides.
  - So a host heap that cannot hold the title's slots and the layer's own regions side by side
    maps them (`larp_shader::emit::view_map`, `descriptor/host.rs` `Slots`): a title slot is
    given a host slot when the title first writes a view there, and back when its record names
    no view any more (after the submissions that may read it). A title slot below the room is
    its own host slot where that is free, as on a heap that holds them all; others take free
    host slots from the top of the room down. Shaders read the host slot of a slot they compute
    from a table of one dword per title slot (`SLOT_SLOTS`, a root SRV), one load per distinct
    index in a block; table lists already hold host slots. The strides and shifts tables are
    indexed by host slot. The heap stays at 1,000,000 views on NVIDIA even with descriptor
    heaps (1,045,551 would fit): the replacement shaders name slots of that layout (the heap
    view at 606,783, the null slot at 999,999), and index the heap by title slots read from
    memory, which keep their numbers below 606,782. The title had at most 65,234 views at once
    in a world load; the log's `host view heap: title slots` lines say how many are in use.
  - A pipeline made with a layout may not run in a list that binds descriptor heaps (the
    extension makes the two models exclusive; the heaps read as poison afterwards): the
    layer's own count pass for dispatches with a count buffer is a heap pipeline there, its
    constants in push data. It ran between the batch cull's indirect dispatches, which then
    faulted at the world load.
  - Push data is one for both bind points. A draw after a dispatch whose graphics pipeline was
    still bound (D3D12 keeps one pipeline of each kind) bound nothing, so it ran on the
    compute program's push data, and its root arguments were applied to the compute point's
    layout: the mesh draws of the world load read root views at the compute program's
    addresses, or at the 64 KiB of zeros at the heap buffer's end and past it (the fault's
    page was the one after that buffer, the same in every run). `List::bind_root` now makes
    the point it binds for the one root arguments go to, and pushes its data where the other
    point's is held (`a_draw_after_a_dispatch_reads_its_own_root_arguments`).
  - The heap path (`VK_EXT_descriptor_heap`, on where the driver has it; `LARP_VK_HEAPS=0` keeps
    the set path above): each shader-visible heap is one host-visible buffer (the card's
    mapped memory where it has some) holding the view heap, the sampler heap, the ranges the
    driver reserves and 64 KiB of zeros. Views are written there with `vkWriteResourceDescriptorsEXT`
    and copied as bytes; heaps are bound by address (`vkCmdBindResourceHeapEXT`) only when they
    change. Pipelines have no layout: each shader's sets and bindings are mapped
    (`VkShaderDescriptorSetAndBindingMappingInfoEXT`) onto the heaps (sets 2 and 3), onto the
    pushed data (`vkCmdPushDataEXT`; the user data's address per stage, then 8 bytes per
    pushed descriptor) and, for static samplers, onto samplers embedded in the pipeline. A
    table's images, texel buffers, samplers and storage buffers are pushed as their slot's index
    in the bound heap, so a draw reads no descriptor on the CPU and a table's buffers keep
    their bounds; root views and CBVs are pushed as addresses (any alignment, so the
    misaligned root views of the set path read right; a null one reads zeros). A heap holds
    as many views as the title asks, up to the driver's heap size, plus a spare null view.
  - A list holds each pipeline state it binds until its allocator is reset (after the card has
    run it): Vulkan pipelines are destroyed when released, so a state let go of while a list
    that ran it was in flight freed the code the card was running (an instruction-pointer
    fault), and a new state made at its address passed for the bound one.
## Direct path: larp-gpu on larp-vk, larp-d3d removed

The game's D3D12.X calls go to `larp-gpu` (and its programs to `larp-shader`), which records
into `larp-vk`, a thin layer over the Vulkan API. `larp-d3d`, the PC D3D12 that `larp-gpu` was
first moved onto unchanged, goes away in steps, each built, tested and played:

1. Root arguments: bound by `larp-vk`'s list itself (`bind.rs`: a pipeline's `RootMap`, slots,
   addresses and root constants set per bind point, applied by `flush_root`). *Done:*
   `larp-d3d`'s lists only turn handles into slots.
2. Descriptors: `larp-gpu` writes Vulkan views into the heaps without D3D12 view descriptions.
   *Done:* the title's view words become a `larp_vk::TexView` (format, view type, levels,
   layers, component mapping) in `larp-gpu` (`descriptor/host.rs`, `tex_view`), and buffer views
   bytes and a format (`byteviews.rs`). With descriptor heaps, a shader-visible slot is encoded
   from that description (`View::Image`, `View::Texel`): no `VkImageView` or `VkBufferView` is
   made, looked up in the resource's view cache or kept, for the game's views or the layer's.
   The set path still makes each view once per resource, as before. A view encoded this way is
   checked as `vkCreateImageView` would check it (levels and layers in the image; a 1D, 2D or 3D
   view of one layer; cubes of six square layers, only of an image made cube-compatible, which
   is only a square one) and left null with a warning otherwise.
3. Draws, dispatches and indirect execution: `larp-gpu` binds, flushes and draws on the
   `larp-vk` list. *Done:* `Sent::run` applies the queued heaps, root signatures, pipelines and
   arguments and records the draw under one lock.
4. Resources and memory, queues and fences, pipelines and root signatures (no RTS0 bytes made
   and read back), then the swap chain, the menu and the SDKs; then `larp-d3d` is deleted.
   *Root signatures done:* `larp-gpu`'s are made from their description
   (`pso::root_of`); the bytes, which name its pipelines in the cache, are made alongside and
   not parsed back.
   - Barriers: a list holds the barriers asked for since its last command and records them as
     one `vkCmdPipelineBarrier2` before the next command (their stages and accesses joined,
     which orders all each did; two layout changes of one image are never joined). The title's
     barrier groups (`Barrier`, which all of its orderings and the layer's own waits are, with
     their discards) and `ResourceBarrier` alike: a run of them costs the card one wait instead
     of one each. Release builds are made with one code generation unit a crate. `larp-gpu`'s
     barriers (`barriers.rs` `record`: the title's groups, its waits for earlier work and the
     layer's own) go to the Vulkan list itself, their sync and access bits turned into stages
     and accesses by `larp_vk::d3d12` (`barrier_sync`, `barrier_access`): no D3D12 barrier
     groups are made, and the host device is no longer asked for enhanced barriers.
   - A draw's flush borrows its pipeline state and root map (no reference counts taken at each
     draw); user data that reads none points at the bound view heap's zeros (no upload); a
     root argument's push entry is found by binary search.
   - From the first long run of the title on Vulkan (an RTX 3080, descriptor heaps; 6.5 minutes
     of its menus at 60 frames a second, then a stall as the world loaded): textures' first
     layouts are set by a batch of their own, which waits only for the init batch before it
     (carried with the title's `Wait`s, a queue waiting on a fence another queue signals later
     held that queue too: no list ran again), so the init fence only rises and always comes; a
     stalled fence event names each queue's last batch and its waits; a sampler heap
     may be as large as the device's (D3D12's 2048: the spare sampler is the last slot where
     there is no room past it, and every slot starts as a default sampler); each embedded static
     sampler has one create info for the device's life; and a vertex or geometry program gets an
     output, never written, at each location a pixel program reads that it writes none of.
   - The rest, in this order, each step built, tested and played; `larp-d3d` is deleted last:
     1. *Done:* a resource is a `larp_vk::Resource` (`resource.rs`: the buffer, image or pooled
        image, its ray-tracing structures), which the Vulkan device finds by address
        (`Device::buffer_at`) and lists for its first layout (`Device::take_new_textures`);
        `larp-d3d`'s `ID3D12Resource` holds one (`native`) with what D3D12 says of it.
     2. *Done:* the layer's copies, barriers, resolves, queries, markers, immediate writes and
        ray-tracing builds and copies, and the title's texture copies, recorded straight on
        the Vulkan list of a host list from native resources (`larp-gpu` `rec.rs`).
     3. *Done:* the layer's descriptors written from native resources and `larp-vk`'s views
        (`larp-gpu` `views.rs`; render-target and depth views parsed from the title's
        descriptions there), and its clears read the target from the slot. A resource keeps
        its Vulkan views (`larp_vk::Resource::image_view`, `buffer_view`), and a slot holds a
        `larp_vk::Desc`. Null views of any dimension are one Vulkan null descriptor.
     4. *Done:* a resource's description, address and mapping read from the native resource
        (`larp_vk::Resource::desc`, a `D3D12_RESOURCE_DESC` in layout, `address`, `rec::map`).
     5. *Done:* resources and heaps made natively (`larp-gpu` `res.rs`): `larp-gpu` holds
        `Arc<larp_vk::Resource>` and `Arc<larp_vk::Heap>`, made by `Resource::made` with a
        `Place` (committed, placed, reserved, pooled), no `ID3D12Resource` or `ID3D12Heap`.
        What D3D12 kept as private data (memory accounts, heap pieces, the heap a resource
        lies in, the end of a texture shown) is a resource's keepsakes (`Resource::keep`),
        dropped with it; tile mappings go to the queue as `larp_vk::TileRange`s
        (`ID3D12CommandQueue::map_tiles`). The swap chain's buffers are still `larp-d3d`'s,
        read through `native()`, until step 9.
     6. *Done:* command lists owned by `larp-gpu` (`cmd.rs`: `List` and `Allocator`, the
        Vulkan list, its ring of upload memory and its root binder). The layer's passes and the
        title's draw state record through `rec.rs` (`Pass`: root signatures, pipelines, root
        arguments, heaps, targets, viewports, draws, dispatches), and closed lists go to a
        queue as Vulkan command buffers (`cmd::execute`, gathered on the stack, through
        `ID3D12CommandQueue::execute`). Making a list cannot fail, so the layer's own lists and
        allocators are made where they are needed, with no error paths. A lost device's report
        names what lies at each faulting address (`larp_vk::Device::fault_ranges`: the copy of
        title memory and the host heaps around it); the breadcrumbs are in larp-vk's log.
     7. *Done:* queues, fences and submission in `larp-vk` (`lanes.rs`): a `Lane` is a D3D12
        queue (batches in order, `Wait`s carried by the next batch, textures' first layouts
        in batches of their own, a Vulkan queue of its own where the family has one), and
        `Lanes` holds what they share: the init fence, retired views, whether the device is
        lost (told once, with the fault report and breadcrumbs) and the fence events' thread
        (`on_reached`, which sets an event by a function and an argument, no allocation).
        `larp-gpu` holds `Arc<Lane>`s and its own fences (`sync.rs`); `larp-d3d`'s queue and
        fence wrap them, and the swap chain gets the host's graphics lane (`queue_of`). The
        card's clock is the device's (`gpu_clock`); `LARP_GPU_PRIORITY`, which Vulkan's equal
        queue priorities made a no-op, is gone.
     8. Root signatures, pipelines and descriptor heaps.
        - *Done:* root signatures and pipelines. `larp_vk::RootSignature` (`signature.rs`)
          holds the description (`RootDesc`: parameters, ranges, static samplers as plain
          numbers), its DXBC `RTS0` form (serialized and parsed), the static samplers (the
          device's sampler cache, which `larp-d3d` no longer duplicates) and the layouts
          matched to each set of shader bindings (`layout`, with `larp_vk::reflect`, which
          moved from `larp-d3d`). `larp-gpu` holds `Arc<larp_vk::RootSignature>`
          (`pso::Root`) and its own pipelines (`pso::Pso`: the Vulkan pipeline, its root map,
          its name), made from D3D12's descriptions by `larp_d3d::pipeline::native_compute`,
          `native_graphics` and `native_stream`, which take the root signature apart from
          the description (its `pRootSignature`, or a stream's root subobject, is left null).
          A host list keeps the pipelines and root signatures its commands name
          (`keep_pso`, `keep_root`). `larp-d3d`'s COM objects wrap the same native ones.
        - *Done:* descriptor heaps. `larp_vk::SlotHeap` (`slot.rs`) holds a heap's slots, each
          a `Desc` behind its own address (the handle), and, shader-visible, its Vulkan
          descriptors; `copy_slots`, `read_slot`, `write_slot` and `described` work on
          handles. `larp-gpu` holds `Arc<larp_vk::SlotHeap>` (`slots::Heap`): a heap's start
          is its `base()` and every increment `larp_vk::INCREMENT`, with no queries of the
          device. Host lists keep the heaps their commands name as they keep pipelines.
        - *Done:* command signatures and query heaps. A command signature is what each
          command runs and its stride (`cmd::Signature`, `larp_vk::Indirect::from_d3d12`):
          nothing is made or cached. `larp-gpu`'s query heaps are `larp_vk::QueryHeap`s
          (`rec::query_heap`), owned by their chunks as before.
     9. The swap chain, the device, the menu and the SDKs.
        - *Done:* the swap chain. `larp_vk::Presenter` (`present.rs`) is DXGI's flip-model
          swap chain on a lane: buffers of the caller's that lists draw into, each present
          copied into the Vulkan swap chain's image once the lane's work before it has run;
          resized, put in HDR10 and given its metadata itself; the window's size is the
          surface's (`Surface::of_win32`). Reflex's calls go to the latest presenter made
          (`larp_vk::reflex`, which was `larp-d3d`'s `latency`). `larp-gpu` holds
          `Arc<larp_vk::Presenter>` (host and frame generation present through it, HDR is
          set on it); `larp-d3d`'s swap chain wraps one. The composition mode DXGI's
          `GetFrameStatisticsMedia` never told on Vulkan is gone from the `front` line, and
          the tearing query with it (interval 0 is Vulkan's immediate or mailbox mode).
        - *Done:* the device. `larp-gpu`'s host holds its own (`gpu.rs`: the `larp-vk` device,
          its lanes and the descriptor heaps' layouts), made with the options the SDKs ask for
          before it (`ask_extensions`, `use_loader`, `use_pipeline_cache`, validation for
          `LARP_D3D12_DEBUG`, breadcrumbs for device-removed data), on the card
          `LARP_D3D12_ADAPTER` names in Vulkan's card list (`gpu::cards`). What D3D12 answered
          through `CheckFeatureSupport` is read from the device's capabilities where it is
          asked (ray queries, mesh shaders, depth bounds, sparse buffers, wave sizes, card
          memory the processor maps, format support); copyable footprints, allocation sizes and
          ray-tracing prebuild sizes are the device's own (`footprints`, `allocation`,
          `prebuild`); the card's maker, name and driver are the card list's; the memory budget
          is `VK_EXT_memory_budget`'s; HDR is Windows' display configuration. No DXGI factory,
          adapter, output, info queue or debug interface is left in `larp-gpu`. Textures are
          always castable (a Vulkan image takes views of any format of its size), so the
          `ID3D12Device10` path is gone.
        - *Done:* root signatures without the system's `d3d12.dll`. The title's
          `D3D12SerializeRootSignature` (and its versioned form) serialize with `larp-vk`'s
          `RTS0` writer into a blob object of `larp-gpu`'s, and its deserializer reads with
          `RootDesc::parse`; the layer's own root signatures go from their description to
          `larp_vk::RootSignature` with no blob between (`pso::root_from`).
     10. *Done:* `larp-d3d` deleted. The D3D12 data types are `larp-gpu`'s (`d3d12/types.rs`,
         generated by `scripts/gen_d3d_types.py` from the `windows` crate's bindings with what
         `larp-gpu` names, a COM pointer as the raw pointer the title passes), with the
         descriptions' conversion beside them (`d3d12/root.rs`, `d3d12/pipeline.rs`). The
         layer's own programs are made from `larp_spirv`'s words (`Pso::program`). `larp-shader`'s
         host checks make `larp_vk::RootSignature`s and pipelines directly; the launcher's window
         draws into a `larp_vk::Swapchain`'s images. The tests that went through `larp-d3d` are
         `larp-vk`'s: the root binder as `larp-gpu` drives it (`tests/binder.rs`: a draw, a
         dispatch with root views, and a draw reading its own arguments after it), lanes of one
         kind waiting on each other with and without new textures' first layouts, and typed
         buffer views retired.
5. Then the per-draw cost that remains, which is `larp-gpu`'s own: its work for the title's
   state (tables, title memory checks, tracking), which any design has. Measured first with its
   breakdown (`LARP_PAR_PARTS=1`, `series-s-profile.cmd`) on the title, then cut where the time
   is. The line "bandaid translation parts" splits it: `State::bind` and its table walk are
   `larp-gpu`'s Xbox-side work; "larp-vk recording" is everything `Sent::run` does for each
   draw, dispatch, mesh draw and indirect execution; "views created" and "view slots made from
   records" are the descriptor writes of step 2.

  - Next: the game on Windows 11 (an NVIDIA, AMD or Intel card with a Vulkan 1.3 driver), with
    `larp translate --pipelines` over the game's shaders first.
