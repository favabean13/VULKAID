//! D3D12's graphics-state enumerations, by value, as Vulkan's. `larp-gpu` reads the title's
//! pipeline descriptions as D3D12 gives them; these turn each field into what a
//! [`GraphicsDesc`](crate::GraphicsDesc) takes. Values D3D12 does not define give `None`.
//! The title's enhanced barriers' sync and access bits likewise become stages and accesses.

use ash::vk;

/// `D3D12_BLEND`.
pub fn blend(v: u32) -> Option<vk::BlendFactor> {
    use vk::BlendFactor as B;
    Some(match v {
        1 => B::ZERO,
        2 => B::ONE,
        3 => B::SRC_COLOR,
        4 => B::ONE_MINUS_SRC_COLOR,
        5 => B::SRC_ALPHA,
        6 => B::ONE_MINUS_SRC_ALPHA,
        7 => B::DST_ALPHA,
        8 => B::ONE_MINUS_DST_ALPHA,
        9 => B::DST_COLOR,
        10 => B::ONE_MINUS_DST_COLOR,
        11 => B::SRC_ALPHA_SATURATE,
        14 => B::CONSTANT_COLOR,
        15 => B::ONE_MINUS_CONSTANT_COLOR,
        16 => B::SRC1_COLOR,
        17 => B::ONE_MINUS_SRC1_COLOR,
        18 => B::SRC1_ALPHA,
        19 => B::ONE_MINUS_SRC1_ALPHA,
        20 => B::CONSTANT_ALPHA,
        21 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => return None,
    })
}

/// `D3D12_BLEND` of an alpha factor: the color factors read alpha there, as D3D12 has it.
pub fn blend_alpha(v: u32) -> Option<vk::BlendFactor> {
    use vk::BlendFactor as B;
    Some(match blend(v)? {
        B::SRC_COLOR => B::SRC_ALPHA,
        B::ONE_MINUS_SRC_COLOR => B::ONE_MINUS_SRC_ALPHA,
        B::DST_COLOR => B::DST_ALPHA,
        B::ONE_MINUS_DST_COLOR => B::ONE_MINUS_DST_ALPHA,
        B::SRC1_COLOR => B::SRC1_ALPHA,
        B::ONE_MINUS_SRC1_COLOR => B::ONE_MINUS_SRC1_ALPHA,
        B::CONSTANT_COLOR => B::CONSTANT_ALPHA,
        B::ONE_MINUS_CONSTANT_COLOR => B::ONE_MINUS_CONSTANT_ALPHA,
        b => b,
    })
}

/// `D3D12_BLEND_OP`.
pub fn blend_op(v: u32) -> Option<vk::BlendOp> {
    use vk::BlendOp as O;
    Some(match v {
        1 => O::ADD,
        2 => O::SUBTRACT,
        3 => O::REVERSE_SUBTRACT,
        4 => O::MIN,
        5 => O::MAX,
        _ => return None,
    })
}

/// `D3D12_LOGIC_OP`.
pub fn logic_op(v: u32) -> Option<vk::LogicOp> {
    use vk::LogicOp as L;
    Some(match v {
        0 => L::CLEAR,
        1 => L::SET,
        2 => L::COPY,
        3 => L::COPY_INVERTED,
        4 => L::NO_OP,
        5 => L::INVERT,
        6 => L::AND,
        7 => L::NAND,
        8 => L::OR,
        9 => L::NOR,
        10 => L::XOR,
        11 => L::EQUIVALENT,
        12 => L::AND_REVERSE,
        13 => L::AND_INVERTED,
        14 => L::OR_REVERSE,
        15 => L::OR_INVERTED,
        _ => return None,
    })
}

/// `D3D12_COMPARISON_FUNC` (`NONE`, 0: never, as no test).
pub fn compare(v: u32) -> Option<vk::CompareOp> {
    use vk::CompareOp as C;
    Some(match v {
        0 | 1 => C::NEVER,
        2 => C::LESS,
        3 => C::EQUAL,
        4 => C::LESS_OR_EQUAL,
        5 => C::GREATER,
        6 => C::NOT_EQUAL,
        7 => C::GREATER_OR_EQUAL,
        8 => C::ALWAYS,
        _ => return None,
    })
}

/// `D3D12_STENCIL_OP`.
pub fn stencil_op(v: u32) -> Option<vk::StencilOp> {
    use vk::StencilOp as S;
    Some(match v {
        1 => S::KEEP,
        2 => S::ZERO,
        3 => S::REPLACE,
        4 => S::INCREMENT_AND_CLAMP,
        5 => S::DECREMENT_AND_CLAMP,
        6 => S::INVERT,
        7 => S::INCREMENT_AND_WRAP,
        8 => S::DECREMENT_AND_WRAP,
        _ => return None,
    })
}

/// `D3D12_FILL_MODE`.
pub fn fill(v: u32) -> Option<vk::PolygonMode> {
    Some(match v {
        2 => vk::PolygonMode::LINE,
        3 => vk::PolygonMode::FILL,
        _ => return None,
    })
}

/// `D3D12_CULL_MODE`.
pub fn cull(v: u32) -> Option<vk::CullModeFlags> {
    Some(match v {
        1 => vk::CullModeFlags::NONE,
        2 => vk::CullModeFlags::FRONT,
        3 => vk::CullModeFlags::BACK,
        _ => return None,
    })
}

/// `D3D12_PRIMITIVE_TOPOLOGY_TYPE`: a topology of the class, which a list's topology may change
/// within (`IASetPrimitiveTopology`).
pub fn topology_type(v: u32) -> Option<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as T;
    Some(match v {
        1 => T::POINT_LIST,
        2 => T::LINE_LIST,
        // (UNDEFINED is refused at creation in D3D12 but for mesh pipelines)
        0 | 3 => T::TRIANGLE_LIST,
        4 => T::PATCH_LIST,
        _ => return None,
    })
}

/// `D3D_PRIMITIVE_TOPOLOGY` (`IASetPrimitiveTopology`), with the control points of a patch list.
pub fn topology(v: u32) -> Option<(vk::PrimitiveTopology, u32)> {
    use vk::PrimitiveTopology as T;
    Some(match v {
        1 => (T::POINT_LIST, 0),
        2 => (T::LINE_LIST, 0),
        3 => (T::LINE_STRIP, 0),
        4 => (T::TRIANGLE_LIST, 0),
        5 => (T::TRIANGLE_STRIP, 0),
        6 => (T::TRIANGLE_FAN, 0),
        10 => (T::LINE_LIST_WITH_ADJACENCY, 0),
        11 => (T::LINE_STRIP_WITH_ADJACENCY, 0),
        12 => (T::TRIANGLE_LIST_WITH_ADJACENCY, 0),
        13 => (T::TRIANGLE_STRIP_WITH_ADJACENCY, 0),
        33..=64 => (T::PATCH_LIST, v - 32),
        _ => return None,
    })
}

/// `D3D12_COLOR_WRITE_ENABLE` bits (the same bits).
pub fn write_mask(v: u8) -> vk::ColorComponentFlags {
    vk::ColorComponentFlags::from_raw(u32::from(v) & 0xf)
}

/// D3D12's barrier sync bits (`D3D12_BARRIER_SYNC`) as Vulkan's stages.
pub fn barrier_sync(bits: u32) -> vk::PipelineStageFlags2 {
    use vk::PipelineStageFlags2 as S;
    if bits & 0x1 != 0 {
        return S::ALL_COMMANDS;
    }
    let pairs: [(u32, S); 16] = [
        (0x2, S::ALL_GRAPHICS),
        (0x4, S::INDEX_INPUT),
        // (D3D12's vertex shading reads vertex buffers: Vulkan's attribute fetch is a stage of its
        // own, outside the shaders')
        (
            0x8,
            S::from_raw(S::VERTEX_ATTRIBUTE_INPUT.as_raw() | S::PRE_RASTERIZATION_SHADERS.as_raw()),
        ),
        (0x10, S::FRAGMENT_SHADER),
        (
            0x20,
            S::from_raw(S::EARLY_FRAGMENT_TESTS.as_raw() | S::LATE_FRAGMENT_TESTS.as_raw()),
        ),
        (0x40, S::COLOR_ATTACHMENT_OUTPUT),
        (0x80, S::COMPUTE_SHADER),
        (
            0x100,
            S::from_raw(S::COMPUTE_SHADER.as_raw() | S::FRAGMENT_SHADER.as_raw()),
        ),
        (0x200, S::ALL_TRANSFER),
        (0x400, S::ALL_TRANSFER),
        (0x800, S::DRAW_INDIRECT),
        (
            0x1000,
            S::from_raw(
                S::VERTEX_ATTRIBUTE_INPUT.as_raw()
                    | S::PRE_RASTERIZATION_SHADERS.as_raw()
                    | S::FRAGMENT_SHADER.as_raw()
                    | S::COMPUTE_SHADER.as_raw(),
            ),
        ),
        (
            0x2000,
            S::from_raw(
                S::VERTEX_ATTRIBUTE_INPUT.as_raw()
                    | S::PRE_RASTERIZATION_SHADERS.as_raw()
                    | S::COMPUTE_SHADER.as_raw(),
            ),
        ),
        (0x4000, S::ACCELERATION_STRUCTURE_COPY_KHR),
        // (a fill, `ClearUnorderedAccessView*`'s: synchronization validation counts it a copy)
        (
            0x8000,
            S::from_raw(S::CLEAR.as_raw() | S::COPY.as_raw() | S::COMPUTE_SHADER.as_raw()),
        ),
        (
            0x180_0000,
            S::from_raw(
                S::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw()
                    | S::ACCELERATION_STRUCTURE_COPY_KHR.as_raw(),
            ),
        ),
    ];
    pairs
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .fold(S::NONE, |s, (_, v)| s | *v)
}

/// One side of a D3D12 barrier (a sync and an access) as Vulkan's stages and accesses:
/// [`barrier_sync`] and [`barrier_access`], with unordered access in the UAV clear's sync also
/// the transfer write of the fill that clear records.
pub fn barrier_scope(sync: u32, access: u32) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let (mut stages, mut accesses) = (barrier_sync(sync), barrier_access(access));
    if sync & 0x8000 != 0 && accesses.contains(A::SHADER_STORAGE_WRITE) {
        accesses |= A::TRANSFER_WRITE;
    }
    // Index data in the index-input sync alone: the mesh programs that read it are shaders.
    if access & 0x4 != 0 && sync & !0x4 == 0 && sync != 0 {
        stages |= S::PRE_RASTERIZATION_SHADERS;
    }
    (stages, accesses)
}

/// D3D12's barrier access bits (`D3D12_BARRIER_ACCESS`) as Vulkan's accesses: none
/// (`COMMON`) is every access.
pub fn barrier_access(bits: u32) -> vk::AccessFlags2 {
    use vk::AccessFlags2 as A;
    if bits == 0 {
        return A::MEMORY_READ | A::MEMORY_WRITE;
    }
    if bits & 0x8000_0000 != 0 {
        return A::NONE;
    }
    // (the translated vertex and mesh programs fetch vertices, indices and table constants
    // themselves, as shader reads of buffers: a barrier to those accesses makes the writes
    // before it visible to such reads as well, as D3D12's drivers did for them)
    const READS: u64 = A::SHADER_STORAGE_READ.as_raw() | A::SHADER_SAMPLED_READ.as_raw();
    let pairs: [(u32, A); 15] = [
        (0x1, A::from_raw(A::VERTEX_ATTRIBUTE_READ.as_raw() | READS)),
        (0x2, A::from_raw(A::UNIFORM_READ.as_raw() | READS)),
        (0x4, A::from_raw(A::INDEX_READ.as_raw() | READS)),
        (
            0x8,
            A::from_raw(A::COLOR_ATTACHMENT_READ.as_raw() | A::COLOR_ATTACHMENT_WRITE.as_raw()),
        ),
        (
            0x10,
            A::from_raw(A::SHADER_STORAGE_READ.as_raw() | A::SHADER_STORAGE_WRITE.as_raw()),
        ),
        (
            0x20,
            A::from_raw(
                A::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
                    | A::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
            ),
        ),
        (0x40, A::DEPTH_STENCIL_ATTACHMENT_READ),
        (
            0x80,
            A::from_raw(A::SHADER_SAMPLED_READ.as_raw() | A::SHADER_STORAGE_READ.as_raw()),
        ),
        (0x200, A::INDIRECT_COMMAND_READ),
        (0x400, A::TRANSFER_WRITE),
        (0x800, A::TRANSFER_READ),
        (0x1000, A::TRANSFER_WRITE),
        (0x2000, A::TRANSFER_READ),
        (0x4000, A::ACCELERATION_STRUCTURE_READ_KHR),
        (
            0x8000,
            A::from_raw(
                A::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw()
                    | A::ACCELERATION_STRUCTURE_READ_KHR.as_raw(),
            ),
        ),
    ];
    pairs
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .fold(A::NONE, |s, (_, v)| s | *v)
}
