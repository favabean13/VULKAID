//! A SPIR-V module, written word by word (the Vulkan port, `docs/vulkan-port.md`).
//!
//! The builder keeps the module's sections apart (capabilities, extensions, imports, the memory
//! model, entry points, execution modes, names, decorations, types / constants / global
//! variables, functions) and joins them in the order the specification fixes when the module is
//! written. Types and constants are made once: asking again for the same one gives the same id.
//! Structs and arrays are made once by content too, so a decorated one (a block, a stride) is
//! asked for by a name of its own ([`Builder::named_struct`]).

use std::collections::{BTreeSet, HashMap};

pub mod cfg;

/// The SPIR-V version written: 1.6, Vulkan 1.3's.
pub const VERSION: u32 = 0x0001_0600;
/// The generator word: no registered tool number (0), version 1.
const GENERATOR: u32 = 1;

/// Opcodes (the specification's numbers).
#[allow(dead_code)]
pub mod op {
    pub const NOP: u16 = 0;
    pub const UNDEF: u16 = 1;
    pub const NAME: u16 = 5;
    pub const MEMBER_NAME: u16 = 6;
    pub const MODULE_PROCESSED: u16 = 330;
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_MATRIX: u16 = 24;
    pub const TYPE_IMAGE: u16 = 25;
    pub const TYPE_SAMPLER: u16 = 26;
    pub const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const IMAGE_TEXEL_POINTER: u16 = 60;
    pub const ARRAY_LENGTH: u16 = 68;
    pub const COPY_OBJECT: u16 = 83;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const SAMPLED_IMAGE: u16 = 86;
    pub const IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
    pub const IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
    pub const IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
    pub const IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
    pub const IMAGE_FETCH: u16 = 95;
    pub const IMAGE_GATHER: u16 = 96;
    pub const IMAGE_DREF_GATHER: u16 = 97;
    pub const IMAGE_READ: u16 = 98;
    pub const IMAGE_WRITE: u16 = 99;
    pub const IMAGE: u16 = 100;
    pub const IMAGE_QUERY_SIZE_LOD: u16 = 103;
    pub const IMAGE_QUERY_SIZE: u16 = 104;
    pub const IMAGE_QUERY_LOD: u16 = 105;
    pub const IMAGE_QUERY_LEVELS: u16 = 106;
    pub const IMAGE_QUERY_SAMPLES: u16 = 107;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const BITCAST: u16 = 124;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const S_DIV: u16 = 135;
    pub const F_DIV: u16 = 136;
    pub const U_MOD: u16 = 137;
    pub const S_REM: u16 = 138;
    pub const F_REM: u16 = 140;
    pub const I_ADD_CARRY: u16 = 149;
    pub const I_SUB_BORROW: u16 = 150;
    pub const U_MUL_EXTENDED: u16 = 151;
    pub const S_MUL_EXTENDED: u16 = 152;
    pub const ANY: u16 = 154;
    pub const ALL: u16 = 155;
    pub const IS_NAN: u16 = 156;
    pub const IS_INF: u16 = 157;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_NOT_EQUAL: u16 = 165;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const S_GREATER_THAN: u16 = 173;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const S_GREATER_THAN_EQUAL: u16 = 175;
    pub const U_LESS_THAN: u16 = 176;
    pub const S_LESS_THAN: u16 = 177;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const S_LESS_THAN_EQUAL: u16 = 179;
    pub const F_ORD_EQUAL: u16 = 180;
    pub const F_UNORD_EQUAL: u16 = 181;
    pub const F_ORD_NOT_EQUAL: u16 = 182;
    pub const F_UNORD_NOT_EQUAL: u16 = 183;
    pub const F_ORD_LESS_THAN: u16 = 184;
    pub const F_UNORD_LESS_THAN: u16 = 185;
    pub const F_ORD_GREATER_THAN: u16 = 186;
    pub const F_UNORD_GREATER_THAN: u16 = 187;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const F_UNORD_LESS_THAN_EQUAL: u16 = 189;
    pub const F_ORD_GREATER_THAN_EQUAL: u16 = 190;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const BIT_FIELD_INSERT: u16 = 201;
    pub const BIT_FIELD_S_EXTRACT: u16 = 202;
    pub const BIT_FIELD_U_EXTRACT: u16 = 203;
    pub const BIT_REVERSE: u16 = 204;
    pub const BIT_COUNT: u16 = 205;
    pub const DPDX: u16 = 207;
    pub const DPDY: u16 = 208;
    pub const DPDX_FINE: u16 = 210;
    pub const DPDY_FINE: u16 = 211;
    pub const DPDX_COARSE: u16 = 213;
    pub const DPDY_COARSE: u16 = 214;
    pub const EMIT_VERTEX: u16 = 218;
    pub const END_PRIMITIVE: u16 = 219;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_STORE: u16 = 228;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const KILL: u16 = 252;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u16 = 306;
    pub const IMAGE_SPARSE_FETCH: u16 = 313;
    pub const IMAGE_SPARSE_TEXELS_RESIDENT: u16 = 316;
    pub const GROUP_NON_UNIFORM_ELECT: u16 = 333;
    pub const GROUP_NON_UNIFORM_ALL: u16 = 334;
    pub const GROUP_NON_UNIFORM_ANY: u16 = 335;
    pub const GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
    pub const GROUP_NON_UNIFORM_BROADCAST: u16 = 337;
    pub const GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
    pub const GROUP_NON_UNIFORM_BALLOT: u16 = 339;
    pub const GROUP_NON_UNIFORM_BALLOT_BIT_COUNT: u16 = 342;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_I_ADD: u16 = 349;
    pub const GROUP_NON_UNIFORM_F_ADD: u16 = 350;
    pub const GROUP_NON_UNIFORM_I_MUL: u16 = 351;
    pub const GROUP_NON_UNIFORM_F_MUL: u16 = 352;
    pub const GROUP_NON_UNIFORM_S_MIN: u16 = 353;
    pub const GROUP_NON_UNIFORM_U_MIN: u16 = 354;
    pub const GROUP_NON_UNIFORM_F_MIN: u16 = 355;
    pub const GROUP_NON_UNIFORM_S_MAX: u16 = 356;
    pub const GROUP_NON_UNIFORM_U_MAX: u16 = 357;
    pub const GROUP_NON_UNIFORM_F_MAX: u16 = 358;
    pub const GROUP_NON_UNIFORM_BITWISE_AND: u16 = 359;
    pub const GROUP_NON_UNIFORM_BITWISE_OR: u16 = 360;
    pub const GROUP_NON_UNIFORM_BITWISE_XOR: u16 = 361;
    pub const GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
    pub const GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
    pub const TERMINATE_INVOCATION: u16 = 4416;
    pub const TYPE_RAY_QUERY: u16 = 4472;
    pub const RAY_QUERY_INITIALIZE: u16 = 4473;
    pub const RAY_QUERY_TERMINATE: u16 = 4474;
    pub const RAY_QUERY_GENERATE_INTERSECTION: u16 = 4475;
    pub const RAY_QUERY_CONFIRM_INTERSECTION: u16 = 4476;
    pub const RAY_QUERY_PROCEED: u16 = 4477;
    pub const RAY_QUERY_GET_INTERSECTION_TYPE: u16 = 4479;
    pub const DEMOTE_TO_HELPER_INVOCATION: u16 = 5380;
    pub const BEGIN_INVOCATION_INTERLOCK: u16 = 5364;
    pub const END_INVOCATION_INTERLOCK: u16 = 5365;
    pub const IS_HELPER_INVOCATION: u16 = 5381;
    pub const TYPE_ACCELERATION_STRUCTURE: u16 = 5341;
    pub const SET_MESH_OUTPUTS: u16 = 5295;
    pub const EMIT_MESH_TASKS: u16 = 5294;
}

/// Storage classes.
#[allow(dead_code)]
pub mod storage {
    pub const UNIFORM_CONSTANT: u32 = 0;
    pub const INPUT: u32 = 1;
    pub const UNIFORM: u32 = 2;
    pub const OUTPUT: u32 = 3;
    pub const WORKGROUP: u32 = 4;
    pub const PRIVATE: u32 = 6;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const IMAGE: u32 = 11;
    pub const STORAGE_BUFFER: u32 = 12;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

/// Decorations.
#[allow(dead_code)]
pub mod deco {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const FLAT: u32 = 14;
    pub const NO_PERSPECTIVE: u32 = 13;
    pub const CENTROID: u32 = 16;
    pub const SAMPLE: u32 = 17;
    pub const NON_WRITABLE: u32 = 24;
    pub const NON_READABLE: u32 = 25;
    pub const LOCATION: u32 = 30;
    pub const COMPONENT: u32 = 31;
    pub const INDEX: u32 = 32;
    pub const BINDING: u32 = 33;
    pub const DESCRIPTOR_SET: u32 = 34;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
    pub const NON_UNIFORM: u32 = 5300;
    pub const PER_PRIMITIVE_EXT: u32 = 5271;
    pub const PER_VERTEX_KHR: u32 = 5285;
    pub const COHERENT: u32 = 23;
    pub const ALIASED: u32 = 20;
}

/// Built-in variables.
#[allow(dead_code)]
pub mod builtin {
    pub const POSITION: u32 = 0;
    pub const CLIP_DISTANCE: u32 = 3;
    pub const CULL_DISTANCE: u32 = 4;
    pub const PRIMITIVE_ID: u32 = 7;
    pub const LAYER: u32 = 9;
    pub const VIEWPORT_INDEX: u32 = 10;
    pub const FRAG_COORD: u32 = 15;
    pub const FRONT_FACING: u32 = 17;
    pub const SAMPLE_ID: u32 = 18;
    pub const SAMPLE_MASK: u32 = 20;
    pub const FRAG_DEPTH: u32 = 22;
    pub const NUM_WORKGROUPS: u32 = 24;
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const GLOBAL_INVOCATION_ID: u32 = 28;
    pub const LOCAL_INVOCATION_INDEX: u32 = 29;
    pub const SUBGROUP_SIZE: u32 = 36;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    pub const VERTEX_INDEX: u32 = 42;
    pub const INSTANCE_INDEX: u32 = 43;
    pub const BASE_VERTEX: u32 = 4424;
    pub const BASE_INSTANCE: u32 = 4425;
    pub const PRIMITIVE_TRIANGLE_INDICES_EXT: u32 = 5296;
    pub const PRIMITIVE_LINE_INDICES_EXT: u32 = 5295;
    pub const BARY_COORD_KHR: u32 = 5286;
    pub const BARY_COORD_NO_PERSP_KHR: u32 = 5287;
    pub const FRAG_STENCIL_REF_EXT: u32 = 5014;
    pub const CULL_PRIMITIVE_EXT: u32 = 5299;
}

/// Capabilities.
#[allow(dead_code)]
pub mod cap {
    pub const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
    pub const MATRIX: u32 = 0;
    pub const SHADER: u32 = 1;
    pub const GEOMETRY: u32 = 2;
    pub const INT8: u32 = 39;
    pub const MIN_LOD: u32 = 42;
    pub const IMAGE_MS_ARRAY: u32 = 48;
    pub const SHADER_LAYER: u32 = 69;
    pub const SHADER_VIEWPORT_INDEX: u32 = 70;
    pub const DRAW_PARAMETERS: u32 = 4427;
    pub const FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
    pub const FRAGMENT_SHADER_PIXEL_INTERLOCK_EXT: u32 = 5378;
    pub const STENCIL_EXPORT_EXT: u32 = 5013;
    pub const FLOAT16: u32 = 9;
    pub const FLOAT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const INT64_ATOMICS: u32 = 12;
    pub const INT16: u32 = 22;
    pub const IMAGE_GATHER_EXTENDED: u32 = 25;
    pub const STORAGE_IMAGE_MULTISAMPLE: u32 = 27;
    pub const SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u32 = 29;
    pub const CLIP_DISTANCE: u32 = 32;
    pub const CULL_DISTANCE: u32 = 33;
    pub const IMAGE_CUBE_ARRAY: u32 = 34;
    pub const SAMPLE_RATE_SHADING: u32 = 35;
    pub const SAMPLED_1D: u32 = 43;
    pub const IMAGE_1D: u32 = 44;
    pub const SAMPLED_BUFFER: u32 = 46;
    pub const IMAGE_BUFFER: u32 = 47;
    pub const IMAGE_QUERY: u32 = 50;
    pub const DERIVATIVE_CONTROL: u32 = 51;
    pub const STORAGE_IMAGE_EXTENDED_FORMATS: u32 = 49;
    pub const STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
    pub const STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_VOTE: u32 = 62;
    pub const GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
    pub const GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const GROUP_NON_UNIFORM_QUAD: u32 = 68;
    pub const SHADER_NON_UNIFORM: u32 = 5301;
    pub const RUNTIME_DESCRIPTOR_ARRAY: u32 = 5302;
    pub const UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5306;
    pub const SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5307;
    pub const STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5308;
    pub const STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u32 = 5309;
    pub const UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5311;
    pub const STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u32 = 5312;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const DEMOTE_TO_HELPER_INVOCATION: u32 = 5379;
    pub const RAY_QUERY_KHR: u32 = 4472;
    pub const MESH_SHADING_EXT: u32 = 5283;
    pub const INT64_IMAGE_EXT: u32 = 5016;
    pub const STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
    pub const VULKAN_MEMORY_MODEL: u32 = 5345;
}

/// Execution models and modes.
#[allow(dead_code)]
pub mod exec {
    pub const VERTEX: u32 = 0;
    pub const GEOMETRY: u32 = 3;
    pub const MODE_INVOCATIONS: u32 = 0;
    pub const MODE_TRIANGLES: u32 = 22;
    pub const MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;
    pub const MODE_DEPTH_GREATER: u32 = 14;
    pub const MODE_DEPTH_LESS: u32 = 15;
    pub const MODE_OUTPUT_LINES_EXT: u32 = 5269;
    pub const MODE_PIXEL_INTERLOCK_ORDERED_EXT: u32 = 5366;
    pub const MODE_STENCIL_REF_REPLACING_EXT: u32 = 5027;
    pub const FRAGMENT: u32 = 4;
    pub const GL_COMPUTE: u32 = 5;
    pub const MESH_EXT: u32 = 5365;
    pub const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
    pub const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
    pub const MODE_DEPTH_REPLACING: u32 = 12;
    pub const MODE_LOCAL_SIZE: u32 = 17;
    pub const MODE_OUTPUT_VERTICES: u32 = 26;
    pub const MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
    pub const MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
    pub const MODE_DENORM_PRESERVE: u32 = 4459;
    pub const MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
    pub const MODE_MAXIMALLY_RECONVERGES_KHR: u32 = 6023;
}

/// Scopes and memory semantics.
#[allow(dead_code)]
pub mod scope {
    pub const DEVICE: u32 = 1;
    pub const WORKGROUP: u32 = 2;
    pub const SUBGROUP: u32 = 3;
    pub const INVOCATION: u32 = 4;
    pub const QUEUE_FAMILY: u32 = 5;
}
#[allow(dead_code)]
pub mod sem {
    pub const NONE: u32 = 0;
    pub const ACQUIRE_RELEASE: u32 = 0x8;
    pub const UNIFORM_MEMORY: u32 = 0x40;
    pub const WORKGROUP_MEMORY: u32 = 0x100;
    pub const IMAGE_MEMORY: u32 = 0x800;
}

/// GLSL.std.450 extended instructions.
#[allow(dead_code)]
pub mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const TRUNC: u32 = 3;
    pub const F_ABS: u32 = 4;
    pub const S_ABS: u32 = 5;
    pub const FLOOR: u32 = 8;
    pub const CEIL: u32 = 9;
    pub const FRACT: u32 = 10;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP2: u32 = 29;
    pub const LOG2: u32 = 30;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const F_MIN: u32 = 37;
    pub const U_MIN: u32 = 38;
    pub const S_MIN: u32 = 39;
    pub const F_MAX: u32 = 40;
    pub const U_MAX: u32 = 41;
    pub const S_MAX: u32 = 42;
    pub const F_CLAMP: u32 = 43;
    pub const LENGTH: u32 = 66;
    pub const TAN: u32 = 15;
    pub const ASIN: u32 = 16;
    pub const ACOS: u32 = 17;
    pub const ATAN: u32 = 18;
    pub const SINH: u32 = 19;
    pub const COSH: u32 = 20;
    pub const TANH: u32 = 21;
    pub const FMA: u32 = 50;
    pub const FREXP_STRUCT: u32 = 52;
    pub const LDEXP: u32 = 53;
    pub const PACK_HALF_2X16: u32 = 58;
    pub const UNPACK_HALF_2X16: u32 = 62;
    pub const FIND_I_LSB: u32 = 73;
    pub const FIND_S_MSB: u32 = 74;
    pub const FIND_U_MSB: u32 = 75;
    pub const N_MIN: u32 = 79;
    pub const N_MAX: u32 = 80;
    pub const N_CLAMP: u32 = 81;
}

/// One instruction's words: the word count and opcode, then the operands.
pub fn inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let count = u32::try_from(operands.len() + 1).expect("instruction size");
    assert!(count <= 0xffff, "instruction too long");
    out.push((count << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

/// A literal string's words: UTF-8, NUL-terminated, padded to a word.
pub fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// A module being built.
#[derive(Default)]
pub struct Builder {
    bound: u32,
    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<String>,
    glsl: Option<u32>,
    entry_points: Vec<u32>,
    modes: Vec<u32>,
    names: Vec<u32>,
    /// `OpModuleProcessed`, after the names.
    processed: Vec<u32>,
    annotations: Vec<u32>,
    /// Types, constants and global variables, in the order they were made (each may only use
    /// earlier ones).
    globals: Vec<u32>,
    functions: Vec<u32>,
    /// Types and constants by their opcode and operands.
    made: HashMap<(u16, Vec<u32>), u32>,
    /// Decorated structs and arrays by the name they were asked for by.
    named: HashMap<String, u32>,
    /// One-word scalar constants: their type and value.
    scalars: HashMap<u32, (u32, u32)>,
}

impl Builder {
    pub fn new() -> Self {
        Self {
            bound: 1,
            ..Self::default()
        }
    }

    /// A fresh id.
    pub fn id(&mut self) -> u32 {
        let id = self.bound;
        self.bound += 1;
        id
    }

    pub fn capability(&mut self, c: u32) {
        self.capabilities.insert(c);
    }

    pub fn extension(&mut self, name: &str) {
        self.extensions.insert(name.into());
    }

    /// The GLSL.std.450 import.
    pub fn glsl(&mut self) -> u32 {
        if let Some(g) = self.glsl {
            return g;
        }
        let g = self.id();
        self.glsl = Some(g);
        g
    }

    pub fn entry_point(&mut self, model: u32, function: u32, name: &str, interface: &[u32]) {
        let mut ops = vec![model, function];
        ops.extend(string(name));
        ops.extend_from_slice(interface);
        inst(&mut self.entry_points, op::ENTRY_POINT, &ops);
    }

    pub fn execution_mode(&mut self, function: u32, mode: u32, literals: &[u32]) {
        let mut ops = vec![function, mode];
        ops.extend_from_slice(literals);
        inst(&mut self.modes, op::EXECUTION_MODE, &ops);
    }

    pub fn name(&mut self, id: u32, name: &str) {
        let mut ops = vec![id];
        ops.extend(string(name));
        inst(&mut self.names, op::NAME, &ops);
    }

    /// An `OpModuleProcessed` note: what a host reads of the module that SPIR-V has no
    /// instruction for (`larp.wave_size=<n>`, `larp_vk::reflect`).
    pub fn processed(&mut self, note: &str) {
        inst(&mut self.processed, op::MODULE_PROCESSED, &string(note));
    }

    pub fn decorate(&mut self, id: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![id, decoration];
        ops.extend_from_slice(literals);
        inst(&mut self.annotations, op::DECORATE, &ops);
    }

    pub fn member_decorate(&mut self, id: u32, member: u32, decoration: u32, literals: &[u32]) {
        let mut ops = vec![id, member, decoration];
        ops.extend_from_slice(literals);
        inst(&mut self.annotations, op::MEMBER_DECORATE, &ops);
    }

    /// A type or constant made once: `operands` after the result id (and, for a constant, the
    /// result type first).
    fn made(&mut self, opcode: u16, result_type: Option<u32>, operands: &[u32]) -> u32 {
        let mut key = Vec::with_capacity(operands.len() + 1);
        key.extend(result_type);
        key.extend_from_slice(operands);
        if let Some(&id) = self.made.get(&(opcode, key.clone())) {
            return id;
        }
        let id = self.id();
        let mut ops = Vec::with_capacity(operands.len() + 2);
        ops.extend(result_type);
        ops.push(id);
        ops.extend_from_slice(operands);
        inst(&mut self.globals, opcode, &ops);
        self.made.insert((opcode, key), id);
        if let (op::CONSTANT, Some(ty), &[v]) = (opcode, result_type, operands) {
            self.scalars.insert(id, (ty, v));
        }
        id
    }

    /// The type and value of a one-word scalar constant.
    pub fn scalar(&self, id: u32) -> Option<(u32, u32)> {
        self.scalars.get(&id).copied()
    }

    pub fn ty_void(&mut self) -> u32 {
        self.made(op::TYPE_VOID, None, &[])
    }
    pub fn ty_bool(&mut self) -> u32 {
        self.made(op::TYPE_BOOL, None, &[])
    }
    /// An integer type; this module's integers are all unsigned (signedness is in the
    /// operations, as in LLVM).
    pub fn ty_int(&mut self, width: u32) -> u32 {
        match width {
            16 => self.capability(cap::INT16),
            64 => self.capability(cap::INT64),
            _ => {}
        }
        self.made(op::TYPE_INT, None, &[width, 0])
    }
    /// A signed integer type (only where a format's type needs one: images of signed texels).
    pub fn ty_sint(&mut self, width: u32) -> u32 {
        match width {
            16 => self.capability(cap::INT16),
            64 => self.capability(cap::INT64),
            _ => {}
        }
        self.made(op::TYPE_INT, None, &[width, 1])
    }
    pub fn ty_matrix(&mut self, column: u32, columns: u32) -> u32 {
        self.capability(cap::MATRIX);
        self.made(op::TYPE_MATRIX, None, &[column, columns])
    }
    pub fn ty_float(&mut self, width: u32) -> u32 {
        match width {
            16 => self.capability(cap::FLOAT16),
            64 => self.capability(cap::FLOAT64),
            _ => {}
        }
        self.made(op::TYPE_FLOAT, None, &[width])
    }
    pub fn ty_vector(&mut self, component: u32, count: u32) -> u32 {
        self.made(op::TYPE_VECTOR, None, &[component, count])
    }
    pub fn ty_array(&mut self, element: u32, length: u32) -> u32 {
        let u32t = self.ty_int(32);
        let n = self.const_u32(u32t, length);
        self.made(op::TYPE_ARRAY, None, &[element, n])
    }
    pub fn ty_struct(&mut self, members: &[u32]) -> u32 {
        self.made(op::TYPE_STRUCT, None, members)
    }
    pub fn ty_pointer(&mut self, storage: u32, pointee: u32) -> u32 {
        self.made(op::TYPE_POINTER, None, &[storage, pointee])
    }
    pub fn ty_function(&mut self, ret: u32, params: &[u32]) -> u32 {
        let mut ops = vec![ret];
        ops.extend_from_slice(params);
        self.made(op::TYPE_FUNCTION, None, &ops)
    }
    /// `OpTypeImage`: sampled type, dimensionality, depth, arrayed, multisampled, sampled (1 with a
    /// sampler, 2 storage), format (0 unknown).
    #[allow(clippy::too_many_arguments)]
    pub fn ty_image(
        &mut self,
        sampled_type: u32,
        dim: u32,
        depth: u32,
        arrayed: u32,
        ms: u32,
        sampled: u32,
        format: u32,
    ) -> u32 {
        self.made(
            op::TYPE_IMAGE,
            None,
            &[sampled_type, dim, depth, arrayed, ms, sampled, format],
        )
    }
    pub fn ty_sampler(&mut self) -> u32 {
        self.made(op::TYPE_SAMPLER, None, &[])
    }
    pub fn ty_sampled_image(&mut self, image: u32) -> u32 {
        self.made(op::TYPE_SAMPLED_IMAGE, None, &[image])
    }
    pub fn ty_acceleration_structure(&mut self) -> u32 {
        self.made(op::TYPE_ACCELERATION_STRUCTURE, None, &[])
    }
    pub fn ty_ray_query(&mut self) -> u32 {
        self.made(op::TYPE_RAY_QUERY, None, &[])
    }

    /// A struct or array that carries decorations of its own, made once per `name`; `make`
    /// declares it (and decorates it) the first time.
    pub fn named(&mut self, name: &str, make: impl FnOnce(&mut Self, u32) -> Vec<u32>) -> u32 {
        if let Some(&id) = self.named.get(name) {
            return id;
        }
        let id = self.id();
        self.named.insert(name.into(), id);
        let words = make(self, id);
        self.globals.extend(words);
        id
    }

    /// A struct decorated by `decorate`, made once per `name`.
    pub fn named_struct(
        &mut self,
        name: &str,
        members: &[u32],
        decorate: impl FnOnce(&mut Self, u32),
    ) -> u32 {
        self.named(name, |b, id| {
            decorate(b, id);
            let mut words = Vec::new();
            let mut ops = vec![id];
            ops.extend_from_slice(members);
            inst(&mut words, op::TYPE_STRUCT, &ops);
            words
        })
    }

    /// A runtime array with an array stride (0: none, for arrays of opaque types), made once per
    /// element and stride.
    pub fn ty_runtime_array(&mut self, element: u32, stride: u32) -> u32 {
        self.named(&format!("rta {element} {stride}"), |b, id| {
            if stride != 0 {
                b.decorate(id, deco::ARRAY_STRIDE, &[stride]);
            }
            let mut words = Vec::new();
            inst(&mut words, op::TYPE_RUNTIME_ARRAY, &[id, element]);
            words
        })
    }

    /// A sized array with an array stride, made once per element, length and stride.
    pub fn ty_strided_array(&mut self, element: u32, length: u32, stride: u32) -> u32 {
        let u32t = self.ty_int(32);
        let n = self.const_u32(u32t, length);
        self.named(&format!("arr {element} {length} {stride}"), |b, id| {
            b.decorate(id, deco::ARRAY_STRIDE, &[stride]);
            let mut words = Vec::new();
            inst(&mut words, op::TYPE_ARRAY, &[id, element, n]);
            words
        })
    }

    pub fn const_bool(&mut self, ty: u32, v: bool) -> u32 {
        self.made(
            if v {
                op::CONSTANT_TRUE
            } else {
                op::CONSTANT_FALSE
            },
            Some(ty),
            &[],
        )
    }
    pub fn const_u32(&mut self, ty: u32, v: u32) -> u32 {
        self.made(op::CONSTANT, Some(ty), &[v])
    }
    pub fn const_u64(&mut self, ty: u32, v: u64) -> u32 {
        self.made(op::CONSTANT, Some(ty), &[v as u32, (v >> 32) as u32])
    }
    /// A constant of a scalar type from its bits (two words for a 64-bit type).
    pub fn const_bits(&mut self, ty: u32, words: &[u32]) -> u32 {
        self.made(op::CONSTANT, Some(ty), words)
    }
    pub fn const_composite(&mut self, ty: u32, parts: &[u32]) -> u32 {
        self.made(op::CONSTANT_COMPOSITE, Some(ty), parts)
    }
    pub fn const_null(&mut self, ty: u32) -> u32 {
        self.made(op::CONSTANT_NULL, Some(ty), &[])
    }
    pub fn undef(&mut self, ty: u32) -> u32 {
        self.made(op::UNDEF, Some(ty), &[])
    }

    /// A module-level variable (any storage class but `Function`).
    pub fn variable(&mut self, pointer_type: u32, storage: u32, init: Option<u32>) -> u32 {
        let id = self.id();
        let mut ops = vec![pointer_type, id, storage];
        ops.extend(init);
        inst(&mut self.globals, op::VARIABLE, &ops);
        id
    }

    /// Words of the function section (the caller writes whole functions).
    pub fn functions(&mut self) -> &mut Vec<u32> {
        &mut self.functions
    }

    /// The module's words.
    pub fn finish(self) -> Vec<u32> {
        let mut out = vec![0x0723_0203, VERSION, GENERATOR, self.bound, 0];
        for &c in &self.capabilities {
            inst(&mut out, op::CAPABILITY, &[c]);
        }
        for e in &self.extensions {
            inst(&mut out, op::EXTENSION, &string(e));
        }
        if let Some(g) = self.glsl {
            let mut ops = vec![g];
            ops.extend(string("GLSL.std.450"));
            inst(&mut out, op::EXT_INST_IMPORT, &ops);
        }
        // Logical addressing, or 64-bit physical storage buffer addresses when they are used;
        // the GLSL450 memory model (Vulkan's default without the Vulkan memory model).
        let addressing = if self
            .capabilities
            .contains(&cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES)
        {
            5348
        } else {
            0
        };
        inst(&mut out, op::MEMORY_MODEL, &[addressing, 1]);
        out.extend(&self.entry_points);
        out.extend(&self.modes);
        out.extend(&self.names);
        out.extend(&self.processed);
        out.extend(&self.annotations);
        out.extend(&self.globals);
        out.extend(&self.functions);
        out
    }
}

/// `words` as little-endian bytes (a `.spv` file).
#[cfg(test)]
pub fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Test support: `spirv-val` over a module, if the tool is installed (`None` when it is not;
/// `LARP_SPIRV_VAL` names another). The error text when the module is refused.
#[cfg(test)]
pub fn validate(words: &[u32]) -> Option<Result<(), String>> {
    use std::io::Write;
    let tool = std::env::var("LARP_SPIRV_VAL").unwrap_or_else(|_| "spirv-val".into());
    let mut child = std::process::Command::new(tool)
        .args(["--target-env", "vulkan1.3", "--scalar-block-layout", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(&bytes(words)).ok()?;
    let out = child.wait_with_output().ok()?;
    Some(if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest compute program: 32 lanes, each storing its index into a storage buffer.
    #[test]
    fn a_compute_program_validates() {
        let mut b = Builder::new();
        b.capability(cap::SHADER);
        let void = b.ty_void();
        let u32t = b.ty_int(32);
        let v3 = b.ty_vector(u32t, 3);
        let in_v3 = b.ty_pointer(storage::INPUT, v3);
        let id_var = b.variable(in_v3, storage::INPUT, None);
        b.decorate(id_var, deco::BUILT_IN, &[builtin::GLOBAL_INVOCATION_ID]);
        let rta = b.ty_runtime_array(u32t, 4);
        let block = b.named_struct("Words", &[rta], |b, id| {
            b.decorate(id, deco::BLOCK, &[]);
            b.member_decorate(id, 0, deco::OFFSET, &[0]);
        });
        let ptr_block = b.ty_pointer(storage::STORAGE_BUFFER, block);
        let buf = b.variable(ptr_block, storage::STORAGE_BUFFER, None);
        b.decorate(buf, deco::DESCRIPTOR_SET, &[0]);
        b.decorate(buf, deco::BINDING, &[0]);
        let ptr_u32 = b.ty_pointer(storage::STORAGE_BUFFER, u32t);
        let zero = b.const_u32(u32t, 0);
        let fty = b.ty_function(void, &[]);
        let (main, label, gid, x, at) = (b.id(), b.id(), b.id(), b.id(), b.id());
        let f = b.functions();
        inst(f, op::FUNCTION, &[void, main, 0, fty]);
        inst(f, op::LABEL, &[label]);
        inst(f, op::LOAD, &[v3, gid, id_var]);
        inst(f, op::COMPOSITE_EXTRACT, &[u32t, x, gid, 0]);
        inst(f, op::ACCESS_CHAIN, &[ptr_u32, at, buf, zero, x]);
        inst(f, op::STORE, &[at, x]);
        inst(f, op::RETURN, &[]);
        inst(f, op::FUNCTION_END, &[]);
        b.entry_point(exec::GL_COMPUTE, main, "main", &[id_var, buf]);
        b.execution_mode(main, exec::MODE_LOCAL_SIZE, &[32, 1, 1]);
        let words = b.finish();
        assert_eq!(words[0], 0x0723_0203);
        if let Some(r) = validate(&words) {
            r.unwrap();
        }
    }
}
