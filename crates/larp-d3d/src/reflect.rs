//! What a SPIR-V module binds: each resource variable's set, binding and descriptor type, and
//! the size of each uniform block, read once when a pipeline is made.

use std::collections::HashMap;

use larp_vk::vk;

/// A resource a module binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Bound {
    pub set: u32,
    pub binding: u32,
    pub ty: vk::DescriptorType,
    /// Descriptors in the binding (an array's length; 0 for a runtime array).
    pub count: u32,
    /// A uniform block's bytes (0 for other types).
    pub bytes: u32,
}

const MAGIC: u32 = 0x0723_0203;

const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_SAMPLER: u32 = 26;
const OP_TYPE_SAMPLED_IMAGE: u32 = 27;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_TYPE_ACCELERATION_STRUCTURE: u32 = 5341;

const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_MATRIX_STRIDE: u32 = 7;
const DEC_BINDING: u32 = 33;
const DEC_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_UNIFORM: u32 = 2;
const SC_STORAGE_BUFFER: u32 = 12;

enum Type {
    Scalar(u32),
    Vector(u32, u32),
    Matrix(u32, u32),
    Image {
        buffer: bool,
        sampled: u32,
    },
    Sampler,
    SampledImage,
    Array(u32, u32),
    Runtime(u32),
    Struct(Vec<u32>),
    /// A pointer of a storage class to a type: only the type is looked at.
    Pointer(u32),
    Structure,
}

/// The execution model of `words`' first entry point (SPIR-V's numbers: 0 vertex, 4 fragment,
/// 5 compute, 5364 task, 5365 mesh), or none where it is no SPIR-V or has none.
pub fn execution_model(words: &[u32]) -> Option<u32> {
    const OP_ENTRY_POINT: u32 = 15;
    if words.len() < 5 || words[0] != MAGIC {
        return None;
    }
    let mut at = 5;
    while at < words.len() {
        let (op, count) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if count == 0 {
            return None;
        }
        if op == OP_ENTRY_POINT {
            return words.get(at + 1).copied();
        }
        at += count;
    }
    None
}

/// A module's stage inputs and outputs that are no built-ins: each variable's `Location` and
/// `Component`, sorted, the inputs first; none where it is no SPIR-V. Vulkan links two stages by
/// these alone.
pub fn stage_io(words: &[u32]) -> Option<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
    const DEC_LOCATION: u32 = 30;
    const DEC_COMPONENT: u32 = 31;
    const SC_INPUT: u32 = 1;
    const SC_OUTPUT: u32 = 3;
    if words.len() < 5 || words[0] != MAGIC {
        return None;
    }
    let mut places: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut vars: Vec<(u32, u32)> = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let (op, count) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if count == 0 || at + count > words.len() {
            return None;
        }
        let w = &words[at + 1..at + count];
        match (op, w) {
            (OP_DECORATE, &[id, DEC_LOCATION, location, ..]) => {
                places.entry(id).or_default().0 = location;
            }
            (OP_DECORATE, &[id, DEC_COMPONENT, component, ..]) => {
                places.entry(id).or_default().1 = component;
            }
            (OP_VARIABLE, &[_, id, class @ (SC_INPUT | SC_OUTPUT), ..]) => vars.push((id, class)),
            _ => {}
        }
        at += count;
    }
    // (a variable with a component but no location is a built-in's, which has neither)
    let of = |class| {
        let mut v: Vec<(u32, u32)> = vars
            .iter()
            .filter(|&&(id, c)| c == class && places.contains_key(&id))
            .map(|(id, _)| places[id])
            .collect();
        v.sort_unstable();
        v
    };
    Some((of(SC_INPUT), of(SC_OUTPUT)))
}

/// The resources `words` binds, or none where it is no SPIR-V.
pub fn bound(words: &[u32]) -> Option<Vec<Bound>> {
    if words.len() < 5 || words[0] != MAGIC {
        return None;
    }
    let mut types: HashMap<u32, Type> = HashMap::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    let mut vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut set: HashMap<u32, u32> = HashMap::new();
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut flags: HashMap<u32, u32> = HashMap::new();
    let mut strides: HashMap<u32, u32> = HashMap::new();
    let mut offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut matrix_strides: HashMap<(u32, u32), u32> = HashMap::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if count == 0 || at + count > words.len() {
            return None;
        }
        let w = &words[at + 1..at + count];
        let arg = |i: usize| w.get(i).copied().unwrap_or(0);
        match op {
            OP_TYPE_BOOL => {
                types.insert(arg(0), Type::Scalar(4));
            }
            OP_TYPE_INT | OP_TYPE_FLOAT => {
                types.insert(arg(0), Type::Scalar(arg(1) / 8));
            }
            OP_TYPE_VECTOR => {
                types.insert(arg(0), Type::Vector(arg(1), arg(2)));
            }
            OP_TYPE_MATRIX => {
                types.insert(arg(0), Type::Matrix(arg(1), arg(2)));
            }
            OP_TYPE_IMAGE => {
                types.insert(
                    arg(0),
                    Type::Image {
                        buffer: arg(2) == 5,
                        sampled: arg(6),
                    },
                );
            }
            OP_TYPE_SAMPLER => {
                types.insert(arg(0), Type::Sampler);
            }
            OP_TYPE_SAMPLED_IMAGE => {
                types.insert(arg(0), Type::SampledImage);
            }
            OP_TYPE_ARRAY => {
                types.insert(arg(0), Type::Array(arg(1), arg(2)));
            }
            OP_TYPE_RUNTIME_ARRAY => {
                types.insert(arg(0), Type::Runtime(arg(1)));
            }
            OP_TYPE_STRUCT => {
                types.insert(arg(0), Type::Struct(w[1..].to_vec()));
            }
            OP_TYPE_POINTER => {
                types.insert(arg(0), Type::Pointer(arg(2)));
            }
            OP_TYPE_ACCELERATION_STRUCTURE => {
                types.insert(arg(0), Type::Structure);
            }
            OP_CONSTANT => {
                constants.insert(arg(1), arg(2));
            }
            OP_VARIABLE => {
                let class = arg(2);
                if matches!(class, SC_UNIFORM_CONSTANT | SC_UNIFORM | SC_STORAGE_BUFFER) {
                    vars.push((arg(0), arg(1), class));
                }
            }
            OP_DECORATE => match arg(1) {
                DEC_SET => {
                    set.insert(arg(0), arg(2));
                }
                DEC_BINDING => {
                    binding.insert(arg(0), arg(2));
                }
                DEC_BLOCK | DEC_BUFFER_BLOCK => {
                    flags.insert(arg(0), arg(1));
                }
                DEC_ARRAY_STRIDE => {
                    strides.insert(arg(0), arg(2));
                }
                _ => {}
            },
            OP_MEMBER_DECORATE => match arg(2) {
                DEC_OFFSET => {
                    offsets.insert((arg(0), arg(1)), arg(3));
                }
                DEC_MATRIX_STRIDE => {
                    matrix_strides.insert((arg(0), arg(1)), arg(3));
                }
                _ => {}
            },
            _ => {}
        }
        at += count;
    }
    let size = Sizes {
        types: &types,
        constants: &constants,
        strides: &strides,
        offsets: &offsets,
        matrix_strides: &matrix_strides,
    };
    let mut out = Vec::new();
    for (pointer, id, class) in vars {
        let (Some(&s), Some(&b)) = (set.get(&id), binding.get(&id)) else {
            continue;
        };
        let Some(&Type::Pointer(mut inner)) = types.get(&pointer) else {
            continue;
        };
        let mut count = 1;
        loop {
            match types.get(&inner) {
                Some(&Type::Array(element, length)) => {
                    count *= constants.get(&length).copied().unwrap_or(1);
                    inner = element;
                }
                Some(&Type::Runtime(element)) => {
                    count = 0;
                    inner = element;
                }
                _ => break,
            }
        }
        let (ty, bytes) = match (types.get(&inner), class) {
            (
                Some(Type::Image {
                    buffer: true,
                    sampled: 2,
                }),
                _,
            ) => (vk::DescriptorType::STORAGE_TEXEL_BUFFER, 0),
            (Some(Type::Image { buffer: true, .. }), _) => {
                (vk::DescriptorType::UNIFORM_TEXEL_BUFFER, 0)
            }
            (Some(Type::Image { sampled: 2, .. }), _) => (vk::DescriptorType::STORAGE_IMAGE, 0),
            (Some(Type::Image { .. }), _) => (vk::DescriptorType::SAMPLED_IMAGE, 0),
            (Some(Type::Sampler), _) => (vk::DescriptorType::SAMPLER, 0),
            (Some(Type::SampledImage), _) => (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 0),
            (Some(Type::Structure), _) => (vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, 0),
            (Some(Type::Struct(_)), SC_STORAGE_BUFFER) => (vk::DescriptorType::STORAGE_BUFFER, 0),
            (Some(Type::Struct(_)), SC_UNIFORM) if flags.get(&inner) == Some(&DEC_BUFFER_BLOCK) => {
                (vk::DescriptorType::STORAGE_BUFFER, 0)
            }
            (Some(Type::Struct(_)), SC_UNIFORM) => {
                (vk::DescriptorType::UNIFORM_BUFFER, size.of(inner, 0))
            }
            _ => continue,
        };
        out.push(Bound {
            set: s,
            binding: b,
            ty,
            count,
            bytes,
        });
    }
    out.sort_unstable_by_key(|b| (b.set, b.binding));
    out.dedup_by_key(|b| (b.set, b.binding));
    Some(out)
}

struct Sizes<'a> {
    types: &'a HashMap<u32, Type>,
    constants: &'a HashMap<u32, u32>,
    strides: &'a HashMap<u32, u32>,
    offsets: &'a HashMap<(u32, u32), u32>,
    matrix_strides: &'a HashMap<(u32, u32), u32>,
}

impl Sizes<'_> {
    /// The bytes of type `id` as laid out in a block (`matrix_stride` for a matrix member).
    fn of(&self, id: u32, matrix_stride: u32) -> u32 {
        match self.types.get(&id) {
            Some(&Type::Scalar(n)) => n,
            Some(&Type::Vector(c, n)) => self.of(c, 0) * n,
            Some(&Type::Matrix(column, n)) => {
                let stride = if matrix_stride > 0 {
                    matrix_stride
                } else {
                    self.of(column, 0)
                };
                stride * n
            }
            Some(&Type::Array(element, length)) => {
                let n = self.constants.get(&length).copied().unwrap_or(1);
                let stride = self
                    .strides
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| self.of(element, matrix_stride));
                stride * n
            }
            Some(Type::Struct(members)) => members
                .iter()
                .enumerate()
                .map(|(i, &m)| {
                    let i = i as u32;
                    let offset = self.offsets.get(&(id, i)).copied().unwrap_or(0);
                    offset + self.of(m, self.matrix_strides.get(&(id, i)).copied().unwrap_or(0))
                })
                .max()
                .unwrap_or(0),
            _ => 0,
        }
    }
}

/// `bytes` as SPIR-V words, where they are SPIR-V (a whole number of words, the magic first).
pub(crate) fn words(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) || bytes.len() < 20 || bytes[..4] != MAGIC.to_le_bytes() {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// A vertex program's inputs: each input variable's name (DXC's `in.var.` prefix dropped, upper
/// case) and `Location`.
pub(crate) fn inputs(words: &[u32]) -> Vec<(String, u32)> {
    const OP_NAME: u32 = 5;
    const SC_INPUT: u32 = 1;
    const DEC_LOCATION: u32 = 30;
    let mut names: HashMap<u32, String> = HashMap::new();
    let mut locations: HashMap<u32, u32> = HashMap::new();
    let mut vars = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            break;
        }
        let w = &words[at + 1..at + count];
        match words[at] & 0xffff {
            OP_NAME if w.len() > 1 => {
                let bytes: Vec<u8> = w[1..]
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .take_while(|&b| b != 0)
                    .collect();
                let name = String::from_utf8_lossy(&bytes);
                let name = name.strip_prefix("in.var.").unwrap_or(&name);
                names.insert(w[0], name.to_ascii_uppercase());
            }
            OP_DECORATE if w.len() > 2 && w[1] == DEC_LOCATION => {
                locations.insert(w[0], w[2]);
            }
            OP_VARIABLE if w.len() > 2 && w[2] == SC_INPUT => vars.push(w[1]),
            _ => {}
        }
        at += count;
    }
    vars.into_iter()
        .filter_map(|v| Some((names.get(&v)?.clone(), *locations.get(&v)?)))
        .collect()
}

/// The wave size a program asks for: an `OpModuleProcessed "larp.wave_size=<n>"` (the translator
/// writes one for D3D12's `WaveSize`, which SPIR-V has no execution mode for).
pub(crate) fn wave_size(words: &[u32]) -> Option<u32> {
    const OP_MODULE_PROCESSED: u32 = 330;
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return None;
        }
        if words[at] & 0xffff == OP_MODULE_PROCESSED {
            let bytes: Vec<u8> = words[at + 1..at + count]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .take_while(|&b| b != 0)
                .collect();
            if let Some(n) = std::str::from_utf8(&bytes)
                .ok()
                .and_then(|s| s.strip_prefix("larp.wave_size="))
            {
                return n.parse().ok();
            }
        }
        // (debug instructions come before the annotations; nothing past them)
        if words[at] & 0xffff == OP_DECORATE {
            return None;
        }
        at += count;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A compute program's bindings: the user data, two root views and a table's UAV.
    #[test]
    fn bindings_of_a_program() {
        let w = words(include_bytes!("../tests/shaders/scale.cs.spv")).unwrap();
        let b = bound(&w).unwrap();
        let at: Vec<(u32, u32)> = b.iter().map(|b| (b.set, b.binding)).collect();
        assert_eq!(at, [(0, 0), (1, 256), (1, 512), (1, 513)], "{b:?}");
        assert!(
            b[1..]
                .iter()
                .all(|b| b.ty == vk::DescriptorType::STORAGE_BUFFER)
        );
        assert_eq!(b[0].ty, vk::DescriptorType::UNIFORM_BUFFER);
        assert_eq!(b[0].bytes, 4);
    }
}
