//! Linking a mesh program's per-primitive outputs to the pixel program behind it, a vertex or
//! geometry program's outputs to the pixel inputs it does not write ([`fill_outputs`]), and a pixel
//! program's second output to the second source of dual-source blending.
//!
//! D3D12 links stages by semantic name; Vulkan by `Location`. The translator puts a mesh
//! program's per-primitive outputs at `Location` 16 + their row, decorated `PerPrimitiveEXT`
//! (`larp_shader::emit::bitcode::to_spirv`). A pixel program is translated without knowing what
//! feeds it, so it reads the same values at its own signature's rows as ordinary inputs. At
//! pipeline creation the pair is linked by name: each pixel input named as a per-primitive
//! output of the mesh program moves to that output's `Location` and `Component` and is
//! decorated `PerPrimitiveEXT`, with the capability and extension that needs. Names are the
//! variables' `OpName`s, without DXC's `in.var.` and `out.var.` prefixes.

use std::collections::HashMap;

const OP_EXTENSION: u32 = 10;
const OP_CAPABILITY: u32 = 17;
const OP_NAME: u32 = 5;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const STORAGE_INPUT: u32 = 1;
const STORAGE_OUTPUT: u32 = 3;
const LOCATION: u32 = 30;
const COMPONENT: u32 = 31;
const INDEX: u32 = 32;
const PER_PRIMITIVE: u32 = 5271;
const CAPABILITY_MESH: u32 = 5283;
const EXTENSION: &str = "SPV_EXT_mesh_shader";

/// The instructions of a module: (opcode, the instruction's words).
fn instructions(words: &[u32]) -> Option<Vec<(u32, &[u32])>> {
    let mut at = 5;
    let mut out = Vec::new();
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return None;
        }
        out.push((words[at] & 0xFFFF, &words[at..at + count]));
        at += count;
    }
    (words.len() >= 5).then_some(out)
}

fn string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn encode(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn key(name: &str) -> &str {
    name.trim_start_matches("in.var.")
        .trim_start_matches("out.var.")
}

/// What a module says of its variables: names, decorations, storage classes.
struct Interface {
    names: HashMap<u32, String>,
    /// Per variable: (decoration, first operand).
    decorations: HashMap<u32, Vec<(u32, Option<u32>)>>,
    storage: HashMap<u32, u32>,
}

impl Interface {
    fn of(code: &[(u32, &[u32])]) -> Self {
        let mut i = Interface {
            names: HashMap::new(),
            decorations: HashMap::new(),
            storage: HashMap::new(),
        };
        for &(op, w) in code {
            match op {
                OP_NAME if w.len() >= 3 => {
                    i.names.insert(w[1], string(&w[2..]));
                }
                OP_DECORATE if w.len() >= 3 => {
                    i.decorations
                        .entry(w[1])
                        .or_default()
                        .push((w[2], w.get(3).copied()));
                }
                OP_VARIABLE if w.len() >= 4 => {
                    i.storage.insert(w[2], w[3]);
                }
                _ => {}
            }
        }
        i
    }

    fn decoration(&self, id: u32, which: u32) -> Option<Option<u32>> {
        self.decorations
            .get(&id)?
            .iter()
            .find(|d| d.0 == which)
            .map(|d| d.1)
    }
}

/// The pixel program linked to the mesh program's per-primitive outputs; `None` where it
/// reads none of them (or either module cannot be read), and is used as it is.
pub(crate) fn per_primitive(mesh: &[u32], pixel: &[u32]) -> Option<Vec<u32>> {
    let mesh_code = instructions(mesh)?;
    let m = Interface::of(&mesh_code);
    // Per-primitive outputs by name: (location, component).
    let outputs: HashMap<&str, (u32, u32)> = m
        .storage
        .iter()
        .filter(|&(_, &s)| s == STORAGE_OUTPUT)
        .filter(|&(id, _)| m.decoration(*id, PER_PRIMITIVE).is_some())
        .filter_map(|(id, _)| {
            let location = m.decoration(*id, LOCATION)??;
            let component = m.decoration(*id, COMPONENT).flatten().unwrap_or(0);
            Some((key(m.names.get(id)?), (location, component)))
        })
        .collect();
    if outputs.is_empty() {
        return None;
    }
    let code = instructions(pixel)?;
    let p = Interface::of(&code);
    // The pixel inputs to link: id to (location, component).
    let linked: HashMap<u32, (u32, u32)> = p
        .storage
        .iter()
        .filter(|&(_, &s)| s == STORAGE_INPUT)
        .filter_map(|(id, _)| Some((*id, *outputs.get(key(p.names.get(id)?))?)))
        .collect();
    if linked.is_empty() {
        return None;
    }
    let has_capability = code
        .iter()
        .any(|&(op, w)| op == OP_CAPABILITY && w.get(1) == Some(&CAPABILITY_MESH));
    let has_extension = code
        .iter()
        .any(|&(op, w)| op == OP_EXTENSION && string(&w[1..]) == EXTENSION);
    let mut out = pixel[..5].to_vec();
    let mut added_preamble = false;
    for (i, &(op, w)) in code.iter().enumerate() {
        match op {
            OP_DECORATE if linked.contains_key(&w[1]) => {
                let (location, component) = linked[&w[1]];
                match w[2] {
                    LOCATION => {
                        out.extend([w[0], w[1], LOCATION, location]);
                        // What the variable lacks, beside its location.
                        if component != 0 && p.decoration(w[1], COMPONENT).is_none() {
                            out.extend([4 << 16 | OP_DECORATE, w[1], COMPONENT, component]);
                        }
                        if p.decoration(w[1], PER_PRIMITIVE).is_none() {
                            out.extend([3 << 16 | OP_DECORATE, w[1], PER_PRIMITIVE]);
                        }
                    }
                    COMPONENT => out.extend([w[0], w[1], COMPONENT, component]),
                    _ => out.extend_from_slice(w),
                }
            }
            _ => out.extend_from_slice(w),
        }
        // The capability and extension, after the module's own capabilities and extensions.
        let next = code.get(i + 1).map(|c| c.0);
        let preamble = |op| op == OP_CAPABILITY || op == OP_EXTENSION;
        if !added_preamble && preamble(op) && !next.is_some_and(preamble) {
            if !has_capability {
                out.extend([2 << 16 | OP_CAPABILITY, CAPABILITY_MESH]);
            }
            if !has_extension {
                let name = encode(EXTENSION);
                out.push(((1 + name.len() as u32) << 16) | OP_EXTENSION);
                out.extend(name);
            }
            added_preamble = true;
        }
    }
    Some(out)
}

/// The pixel program with its output at `Location` 1 moved to `Location` 0, `Index` 1: the
/// second source of dual-source blending, which D3D12 names `SV_Target1` and Vulkan reads only
/// there (`maxFragmentDualSrcAttachments` is 1). `None` where it writes nothing at `Location` 1
/// (or cannot be read), and is used as it is.
pub(crate) fn dual_source(pixel: &[u32]) -> Option<Vec<u32>> {
    let code = instructions(pixel)?;
    let p = Interface::of(&code);
    let second = p
        .storage
        .iter()
        .filter(|&(_, &s)| s == STORAGE_OUTPUT)
        .map(|(&id, _)| id)
        .find(|&id| p.decoration(id, LOCATION) == Some(Some(1)))?;
    if p.decoration(second, INDEX).is_some() {
        return None;
    }
    let mut out = pixel[..5].to_vec();
    out.reserve(pixel.len() - 1);
    for &(op, w) in &code {
        if op == OP_DECORATE && w[1] == second && w[2] == LOCATION {
            out.extend([w[0], second, LOCATION, 0]);
            out.extend([4 << 16 | OP_DECORATE, second, INDEX, 1]);
        } else {
            out.extend_from_slice(w);
        }
    }
    Some(out)
}

const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const BUILT_IN: u32 = 11;

/// A scalar or vector of 32-bit values: (component opcode and its operands, count).
#[derive(Clone, Copy, PartialEq, Eq)]
struct Plain {
    scalar: (u32, u32, u32),
    count: u32,
}

/// The module's types, as far as an interface variable needs them.
struct Types<'a> {
    by_id: HashMap<u32, &'a [u32]>,
}

impl<'a> Types<'a> {
    fn of(code: &[(u32, &'a [u32])]) -> Self {
        let by_id = code
            .iter()
            .filter(|&&(op, w)| {
                matches!(
                    op,
                    OP_TYPE_INT
                        | OP_TYPE_FLOAT
                        | OP_TYPE_VECTOR
                        | OP_TYPE_MATRIX
                        | OP_TYPE_ARRAY
                        | OP_TYPE_POINTER
                        | OP_CONSTANT
                ) && w.len() >= 3
            })
            .map(|&(op, w)| (if op == OP_CONSTANT { w[2] } else { w[1] }, w))
            .collect();
        Types { by_id }
    }

    /// The type a pointer type points to.
    fn pointee(&self, pointer: u32) -> Option<u32> {
        let w = self.by_id.get(&pointer)?;
        (w[0] & 0xFFFF == OP_TYPE_POINTER).then(|| w.get(3).copied())?
    }

    /// A 32-bit scalar or vector type's shape.
    fn plain(&self, ty: u32) -> Option<Plain> {
        let w = self.by_id.get(&ty)?;
        match w[0] & 0xFFFF {
            OP_TYPE_FLOAT if w.get(2) == Some(&32) => Some(Plain {
                scalar: (OP_TYPE_FLOAT, 32, 0),
                count: 1,
            }),
            OP_TYPE_INT if w.get(2) == Some(&32) => Some(Plain {
                scalar: (OP_TYPE_INT, 32, *w.get(3)?),
                count: 1,
            }),
            OP_TYPE_VECTOR => Some(Plain {
                count: *w.get(3)?,
                ..self.plain(*w.get(2)?)?
            }),
            _ => None,
        }
    }

    /// The locations a type takes (32-bit components only; `None`: not known).
    fn locations(&self, ty: u32) -> Option<u32> {
        if self.plain(ty).is_some() {
            return Some(1);
        }
        let w = self.by_id.get(&ty)?;
        match w[0] & 0xFFFF {
            OP_TYPE_MATRIX => Some(self.locations(*w.get(2)?)? * w.get(3)?),
            OP_TYPE_ARRAY => {
                let length = self.by_id.get(w.get(3)?)?;
                (length[0] & 0xFFFF == OP_CONSTANT)
                    .then(|| Some(self.locations(*w.get(2)?)? * length.get(3)?))?
            }
            _ => None,
        }
    }
}

/// What [`fill_outputs`] adds to a module: ids past its bound, and the types and variables
/// declared for them.
struct Adds {
    bound: u32,
    words: Vec<u32>,
    /// Each type the module declares: (opcode and operands, id).
    declared: Vec<(Vec<u32>, u32)>,
}

impl Adds {
    fn fresh(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    /// The type of opcode `op` and `operands`: the module's, or one declared.
    fn ty(&mut self, op: u32, operands: &[u32]) -> u32 {
        let mut key = vec![op];
        key.extend_from_slice(operands);
        if let Some((_, id)) = self.declared.iter().find(|(k, _)| *k == key) {
            return *id;
        }
        let id = self.fresh();
        self.words.push(((2 + operands.len() as u32) << 16) | op);
        self.words.push(id);
        self.words.extend_from_slice(operands);
        self.declared.push((key, id));
        id
    }
}

/// The last stage before the pixel program (a vertex or geometry program) with an output of its
/// own for each pixel input it has none at: written never, so read as undefined, which is what
/// D3D12 gives an input the stage before does not write, where Vulkan asks every input's
/// location and components of the stage before. `None` where the pixel program reads nothing
/// the stage does not write (or either module cannot be read, or an output's size is not
/// known), and the stage is used as it is.
pub(crate) fn fill_outputs(before: &[u32], pixel: &[u32]) -> Option<Vec<u32>> {
    let code = instructions(before)?;
    let b = Interface::of(&code);
    let bt = Types::of(&code);
    let pixel_code = instructions(pixel)?;
    let p = Interface::of(&pixel_code);
    let pt = Types::of(&pixel_code);
    // (each variable's pointer type, a module's ids its own)
    let pointers = |code: &[(u32, &[u32])]| -> HashMap<u32, u32> {
        code.iter()
            .filter(|&&(op, w)| op == OP_VARIABLE && w.len() >= 4)
            .map(|&(_, w)| (w[2], w[1]))
            .collect()
    };
    let (bp, pp) = (pointers(&code), pointers(&pixel_code));
    // The components the stage writes, per location (a bit each).
    let mut written: HashMap<u32, u32> = HashMap::new();
    for (&id, _) in b.storage.iter().filter(|&(_, &s)| s == STORAGE_OUTPUT) {
        if b.decoration(id, BUILT_IN).is_some() {
            continue;
        }
        let Some(Some(location)) = b.decoration(id, LOCATION) else {
            continue;
        };
        let ty = bt.pointee(bp[&id])?;
        if let Some(plain) = bt.plain(ty) {
            let component = b.decoration(id, COMPONENT).flatten().unwrap_or(0);
            *written.entry(location).or_default() |= ((1 << plain.count) - 1) << component;
        } else {
            for l in location..location + bt.locations(ty)? {
                written.insert(l, 0xF);
            }
        }
    }
    // The pixel inputs the stage writes none of: (location, component, shape).
    let mut missing: Vec<(u32, u32, Plain)> = Vec::new();
    for (&id, _) in p.storage.iter().filter(|&(_, &s)| s == STORAGE_INPUT) {
        if p.decoration(id, BUILT_IN).is_some() {
            continue;
        }
        let Some(Some(location)) = p.decoration(id, LOCATION) else {
            continue;
        };
        // (inputs of other shapes, and those the stage writes a part of, are left)
        let Some(plain) = pt.pointee(pp[&id]).and_then(|t| pt.plain(t)) else {
            continue;
        };
        let component = p.decoration(id, COMPONENT).flatten().unwrap_or(0);
        let mask = ((1 << plain.count) - 1) << component;
        if written.get(&location).copied().unwrap_or(0) & mask == 0 {
            *written.entry(location).or_default() |= mask;
            missing.push((location, component, plain));
        }
    }
    if missing.is_empty() {
        return None;
    }
    missing.sort_by_key(|m| (m.0, m.1));

    // New ids past the module's bound; types the module has are used again (SPIR-V declares
    // each scalar, vector and pointer type once).
    let mut adds = Adds {
        bound: before[3],
        words: Vec::new(),
        declared: code
            .iter()
            .filter(|&&(op, _)| {
                matches!(
                    op,
                    OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_POINTER
                )
            })
            .map(|&(op, w)| {
                let mut key = vec![op];
                key.extend_from_slice(&w[2..]);
                (key, w[1])
            })
            .collect(),
    };
    let mut decorations: Vec<u32> = Vec::new();
    let mut variables: Vec<u32> = Vec::new();
    for &(location, component, plain) in &missing {
        let (op, width, sign) = plain.scalar;
        let scalar = if op == OP_TYPE_INT {
            adds.ty(OP_TYPE_INT, &[width, sign])
        } else {
            adds.ty(OP_TYPE_FLOAT, &[width])
        };
        let value = if plain.count > 1 {
            adds.ty(OP_TYPE_VECTOR, &[scalar, plain.count])
        } else {
            scalar
        };
        let pointer = adds.ty(OP_TYPE_POINTER, &[STORAGE_OUTPUT, value]);
        let var = adds.fresh();
        adds.words
            .extend([4 << 16 | OP_VARIABLE, pointer, var, STORAGE_OUTPUT]);
        variables.push(var);
        decorations.extend([4 << 16 | OP_DECORATE, var, LOCATION, location]);
        if component != 0 {
            decorations.extend([4 << 16 | OP_DECORATE, var, COMPONENT, component]);
        }
    }
    let (bound, types) = (adds.bound, adds.words);

    let last_decoration = code.iter().rposition(|&(op, _)| op == OP_DECORATE)?;
    let first_function = code.iter().position(|&(op, _)| op == OP_FUNCTION)?;
    let mut out = before[..5].to_vec();
    out[3] = bound;
    out.reserve(before.len() + types.len() + decorations.len() + variables.len());
    for (i, &(op, w)) in code.iter().enumerate() {
        if i == first_function {
            out.extend_from_slice(&types);
        }
        if op == OP_ENTRY_POINT {
            out.push(w[0] + ((variables.len() as u32) << 16));
            out.extend_from_slice(&w[1..]);
            out.extend_from_slice(&variables);
        } else {
            out.extend_from_slice(w);
        }
        if i == last_decoration {
            out.extend_from_slice(&decorations);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_round_trip() {
        for s in ["", "abc", "abcd", "SPV_EXT_mesh_shader"] {
            let w = encode(s);
            assert_eq!(w.len(), s.len() / 4 + 1);
            assert_eq!(string(&w), s);
        }
        assert_eq!(key("in.var.COLOR0"), "COLOR0");
        assert_eq!(key("out.var.COLOR0"), "COLOR0");
        assert_eq!(key("COLOR0"), "COLOR0");
    }

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn a_pixel_input_moves_to_the_per_primitive_output_of_its_name() {
        let mesh = words(include_bytes!("../tests/shaders/prims.ms.spv"));
        let pixel = words(include_bytes!("../tests/shaders/prims.ps.spv"));
        let linked = per_primitive(&mesh, &pixel).unwrap();
        let code = instructions(&linked).unwrap();
        let i = Interface::of(&code);
        let id = |name: &str| *i.names.iter().find(|(_, n)| n.as_str() == name).unwrap().0;
        let color = id("in.var.COLOR0");
        assert_eq!(i.decoration(color, LOCATION), Some(Some(16)));
        assert!(i.decoration(color, PER_PRIMITIVE).is_some());
        // The per-vertex input stays where it was.
        let shade = id("in.var.TEXCOORD0");
        assert_eq!(i.decoration(shade, LOCATION), Some(Some(0)));
        assert!(i.decoration(shade, PER_PRIMITIVE).is_none());
        assert!(
            code.iter()
                .any(|&(op, w)| op == OP_CAPABILITY && w[1] == CAPABILITY_MESH)
        );
        assert!(
            code.iter()
                .any(|&(op, w)| op == OP_EXTENSION && string(&w[1..]) == EXTENSION)
        );
        assert_eq!(
            linked.len(),
            pixel.len() + 3 + 2 + 1 + encode(EXTENSION).len()
        );
        // Linked again: nothing more to add.
        let again = per_primitive(&mesh, &linked).unwrap();
        assert_eq!(again, linked);
        // A mesh program with no per-primitive outputs links nothing.
        let plain = words(include_bytes!("../tests/shaders/triangle.ms.spv"));
        assert!(per_primitive(&plain, &pixel).is_none());
    }

    #[test]
    fn the_output_at_location_1_becomes_the_second_source() {
        // Two outputs (ids 7, 8) at locations 0 and 1, and an input (id 9) at location 1.
        let decorate = |id, d, v| [4 << 16 | OP_DECORATE, id, d, v];
        let variable = |id, storage| [4 << 16 | OP_VARIABLE, 1, id, storage];
        let mut pixel = vec![0x0723_0203, 0x0001_0600, 0, 10, 0];
        pixel.extend(decorate(7, LOCATION, 0));
        pixel.extend(decorate(8, LOCATION, 1));
        pixel.extend(decorate(9, LOCATION, 1));
        pixel.extend(variable(7, STORAGE_OUTPUT));
        pixel.extend(variable(8, STORAGE_OUTPUT));
        pixel.extend(variable(9, STORAGE_INPUT));
        let dual = dual_source(&pixel).unwrap();
        let i = Interface::of(&instructions(&dual).unwrap());
        assert_eq!(i.decoration(7, LOCATION), Some(Some(0)));
        assert_eq!(i.decoration(7, INDEX), None);
        assert_eq!(i.decoration(8, LOCATION), Some(Some(0)));
        assert_eq!(i.decoration(8, INDEX), Some(Some(1)));
        assert_eq!(i.decoration(9, LOCATION), Some(Some(1)));
        assert_eq!(dual.len(), pixel.len() + 4);
        // Done once: nothing at location 1 is left.
        assert!(dual_source(&dual).is_none());
    }

    #[test]
    fn modules_that_cannot_be_read_are_left_alone() {
        assert!(per_primitive(&[], &[]).is_none());
        assert!(per_primitive(&[0x0723_0203, 0, 0, 0, 0, 0], &[]).is_none());
    }

    #[test]
    fn the_stage_before_gets_outputs_for_the_pixel_inputs_it_does_not_write() {
        let vertex = words(include_bytes!("../tests/shaders/fill.vs.spv"));
        let pixel = words(include_bytes!("../tests/shaders/fill.ps.spv"));
        let filled = fill_outputs(&vertex, &pixel).unwrap();
        if let Ok(path) = std::env::var("LARP_LINK_DUMP") {
            let bytes: Vec<u8> = filled.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(path, bytes).unwrap();
        }
        let code = instructions(&filled).unwrap();
        let i = Interface::of(&code);
        let types = Types::of(&code);
        let pointers: HashMap<u32, u32> = code
            .iter()
            .filter(|&&(op, w)| op == OP_VARIABLE && w.len() >= 4)
            .map(|&(_, w)| (w[2], w[1]))
            .collect();
        // (location, component, components, integer) of each output with a location
        let mut outputs: Vec<(u32, u32, u32, bool)> = i
            .storage
            .iter()
            .filter(|&(_, &s)| s == STORAGE_OUTPUT)
            .filter_map(|(&id, _)| {
                let location = i.decoration(id, LOCATION)??;
                let component = i.decoration(id, COMPONENT).flatten().unwrap_or(0);
                let plain = types.plain(types.pointee(pointers[&id])?)?;
                Some((
                    location,
                    component,
                    plain.count,
                    plain.scalar.0 == OP_TYPE_INT,
                ))
            })
            .collect();
        outputs.sort();
        assert_eq!(
            outputs,
            [
                (0, 0, 4, false),
                (1, 0, 2, false),
                (1, 2, 2, false),
                (3, 0, 1, true)
            ]
        );
        // the entry point names the new ones; the bound covers them
        let entry = code.iter().find(|c| c.0 == OP_ENTRY_POINT).unwrap().1;
        assert_eq!(entry.len(), 3 + 2 + 3 + 2);
        assert!(filled[3] > vertex[3]);
        // a pixel program that reads only what is written leaves the stage as it is
        assert!(fill_outputs(&vertex, &vertex).is_none());
    }
}
