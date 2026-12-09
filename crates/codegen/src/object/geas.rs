use std::{
    collections::BTreeSet,
    fmt::{self, Write},
    sync::Arc,
};

use rustc_hash::{FxHashMap, FxHashSet};
use sonatina_ir::Module;
use sonatina_triple::{EvmVersion, OperatingSystem};

use super::{
    SectionId, SymbolDef, SymbolId,
    link::{SectionEmbed, symbol_id},
};
use crate::{
    isa::evm::opcode::OpCode,
    machinst::{
        assemble::{FuncLayout, ObjectLayout},
        vcode::{SymFixupKind, VCodeFixup, VCodeInst},
    },
};

/// A self-contained geas program. Use `Display` to write its source text.
#[derive(Debug, Clone)]
pub struct GeasSource(Arc<SectionSource>);

#[derive(Debug)]
struct SectionSource {
    fork: &'static str,
    body: String,
    embeds: Vec<(SectionId, GeasSource)>,
}

impl fmt::Display for GeasSource {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(out, "#pragma target \"{}\"\n", self.0.fork)?;
        self.write_embeds(out, &mut FxHashSet::default())?;
        out.write_str(&self.0.body)
    }
}

impl GeasSource {
    fn write_embeds(
        &self,
        out: &mut fmt::Formatter<'_>,
        written: &mut FxHashSet<SectionId>,
    ) -> fmt::Result {
        for (id, source) in &self.0.embeds {
            if written.insert(*id) {
                source.write_embeds(out, written)?;
                writeln!(out, "#define %{}() {{", macro_name(*id))?;
                out.write_str(&source.0.body)?;
                writeln!(out, "}}\n")?;
            }
        }
        Ok(())
    }
}

fn macro_name(id: SectionId) -> String {
    format!("section_{}_{}", id.object.0, id.section)
}

pub(super) fn render_section(
    module: &Module,
    layout: &ObjectLayout<OpCode>,
    symtab: &FxHashMap<SymbolId, SymbolDef>,
    blobs: &[Vec<u8>],
    embeds: &[SectionEmbed<'_>],
) -> GeasSource {
    let units = layout
        .functions()
        .iter()
        .map(|(&func, unit)| {
            let name = module
                .ctx
                .func_sig(func, |sig| format!("function {:?}", sig.name()));
            (name, unit)
        })
        .chain(
            layout
                .section_units()
                .values()
                .map(|unit| (format!("section helper {:?}", unit.name()), unit.layout())),
        )
        .collect::<Vec<_>>();

    let mut labels = BTreeSet::new();
    for (_, unit) in &units {
        for inst in instructions(unit) {
            if let Some(relocation) = relocation(unit, inst, symtab) {
                match relocation {
                    Relocation::Address(offset) => {
                        labels.insert(offset);
                    }
                    Relocation::Size { start, end } => labels.extend([start, end]),
                }
            }
        }
    }

    // Geas instruction macros have local labels. Subtracting their start
    // address keeps embedded code offsets relative to the embedded section.
    let mut body = String::from(".section_start:\n");
    for (name, unit) in units {
        writeln!(body, "\n;; {name}").unwrap();
        for inst in instructions(unit) {
            let pc = unit.insn_offset(inst);
            let vcode = unit.vcode();
            let op = vcode.insts[inst];
            if labels.contains(&pc) {
                if matches!(op, OpCode::JUMPDEST) {
                    writeln!(body, "l{pc:x}:").unwrap();
                    continue;
                }
                writeln!(body, ".l{pc:x}:").unwrap();
            }

            match mnemonic(op) {
                Some(name) => write!(body, "    {name}").unwrap(),
                None => write!(body, "    #bytes 0x{:02x} ; {op:?}", op as u8).unwrap(),
            }
            if let Some(relocation) = relocation(unit, inst, symtab) {
                if matches!(op, OpCode::PUSH0) {
                    // Geas does not accept an operand on an explicit PUSH0.
                    body.push_str(" ; ");
                } else {
                    body.push(' ');
                }
                write!(body, "{relocation}").unwrap();
            } else if let Some((_, bytes)) = vcode.inst_imm_bytes.get(inst)
                && !bytes.is_empty()
            {
                body.push_str(" 0x");
                write_hex(&mut body, bytes);
            }
            body.push('\n');
        }
    }

    let mut pc = layout.code_end();
    for bytes in blobs {
        if bytes.is_empty() {
            continue;
        }
        body.push_str("\n;; Data\n");
        let start = pc;
        let end = start + bytes.len() as u32;
        for label in labels.range(start..end).copied() {
            write_data(
                &mut body,
                &bytes[(pc - start) as usize..(label - start) as usize],
            );
            writeln!(body, ".l{label:x}:").unwrap();
            pc = label;
        }
        write_data(&mut body, &bytes[(pc - start) as usize..]);
        pc = end;
    }

    for embed in embeds {
        let size = embed.artifact.bytes.len() as u32;
        writeln!(body, "\n;; Embedded section {:?}", embed.symbol.0).unwrap();
        if size != 0 && labels.contains(&pc) {
            writeln!(body, ".l{pc:x}:").unwrap();
        }
        writeln!(body, "    %{}()", macro_name(embed.id)).unwrap();
        pc += size;
    }
    if labels.contains(&pc) {
        writeln!(body, ".l{pc:x}:").unwrap();
    }

    GeasSource(Arc::new(SectionSource {
        fork: geas_fork(module.ctx.triple.operating_system),
        body,
        embeds: embeds
            .iter()
            .map(|embed| {
                (
                    embed.id,
                    embed.artifact.geas.clone().expect("embedded geas source"),
                )
            })
            .collect(),
    }))
}

fn instructions(unit: &FuncLayout<OpCode>) -> impl Iterator<Item = VCodeInst> + '_ {
    unit.block_order()
        .iter()
        .flat_map(|&block| unit.block_insns(block))
}

enum Relocation {
    Address(u32),
    Size { start: u32, end: u32 },
}

impl fmt::Display for Relocation {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Address(offset) => write!(out, "@l{offset:x} - @section_start"),
            Self::Size { start, end } => write!(out, "@l{end:x} - @l{start:x}"),
        }
    }
}

fn relocation(
    unit: &FuncLayout<OpCode>,
    inst: VCodeInst,
    symtab: &FxHashMap<SymbolId, SymbolDef>,
) -> Option<Relocation> {
    let (_, fixup) = unit.vcode().fixups.get(inst)?;
    Some(match fixup {
        VCodeFixup::Label(label) => Relocation::Address(unit.label_target(*label)),
        VCodeFixup::Sym(fixup) => {
            let def = symtab[&symbol_id(&fixup.sym)];
            match fixup.kind {
                SymFixupKind::Addr => Relocation::Address(def.offset),
                SymFixupKind::Size => Relocation::Size {
                    start: def.offset,
                    end: def.offset + def.size,
                },
            }
        }
    })
}

fn write_data(out: &mut String, bytes: &[u8]) {
    for chunk in bytes.chunks(32) {
        out.push_str("    #bytes 0x");
        write_hex(out, chunk);
        out.push('\n');
    }
}

fn write_hex(out: &mut String, bytes: &[u8]) {
    for byte in bytes {
        write!(out, "{byte:02x}").unwrap();
    }
}

// From geas b2e2b0003c01765e5a9bd68d992dddfc2067d0b0,
// internal/evm/forkdefs.go and internal/evm/ops.go.
fn geas_fork(system: OperatingSystem) -> &'static str {
    match system {
        OperatingSystem::Evm(EvmVersion::Amsterdam | EvmVersion::Bogota) => "amsterdam",
        _ => "osaka",
    }
}

fn mnemonic(op: OpCode) -> Option<String> {
    let name = match op as u8 {
        0x44 => "random".into(),
        0xff => "sendall".into(),
        0x00..=0x0b
        | 0x10..=0x1e
        | 0x20
        | 0x30..=0x4a
        | 0x50..=0xa4
        | 0xf0..=0xf5
        | 0xfa
        | 0xfd => format!("{op:?}").to_ascii_lowercase(),
        // INVALID and the frame transaction opcodes are outside these tables.
        _ => return None,
    };
    Some(name)
}
