use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::OnceLock,
};

use sonatina_codegen::{
    isa::evm::{EvmBackend, PushWidthPolicy},
    object::{CompileOptions, ObjectArtifact, compile_object},
};
use sonatina_ir::isa::evm::Evm;
use sonatina_parser::parse_module;

pub(super) fn binary() -> Option<&'static Path> {
    static GEAS: OnceLock<Option<PathBuf>> = OnceLock::new();
    GEAS.get_or_init(|| {
        let binary = env::var_os("SONATINA_GEAS")
            .and_then(|path| fs::canonicalize(path).ok())
            .filter(|path| path.is_file());
        if binary.is_none() {
            eprintln!("Skipping geas round trips: set SONATINA_GEAS to the geas binary path");
        }
        binary
    })
    .as_deref()
}

pub(super) fn check_artifacts(fixture: &str, artifacts: &[ObjectArtifact]) {
    let Some(geas) = binary() else {
        return;
    };
    for artifact in artifacts {
        for (name, section) in &artifact.sections {
            let case = format!("{fixture} @{}.{}", artifact.object.0, name.0);
            let source = section.geas.as_ref().expect("geas listing").to_string();
            let mut child = Command::new(geas)
                .args(["-a", "-bin", "-no-stackcheck", "-"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("start geas");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(source.as_bytes())
                .unwrap();
            let output = child.wait_with_output().expect("wait for geas");
            assert!(
                output.status.success(),
                "{case}: geas failed\n{}\n{source}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                output.stdout == section.bytes,
                "{case}: geas produced {} instead of {}\n{source}",
                hex::encode(output.stdout),
                hex::encode(&section.bytes)
            );
            println!(
                "geas round trip passed: {case} ({} bytes)",
                section.bytes.len()
            );
        }
    }
}

#[test]
fn geas_preserves_explicit_push_widths_and_repeated_embeds() {
    let module = parse_module(
        r#"
target = "evm-ethereum-osaka"

global public const [i8; 3] $blob = [0, 1, 0];

func public %init() {
    block0:
        v0.i256 = sym_addr &runtime;
        v1.i256 = sym_size &runtime;
        evm_code_copy 0.i256 v0 v1;
        evm_return 0.i256 v1;
}

func public %runtime() {
    block0:
        v0.i256 = evm_calldata_size;
        v1.i1 = eq v0 0.i256;
        br v1 block1 block2;

    block1:
        v2.i256 = sym_addr $blob;
        v3.i256 = sym_size $blob;
        evm_code_copy 0.i256 v2 v3;
        evm_return 0.i256 v3;

    block2:
        evm_invalid;
}

object @Contract {
    section init {
        entry %init;
        embed .runtime as &runtime;
        embed .runtime as &other;
    }
    section runtime {
        entry %runtime;
        data $blob;
    }
}
"#,
    )
    .unwrap()
    .module;
    let backend = EvmBackend::new(Evm::new(module.ctx.triple));
    let opts = CompileOptions {
        fixup_policy: PushWidthPolicy::Push4,
        emit_geas: true,
        ..CompileOptions::default()
    };
    let artifact = compile_object(&module, &backend, "Contract", &opts).unwrap();
    let init = artifact.sections.values().next().unwrap();
    let listing = init.geas.as_ref().unwrap().to_string();
    assert!(listing.starts_with("#pragma target \"osaka\"\n"));
    assert!(listing.contains("    push4 @l"), "{listing}");
    assert!(listing.contains("    #bytes 0x000100\n"), "{listing}");
    assert!(listing.contains("    #bytes 0xfe ; INVALID\n"), "{listing}");
    assert_eq!(listing.matches("#define %section_0_1()").count(), 1);
    assert_eq!(listing.matches("    %section_0_1()").count(), 2);
    check_artifacts("explicit push widths and repeated embeds", &[artifact]);
}
