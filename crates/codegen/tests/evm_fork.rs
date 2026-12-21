use sonatina_codegen::{
    EvmCompile, EvmCompiler, OptLevel,
    backend::{Backend, BackendOptions},
    isa::evm::{EvmBackend, LateCleanupProfile},
    machinst::lower::SectionWorkModule,
    object::{CompileOptions, ObjectCompileError, compile_all_objects, compile_object},
    optim::Pipeline,
};
use sonatina_ir::{Module, isa::evm::Evm};
use sonatina_parser::parse_module;
use sonatina_triple::{EvmVersion, OperatingSystem};

const INSTRUCTIONS: &[(&str, &str)] = &[
    ("evm_approve", "evm_approve 0.i256 0.i256 3.i256;"),
    (
        "evm_tx_param",
        "v0.i256 = evm_tx_param 0.i256;\n    evm_stop;",
    ),
    (
        "evm_frame_data_load",
        "v0.i256 = evm_frame_data_load 0.i256 1.i256;\n    evm_stop;",
    ),
    (
        "evm_frame_data_copy",
        "evm_frame_data_copy 0.i256 0.i256 0.i256 1.i256;\n    evm_stop;",
    ),
    (
        "evm_frame_param",
        "v0.i256 = evm_frame_param 1.i256 4.i256;\n    evm_stop;",
    ),
    (
        "evm_has_claim",
        "v0.i256 = evm_has_claim 0.i256 0.i256 0.i256;\n    evm_stop;",
    ),
    ("evm_set_self_delegate", "evm_set_self_delegate 1.i256;"),
    (
        "evm_tx_trace",
        "v0.i256 = evm_tx_trace 17.i256 1.i256;\n    evm_stop;",
    ),
    (
        "evm_event_data_copy",
        "evm_event_data_copy 1.i256 0.i256 2.i256 0.i256;\n    evm_stop;",
    ),
    (
        "evm_set_code_from",
        "v0.i256 = evm_set_code_from 1.i256;\n    evm_stop;",
    ),
    ("evm_vouch", "evm_vouch 1.i256 2.i256;\n    evm_stop;"),
];

fn source(fork: impl std::fmt::Display, body: &str) -> String {
    format!(
        r#"
target = "evm-ethereum-{fork}"

func public %entry() {{
block0:
    {body}
}}

object @Contract {{
    section runtime {{
        entry %entry;
    }}
}}
"#
    )
}

fn parse(source: &str) -> Module {
    parse_module(source).expect("fixture parses").module
}

fn assert_fork_error<T>(result: Result<T, Vec<ObjectCompileError>>, fork: EvmVersion, inst: &str) {
    let Err(errors) = result else {
        panic!("{inst} unexpectedly compiled for {fork}");
    };
    let [ObjectCompileError::UnsupportedTarget { target, message }] = errors.as_slice() else {
        panic!("{inst} on {fork}: unexpected errors {errors:?}");
    };
    assert_eq!(target.operating_system, OperatingSystem::Evm(fork));
    assert!(
        message.contains(inst) && message.contains("bogota"),
        "{message}"
    );
}

#[test]
fn module_rejects_both_meanings_of_opcode_a7_across_objects() {
    let input = r#"
target = "evm-ethereum-bogota"

func public %delegate() {
block0:
    evm_set_self_delegate 1.i256;
}

func public %copy_code() {
block0:
    v0.i256 = evm_set_code_from 2.i256;
    evm_stop;
}

object @Contract {
    section runtime {
        entry %delegate;
    }
}

object @CopyCode {
    section runtime {
        entry %copy_code;
    }
}
"#;
    let module = parse(input);
    let backend = EvmBackend::new(Evm::new(module.ctx.triple));
    let opts = CompileOptions::default();

    let all = compile_all_objects(&module, &backend, &opts);
    let one = compile_object(&module, &backend, "Contract", &opts);
    let optimized = EvmCompile::new(parse(input))
        .with_opt_level(OptLevel::O2)
        .compile();
    for result in [all.map(|_| ()), one.map(|_| ()), optimized.map(|_| ())] {
        let errors = result.expect_err("the module uses both meanings of opcode 0xa7");
        let [ObjectCompileError::UnsupportedTarget { message, .. }] = errors.as_slice() else {
            panic!("unexpected errors {errors:?}");
        };
        for required in ["evm_set_self_delegate", "evm_set_code_from", "0xa7"] {
            assert!(message.contains(required), "{message}");
        }
    }
}

#[test]
fn frame_instructions_require_bogota_at_o0_and_o2() {
    for fork in [EvmVersion::Osaka, EvmVersion::Amsterdam] {
        for &(inst, body) in INSTRUCTIONS {
            for opt_level in [OptLevel::O0, OptLevel::O2] {
                let module = parse(&source(fork, body));
                assert_fork_error(
                    EvmCompile::new(module).with_opt_level(opt_level).compile(),
                    fork,
                    inst,
                );
            }
        }
    }
}

#[test]
fn frame_instruction_removed_by_optimization_still_requires_bogota() {
    let source = source(
        EvmVersion::Osaka,
        "br 0.i1 block1 block2;
block1:
    v0.i256 = evm_tx_param 0.i256;
    evm_stop;
block2:
    evm_stop;",
    );
    for opt_level in [OptLevel::O0, OptLevel::O2] {
        let mut compile = EvmCompile::new(parse(&source)).with_opt_level(opt_level);
        compile.optimize();
        assert_fork_error(compile.compile(), EvmVersion::Osaka, "evm_tx_param");
    }
}

#[test]
fn unused_function_outside_every_section_does_not_require_bogota() {
    let source = source(EvmVersion::Osaka, "evm_stop;").replace(
        "object @Contract {",
        r#"
func private %unreferenced() {
block0:
    v0.i256 = evm_tx_param 0.i256;
    evm_stop;
}

object @Contract {"#,
    );
    for opt_level in [OptLevel::O0, OptLevel::O2] {
        EvmCompile::new(parse(&source))
            .with_opt_level(opt_level)
            .compile()
            .expect("only the entry function is emitted");
    }
}

#[test]
fn direct_evm_compiler_requires_bogota() {
    let fork = EvmVersion::Osaka;
    let module = parse(&source(fork, INSTRUCTIONS[1].1));
    assert_fork_error(
        EvmCompiler::default().compile_module(&module, &BackendOptions::default()),
        fork,
        INSTRUCTIONS[1].0,
    );
}

#[test]
fn object_compilation_requires_bogota() {
    let options = CompileOptions::default();
    let mut accepted = Vec::new();
    for fork in [EvmVersion::Osaka, EvmVersion::Amsterdam] {
        for &(inst, body) in INSTRUCTIONS {
            let module = parse(&source(fork, body));
            for profile in [LateCleanupProfile::Off, LateCleanupProfile::Speed] {
                let backend =
                    EvmBackend::new(Evm::new(module.ctx.triple)).with_late_cleanup_profile(profile);
                for (api, result) in [
                    (
                        "compile_object",
                        compile_object(&module, &backend, "Contract", &options).map(|_| ()),
                    ),
                    (
                        "compile_all_objects",
                        compile_all_objects(&module, &backend, &options).map(|_| ()),
                    ),
                ] {
                    if result.is_ok() {
                        accepted.push((api, fork, profile, inst));
                    } else {
                        assert_fork_error(result, fork, inst);
                    }
                }
            }
        }
    }
    assert!(accepted.is_empty(), "unexpected success: {accepted:?}");
}

#[test]
fn direct_section_preparation_requires_bogota() {
    let mut accepted = Vec::new();
    for fork in [EvmVersion::Osaka, EvmVersion::Amsterdam] {
        for &(inst, body) in INSTRUCTIONS {
            let module = parse(&source(fork, body));
            for profile in [LateCleanupProfile::Off, LateCleanupProfile::Speed] {
                let backend =
                    EvmBackend::new(Evm::new(module.ctx.triple)).with_late_cleanup_profile(profile);
                let work = SectionWorkModule::from_roots(&module, module.funcs()[0], &[], &[]);
                match backend.prepare_section(work) {
                    Ok(_) => accepted.push((fork, profile, inst)),
                    Err(error) => {
                        assert!(error.contains(inst) && error.contains("bogota"), "{error}")
                    }
                }
            }
        }
    }
    assert!(accepted.is_empty(), "unexpected success: {accepted:?}");
}

#[test]
fn evm_backend_requires_matching_targets() {
    let bogota = parse(&source(EvmVersion::Bogota, "evm_stop;"));
    let osaka = parse(&source(EvmVersion::Osaka, "evm_stop;"));
    let osaka_backend = EvmBackend::new(Evm::new(osaka.ctx.triple));
    let bogota_backend = EvmBackend::new(Evm::new(bogota.ctx.triple));
    let options = CompileOptions::default();
    for (module, matching, mismatching, backend_target) in [
        (&bogota, &bogota_backend, &osaka_backend, osaka.ctx.triple),
        (&osaka, &osaka_backend, &bogota_backend, bogota.ctx.triple),
    ] {
        let expected = format!(
            "EVM backend targets {backend_target}, but the module targets {}",
            module.ctx.triple
        );
        let entry = module.funcs()[0];
        let work = || SectionWorkModule::from_roots(module, entry, &[], &[]);
        let prepared = matching.prepare_section(work()).expect("matching target");
        let lowered = matching
            .lower_function(&prepared, entry)
            .expect("matching target");

        assert_eq!(
            mismatching.prepare_section(work()).err().as_deref(),
            Some(expected.as_str())
        );
        for errors in [
            compile_object(module, mismatching, "Contract", &options)
                .expect_err("mismatched target"),
            compile_all_objects(module, mismatching, &options).expect_err("mismatched target"),
        ] {
            let [ObjectCompileError::UnsupportedTarget { target, message }] = errors.as_slice()
            else {
                panic!("expected a target mismatch, got {errors:?}");
            };
            assert_eq!(*target, backend_target);
            assert_eq!(*message, expected);
        }
        assert_eq!(
            mismatching
                .lower_function(&prepared, entry)
                .err()
                .as_deref(),
            Some(expected.as_str()),
        );
        assert_eq!(
            mismatching
                .post_lower_section(&prepared, &mut vec![(entry, lowered)])
                .err()
                .as_deref(),
            Some(expected.as_str()),
        );
    }
}

#[test]
fn variable_claims_gate_and_preserve_memory_reads() {
    let body = "evm_mstore8 0.i256 32.i256;
    v0.i256 = evm_has_claim_mem 1.i256 0.i256 66.i256;
    evm_stop;";
    let legacy = body.replace("evm_has_claim_mem", "evm_has_claim");
    for opt_level in [OptLevel::O0, OptLevel::O2] {
        for (fork, body, expected) in [
            ("bogota", body, "bogota+12930"),
            ("bogota+12930", legacy.as_str(), "word-based HASCLAIM"),
        ] {
            let errors = EvmCompile::new(parse(&source(fork, body)))
                .with_opt_level(opt_level)
                .compile()
                .expect_err("claim instruction has the wrong revision");
            let [ObjectCompileError::UnsupportedTarget { message, .. }] = errors.as_slice() else {
                panic!("unexpected errors {errors:?}");
            };
            assert!(message.contains(expected), "{message}");
        }
        let artifacts = EvmCompile::new(parse(&source("bogota+12930", body)))
            .with_opt_level(opt_level)
            .compile()
            .expect("target supports variable claims");
        let (_, runtime) = artifacts[0].sections.first().expect("runtime section");
        assert!(runtime.bytes.contains(&0xb4), "missing HASCLAIM");
        assert!(runtime.bytes.contains(&0x53), "missing MSTORE8");
    }
}

#[test]
fn dynamic_claim_and_raw_tx_parameter_compile_at_all_levels() {
    // Selector validity is checked at execution. Constant folding must not
    // turn a raw TXPARAM into an unsupported instruction.
    let folded = include_str!("fixtures/folded_tx_parameter.sntn");
    let runtime_selector = folded.replace("add 8.i256 8.i256", "evm_calldata_size");
    let literal = folded.replace("evm_tx_param v0", "evm_tx_param 16.i256");
    let dynamic = folded
        .replace(
            "func public",
            "evm_fixed_memory_limit = 0x140\n\nfunc public",
        )
        .replace("add 8.i256 8.i256", "evm_calldata_size")
        .replace("evm_tx_param v0", "evm_has_claim_mem 1.i256 160.i256 v0");
    for level in [OptLevel::O0, OptLevel::O2] {
        let too_small = dynamic.replace("0x140", "0x120");
        EvmCompile::new(parse(&too_small))
            .with_opt_level(level)
            .compile()
            .expect_err("a 130-byte read starting at 160 exceeds 288 bytes");
        for (input, opcode) in [
            (folded, 0xb0),
            (runtime_selector.as_str(), 0xb0),
            (literal.as_str(), 0xb0),
            (dynamic.as_str(), 0xb4),
        ] {
            let artifacts = EvmCompile::new(parse(input))
                .with_opt_level(level)
                .compile()
                .expect("valid frame instruction");
            let (_, runtime) = artifacts[0].sections.first().unwrap();
            assert!(runtime.bytes.contains(&opcode));
        }
    }
}

#[test]
fn explicit_bogota_proposals_compose_and_check_dependencies() {
    use sonatina_triple::TargetTriple;

    for target in [
        "osaka+7906",
        "bogota-8141+12930",
        "bogota-8141+8250",
        "bogota+8298",
        "bogota+7851+8298",
        "bogota+12930+12931",
        "bogota+12931+12932",
        "bogota+12930+12845",
        "bogota@70b153fe+12930",
        "bogota@70b153fe+12931",
        "bogota@70b153fe+12845",
        "bogota@latest+12932",
        "bogota-8141",
    ] {
        assert!(
            TargetTriple::parse(&format!("evm-ethereum-{target}")).is_err(),
            "{target}"
        );
    }
    for (input, canonical) in [
        ("bogota", "bogota"),
        ("bogota+8141", "bogota"),
        ("hegota-devnet-0", "bogota"),
        ("bogota@latest", "bogota@70b153fe"),
        ("bogota@70b153fe", "bogota@70b153fe"),
        ("bogota@70b153fe+12932", "bogota@70b153fe+12932"),
        ("bogota@70b153fe+12907", "bogota@70b153fe+12907"),
        ("bogota@c3fefb29", "bogota@c3fefb29"),
        ("bogota+12845", "bogota+12845"),
        ("bogota+12932+12930+12931", "bogota+12930+12931+12932"),
        ("bogota-eip8298", "bogota-7851+8298"),
    ] {
        assert_eq!(
            TargetTriple::parse(&format!("evm-ethereum-{input}"))
                .unwrap()
                .to_string(),
            format!("evm-ethereum-{canonical}"),
            "{input}"
        );
    }
    let txparam = "v0.i256 = evm_tx_param 16.i256;\n    evm_stop;";
    let trace = INSTRUCTIONS
        .iter()
        .find(|(name, _)| *name == "evm_tx_trace")
        .unwrap()
        .1;
    let set_code_from = INSTRUCTIONS
        .iter()
        .find(|(name, _)| *name == "evm_set_code_from")
        .unwrap()
        .1;
    let set_self_delegate = INSTRUCTIONS
        .iter()
        .find(|(name, _)| *name == "evm_set_self_delegate")
        .unwrap()
        .1;
    for (target, body, expected) in [
        ("bogota", trace, "requires proposal 7906"),
        ("bogota", set_code_from, "requires proposal 8298"),
        ("bogota+12930", trace, "requires proposal 7906"),
        ("bogota-7851", set_self_delegate, "requires proposal 7851"),
        (
            "bogota-7851+8298",
            set_self_delegate,
            "requires proposal 7851",
        ),
    ] {
        let errors = EvmCompile::new(parse(&source(target, body)))
            .compile()
            .expect_err("proposal is disabled");
        let [ObjectCompileError::UnsupportedTarget { message, .. }] = errors.as_slice() else {
            panic!("unexpected errors {errors:?}");
        };
        assert!(message.contains(expected), "{message}");
    }
    for (target, body) in [
        ("bogota+12930+12931+12932", txparam),
        ("bogota+7906+12930", trace),
        ("bogota-7851+8298", set_code_from),
    ] {
        EvmCompile::new(parse(&source(target, body)))
            .compile()
            .expect("all required proposals are active");
    }
}

#[test]
fn vouch_gating_and_opcode_encoding() {
    let body = "evm_vouch 17.i256 34.i256;\n    evm_stop;";
    for target in [
        "bogota",
        "bogota+12930",
        "bogota+12930+12931+12932",
        "bogota@c3fefb29",
        "hegota-v0.1.0",
        "bogota-frames",
    ] {
        let errors = EvmCompile::new(parse(&source(target, body)))
            .compile()
            .expect_err("VOUCH requires EIP-8565");
        let [ObjectCompileError::UnsupportedTarget { message, .. }] = errors.as_slice() else {
            panic!("{target}: unexpected errors {errors:?}");
        };
        assert!(message.contains("requires proposal 8565"), "{target}: {message}");
    }
    for target in [
        "bogota@70b153fe",
        "bogota@latest",
        "bogota@70b153fe+12932",
        "bogota@70b153fe+12907",
    ] {
        for opt_level in [OptLevel::O0, OptLevel::O2] {
            let artifacts = EvmCompile::new(parse(&source(target, body)))
                .with_opt_level(opt_level)
                .compile()
                .expect("EIP-8565 is enabled");
            let (_, runtime) = artifacts[0].sections.first().expect("runtime section");
            // Top of stack is key (0x11), second is value (0x22).
            let expected = [0x60, 0x22, 0x60, 0x11, 0xa5];
            assert!(
                runtime
                    .bytes
                    .windows(expected.len())
                    .any(|w| w == expected),
                "{target} ({opt_level:?}): expected {expected:02x?} in {:02x?}",
                runtime.bytes
            );
        }
    }
}

#[test]
fn txparam_sig_hash_and_keyed_nonce_selectors() {
    let sig_hash = "v0.i256 = evm_tx_param 8.i256;\n    evm_stop;";
    for target in [
        "bogota@70b153fe",
        "bogota@latest",
        "bogota@70b153fe+12932",
        "bogota@70b153fe+12907",
        "bogota@c3fefb29",
    ] {
        for opt_level in [OptLevel::O0, OptLevel::O2] {
            let errors = EvmCompile::new(parse(&source(target, sig_hash)))
                .with_opt_level(opt_level)
                .compile()
                .expect_err("TXPARAM(0x08) is removed on master targets");
            let [ObjectCompileError::UnsupportedTarget { message, .. }] = errors.as_slice() else {
                panic!("{target}: unexpected errors {errors:?}");
            };
            assert!(message.contains("0x08"), "{target}: {message}");
        }
        // EIP-8250 renumbered selectors 0x0C..=0x0F are not rejected.
        for sel in [0x0c, 0x0d, 0x0e, 0x0f] {
            let body = format!("v0.i256 = evm_tx_param {sel}.i256;\n    evm_stop;");
            let artifacts = EvmCompile::new(parse(&source(target, &body)))
                .compile()
                .expect("selector 0x0c..=0x0f should be accepted");
            let (_, runtime) = artifacts[0].sections.first().expect("runtime section");
            assert!(runtime.bytes.contains(&0xb0), "missing TXPARAM");
        }
    }
    for target in ["bogota", "bogota+12930", "bogota+12930+12931+12932"] {
        let artifacts = EvmCompile::new(parse(&source(target, sig_hash)))
            .compile()
            .expect("legacy targets retain TXPARAM(0x08)");
        let (_, runtime) = artifacts[0].sections.first().expect("runtime section");
        assert!(runtime.bytes.contains(&0xb0), "missing TXPARAM");
    }
}

#[test]
fn master_targets_require_variable_claims_and_allow_initcode_set_self_delegate() {
    let mem_claim = "evm_mstore8 0.i256 32.i256;
    v0.i256 = evm_has_claim_mem 1.i256 0.i256 66.i256;
    evm_stop;";
    let word_claim = "v0.i256 = evm_has_claim 1.i256 2.i256 3.i256;\n    evm_stop;";
    for target in [
        "bogota@70b153fe",
        "bogota@latest",
        "bogota@70b153fe+12932",
        "bogota@70b153fe+12907",
        "bogota@c3fefb29",
    ] {
        for opt_level in [OptLevel::O0, OptLevel::O2] {
            let artifacts = EvmCompile::new(parse(&source(target, mem_claim)))
                .with_opt_level(opt_level)
                .compile()
                .expect("master targets enable variable-length HASCLAIM");
            let (_, runtime) = artifacts[0].sections.first().expect("runtime section");
            assert!(runtime.bytes.contains(&0xb4), "missing HASCLAIM");

            let errors = EvmCompile::new(parse(&source(target, word_claim)))
                .with_opt_level(opt_level)
                .compile()
                .expect_err("word-based HASCLAIM is rejected on variable-claim targets");
            let [ObjectCompileError::UnsupportedTarget { message, .. }] = errors.as_slice() else {
                panic!("{target}: unexpected errors {errors:?}");
            };
            assert!(
                message.contains("word-based HASCLAIM"),
                "{target}: {message}"
            );
        }
    }

    // S01: SETSELFDELEGATE is allowed in creation/init sections.
    let init_src = r#"
target = "evm-ethereum-bogota@70b153fe"

func public %init() {
block0:
    evm_set_self_delegate 1.i256;
}

object @Contract {
    section init {
        entry %init;
    }
}
"#;
    let artifacts = EvmCompile::new(parse(init_src))
        .with_opt_level(OptLevel::O2)
        .compile()
        .expect("SETSELFDELEGATE is allowed in initcode");
    let (_, init) = artifacts[0].sections.first().expect("init section");
    assert!(init.bytes.contains(&0xa7), "missing SETSELFDELEGATE");
}

#[test]
fn bit_scan_folds_on_osaka_and_later() {
    let fixture = include_str!("../test_files/evm/msb_search.sntn");
    for (fork, expected) in [
        (EvmVersion::Cancun, false),
        (EvmVersion::Osaka, true),
        (EvmVersion::Amsterdam, true),
        (EvmVersion::Bogota, true),
    ] {
        let source = fixture.replace("evm-ethereum-osaka", &format!("evm-ethereum-{fork}"));
        let mut module = parse(&source);
        Pipeline::speed().run(&mut module);
        let has_clz = module.funcs().into_iter().any(|func| {
            module.func_store.view(func, |function| {
                function.layout.iter_all_insts().any(|inst| {
                    function
                        .dfg
                        .downcast::<&sonatina_ir::inst::logic::Clz>(inst)
                        .is_some()
                })
            })
        });
        assert_eq!(has_clz, expected, "whether the MSB search folds on {fork}");
    }
}
