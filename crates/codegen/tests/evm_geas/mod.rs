use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::OnceLock,
};

use sonatina_codegen::object::ObjectArtifact;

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
            let mut output = assemble(geas, &source, "-stackcheck");
            let diagnostics = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "{case}: geas failed\n{diagnostics}\n{source}",
            );
            let stack_check = if diagnostics.is_empty() {
                "stack checker clean"
            } else {
                println!(
                    "geas stack warning: {case}: {} ({} diagnostics)",
                    diagnostics.lines().next().unwrap(),
                    diagnostics.lines().count()
                );
                let unchecked = assemble(geas, &source, "-no-stackcheck");
                assert!(
                    unchecked.status.success() && unchecked.stderr.is_empty(),
                    "{case}: geas diagnostics with stack checking disabled\n{}\n{source}",
                    String::from_utf8_lossy(&unchecked.stderr)
                );
                assert_eq!(
                    output.stdout, unchecked.stdout,
                    "{case}: stack checking changed bytes"
                );
                output = unchecked;
                "stack checker warned"
            };
            assert!(
                output.stdout == section.bytes,
                "{case}: geas produced {} instead of {}\n{source}",
                hex::encode(output.stdout),
                hex::encode(&section.bytes)
            );
            println!(
                "geas round trip passed: {case} ({} bytes, {stack_check})",
                section.bytes.len()
            );
        }
    }
}

fn assemble(geas: &Path, source: &str, stackcheck: &str) -> Output {
    let mut child = Command::new(geas)
        .args(["-a", "-bin", stackcheck, "-"])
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
    child.wait_with_output().expect("wait for geas")
}
