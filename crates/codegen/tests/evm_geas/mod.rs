use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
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
