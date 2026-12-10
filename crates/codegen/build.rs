use std::{path::Path, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=./test_files");
    stamp_git_commit();
}

/// Passes the commit this crate is built from to the compiler as
/// `SONATINA_GIT_COMMIT`, when the sources are a git checkout. The geas
/// output names it so that a listing can be traced to the build that wrote it.
fn stamp_git_commit() {
    let git = |args: &[&str]| -> Option<String> {
        let output = Command::new("git").args(args).output().ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8(output.stdout).ok()?;
        let text = text.trim();
        (!text.is_empty()).then(|| text.to_string())
    };

    let Some(commit) = git(&["rev-parse", "--short=10", "HEAD"]) else {
        return;
    };
    println!("cargo:rustc-env=SONATINA_GIT_COMMIT={commit}");

    // Rebuild when the checked-out commit changes.
    for name in ["HEAD", "logs/HEAD"] {
        if let Some(path) = git(&["rev-parse", "--git-path", name])
            && Path::new(&path).exists()
        {
            println!("cargo:rerun-if-changed={path}");
        }
    }
}
