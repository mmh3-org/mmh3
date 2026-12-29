use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=blood/package.blood");
    println!("cargo:rerun-if-changed=blood/lib.blood");
    println!("cargo:rerun-if-changed=blood/metal.blood");
    println!("cargo:rerun-if-env-changed=BLOOD_CC");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new("blood")
        .current_dir("blood")
        .args([
            "build",
            "h3probe",
            "--emit",
            "staticlib",
            "--release",
            "--emit-header",
        ])
        .arg(out.join("h3.h"))
        .arg("-o")
        .arg(out.join("libh3.a"))
        .status()
        .expect("install Blood 0.0.25 in the build environment");
    assert!(status.success(), "Blood static library build failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=h3");
}
