use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=../../blood/workspace.blood");
    println!("cargo:rerun-if-changed=blood/package.blood");
    println!("cargo:rerun-if-changed=blood/lib.blood");
    println!("cargo:rerun-if-changed=blood/metal.blood");
    println!("cargo:rerun-if-env-changed=BLOOD_CC");
    println!("cargo:rerun-if-env-changed=BLOOD");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new(env::var_os("BLOOD").unwrap_or_else(|| "blood".into()))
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
        .expect("set BLOOD to the compiler's absolute path or put blood on PATH");
    assert!(status.success(), "Blood static library build failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=h3");
}
