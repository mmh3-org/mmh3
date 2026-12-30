use std::{env, fs, path::PathBuf};

#[path = "src/tokenizer/compile.rs"]
mod compile;
#[path = "src/tokenizer/merges.rs"]
mod merges;

fn main() {
    println!("cargo:rerun-if-changed=src/tokenizer/merges.txt");
    println!("cargo:rerun-if-changed=src/tokenizer/merges.rs");
    println!("cargo:rerun-if-changed=src/tokenizer/compile.rs");
    println!("cargo:rustc-check-cfg=cfg(mmh3_core_embedded_merges)");
    println!("cargo:rustc-cfg=mmh3_core_embedded_merges");
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let source = manifest.join("src/tokenizer/merges.txt");
    let text = fs::read_to_string(&source).expect("read merges.txt");
    let table = compile::compile_merges(&text)
        .unwrap_or_else(|error| panic!("{}: {error}", source.display()));
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is set"));
    fs::write(out.join("qwen3_merges.bin"), table).expect("write the merge table");
}
