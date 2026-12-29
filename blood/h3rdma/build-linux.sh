#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ "$(uname -s)" != Linux ]; then
    echo "The Linux bridge needs a Linux host. macOS uses the built-in unavailable backend." >&2
    exit 1
fi
out="$PWD/../../target/tenx/rdma-work/lib"
mkdir -p "$out"
cc="${CC:-cc}"
flags=(-std=c11 -D_POSIX_C_SOURCE=200809L -O2 -fPIC -shared -Wl,-z,defs)
case "${1:-}" in
    --verbs) flags+=(-DH3RDMA_VERBS -libverbs) ;;
    --unavailable) ;;
    *) echo "Usage: bash build-linux.sh --verbs|--unavailable" >&2; exit 2 ;;
esac
"$cc" bridge.c "${flags[@]}" -o "$out/libh3rdma.so"
