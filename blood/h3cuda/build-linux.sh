#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -s) == Linux ]] || { echo "Linux CUDA toolchain required" >&2; exit 1; }
python3 abi.py
cuda=${CUDA_HOME:-/usr/local/cuda}
out="$PWD/../../target/tenx/cuda-work/linux"
mkdir -p "$out"
flags=(-c -O3 -std=c++17 -lineinfo -Xcompiler -fPIC)
IFS=, read -r -a targets <<< "${MMH3_CUDA_ARCH:-sm_120f,sm_89}"
for arch in "${targets[@]}"; do
    arch=${arch//[[:space:]]/}
    [[ $arch =~ ^sm_[0-9]+[af]?$ ]] || { echo "Invalid architecture $arch" >&2; exit 1; }
    flags+=("-gencode=arch=compute_${arch#sm_},code=$arch")
done
objects=()
for source in ../../crates/mmh3-cuda/kernels/*.cu; do
    name=${source##*/}
    object="$out/${name%.cu}.o"
    "$cuda/bin/nvcc" "${flags[@]}" --threads 0 -o "$object" "$source"
    objects+=("$object")
done
archive="$out/libmmh3_cuda_kernels.a"
ar crs "$archive.new" "${objects[@]}"
mv "$archive.new" "$archive"
"${CXX:-c++}" -shared -Wl,-z,defs -o "$out/libmmh3_cuda_kernels.so" "${objects[@]}" \
    -L"$cuda/lib64" -lcudart_static -lcublasLt -ldl -lrt -lpthread
echo "Built CUDA kernels in $out"
