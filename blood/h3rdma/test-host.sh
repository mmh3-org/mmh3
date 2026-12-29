#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
work="$PWD/../../target/tenx/rdma-work"
export BLOOD_TOOLCHAIN=local BLOOD_JOBS=1
blood="${BLOOD:-$PWD/../../target/tenx/blood/blood}"
for mode in unavailable fixture; do
    dir="$work/$mode"
    mkdir -p "$dir/src" "$dir/tests"
    cp src/*.blood "$dir/src/"
    cp tests/"$mode".blood.in "$dir/src/check.blood"
    cp tests/fixture.c "$dir/tests/"
    sed '/linux: Link/d;s/macos: Link/common: Link/' package.blood > "$dir/package.blood"
    {
        if [ "$mode" = fixture ]; then echo '#define H3RDMA_TEST'; fi
        cat bridge.c
    } > "$dir/bridge.c"
    (cd "$dir" && "$blood" --db "$work/$mode-db" test)
done
