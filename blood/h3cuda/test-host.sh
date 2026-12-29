#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
work="$PWD/../../target/tenx/cuda-work"
mkdir -p "$work/host/src"
cp src/*.blood "$work/host/src/"
cp tests/host.blood.in "$work/host/src/host.blood"
cp tests/host.c "$work/host/"
sed 's/linux: Link.*/common: Link { c_sources: ["host.c"] }/' package.blood > "$work/host/package.blood"
cd "$work/host"
BLOOD_JOBS=1 "${BLOOD:-blood}" --db "$work/host-db" test "$@"
