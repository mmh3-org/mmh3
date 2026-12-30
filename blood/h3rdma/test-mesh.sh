#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export BLOOD_TOOLCHAIN=local BLOOD_JOBS=1 BLOOD_NO_VERDICT_CACHE=1
blood="${BLOOD:-blood}"
case "$blood" in */*) blood="$(cd "$(dirname "$blood")" && pwd)/$(basename "$blood")" ;; esac
work="$(mktemp -d "${TMPDIR:-/tmp}/h3-rank-test.XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
cp -R workspace.blood package.blood package.lock engine h3* "$work/"
sed '/linux: Link/d;s/macos: Link/common: Link/' h3rdma/package.blood > "$work/h3rdma/package.blood"
{
    echo '#define H3RDMA_TEST'
    cat h3rdma/bridge.c
} > "$work/h3rdma/bridge.c"
cp h3rdma/tests/mesh.blood.in "$work/h3/src/mesh_fixture.blood"
(cd "$work" && "$blood" --db "$work/db" test h3 -k 'RDMA mesh' --timeout 45)
cp h3rdma/tests/canvas.blood.in "$work/h3net/src/canvas_fixture.blood"
(cd "$work" && "$blood" --db "$work/db" test h3net -k 'RDMA canvas' --timeout 45)
