# /// script
# dependencies = ["psutil>=6"]
# ///
"""Time fresh Metal seeds in alternating order and check the decoded media."""

import argparse
import json
import math
import os
import plistlib
import re
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil

PROMPTS = {
    "image": "A small bright red wooden boat is tied to a weathered oak jetty on a quiet river by a stone bridge. The bow bears the neatly painted word ALBA in white. The soft early morning sun lights the ropes and the rippling reflections of the arches. A realistic colour photograph, detailed wood grain, calm composition.",
    "video": "A small bright red wooden boat drifts down a calm river under a stone bridge. The camera slowly tracks the boat from the bank. Sunlight glitters on the ripples. Only splashing water and birds chirping are audible.",
}


def hashes(path: Path) -> list[str]:
    streams = (
        ["-map", "0:v:0", "-pix_fmt", "rgb24"]
        if path.suffix == ".png"
        else ["-map", "0:v:0", "-map", "0:a:0", "-c:a", "pcm_f32le"]
    )
    result = [
        line
        for line in subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                path,
                *streams,
                "-c:v",
                "rawvideo",
                "-threads",
                "1",
                "-f",
                "streamhash",
                "-hash",
                "sha256",
                "-",
            ],
            text=True,
        ).splitlines()
        if line and not line.startswith("#")
    ]
    if len(result) != (1 if path.suffix == ".png" else 2):
        raise ValueError(f"missing output stream in {path}")
    return result


def swap_bytes() -> int:
    if sys.platform == "darwin":
        lines = subprocess.check_output(["vm_stat"], text=True).splitlines()
        pages = [
            int(line.split()[1].rstrip("."))
            for line in lines
            if line.startswith(("Swapins:", "Swapouts:"))
        ]
        if len(pages) != 2:
            raise RuntimeError("missing vm_stat swap counters")
        return sum(pages) * os.sysconf("SC_PAGE_SIZE")
    stats = psutil.swap_memory()
    return stats.sin + stats.sout


GpuClients = dict[tuple[int, int], int]


def gpu_clients() -> GpuClients | None:
    """Accumulated Metal time in nanoseconds per live Apple GPU client."""
    if sys.platform != "darwin":
        return None
    records = plistlib.loads(
        subprocess.check_output(["ioreg", "-a", "-r", "-c", "AGXDeviceUserClient"])
    )
    clients: GpuClients = {}
    for record in records:
        owner = re.match(r"pid (\d+),", record.get("IOUserClientCreator", ""))
        if not owner:
            continue
        counters = [
            usage["accumulatedGPUTime"]
            for usage in record.get("AppUsage", [])
            if "accumulatedGPUTime" in usage
        ]
        if counters:
            clients[int(owner[1]), record["IORegistryEntryID"]] = sum(counters)
    return clients or None


def other_gpu_time(before: GpuClients, after: GpuClients, pid: int) -> float:
    return (
        sum(
            max(0, value - before.get(key, 0))
            for key, value in after.items()
            if key[0] != pid
        )
        / 1e9
    )


class GpuMeter:
    def __init__(self) -> None:
        self.previous = gpu_clients()
        self.seconds: float | None = 0.0 if self.previous is not None else None

    def sample(self, pid: int) -> None:
        if self.previous is None or self.seconds is None:
            return
        current = gpu_clients()
        if current is None:
            self.seconds = None
        else:
            self.seconds += other_gpu_time(self.previous, current, pid)
        self.previous = current


@dataclass
class Load:
    seconds: float
    cpu_seconds: float
    total_seconds: float
    busy_seconds: float
    swap_mib: float
    overlap: bool
    other_gpu_seconds: float | None = None

    @property
    def other_cpu(self) -> float:
        if self.total_seconds <= 0:
            raise ValueError("missing host CPU time")
        return 100 * max(0.0, self.busy_seconds - self.cpu_seconds) / self.total_seconds


def competing_run(pid: int | None = None) -> bool:
    return any(
        proc.pid != pid and re.search(r"(^|[-_])mmh3($|[-_])", proc.info["name"] or "")
        for proc in psutil.process_iter(["name"])
    )


def wait_for_slot(timeout: float, max_cpu: float, max_gpu: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        previous = gpu_clients()
        start = time.monotonic()
        if psutil.cpu_percent(interval=1) > max_cpu or competing_run():
            continue
        current = gpu_clients()
        if previous is None or current is None:
            return
        if 100 * other_gpu_time(previous, current, -1) <= max_gpu * (
            time.monotonic() - start
        ):
            return
    raise TimeoutError("no idle slot before --idle-wait expired")


def run(directory: Path, arguments: list[str], label: str) -> Load:
    with (directory / f"{label}.log").open("x") as log:
        gpu = GpuMeter()
        swap = swap_bytes()
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        before = psutil.cpu_times()
        start = time.monotonic()
        with subprocess.Popen(
            arguments, stdout=log, stderr=subprocess.STDOUT
        ) as process:
            overlap = False
            while process.poll() is None:
                overlap = overlap or competing_run(process.pid)
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    gpu.sample(process.pid)
            elapsed = time.monotonic() - start
            after = psutil.cpu_times()
            used = resource.getrusage(resource.RUSAGE_CHILDREN)
            if process.returncode:
                raise RuntimeError(f"{label} failed in {directory}")
            gpu.sample(process.pid)
    total = sum(after) - sum(before)
    cpu = used.ru_utime + used.ru_stime - children.ru_utime - children.ru_stime
    return Load(
        elapsed,
        cpu,
        total,
        total - (after.idle - before.idle),
        (swap_bytes() - swap) / 2**20,
        overlap,
        gpu.seconds,
    )


def conditions(
    loads: list[Load],
    max_other_cpu: float,
    max_swap_mib: float,
    max_cpu_gap: float,
    max_other_gpu: float = 10.0,
) -> tuple[str, list[str]]:
    reasons = []
    if any(sample.overlap for sample in loads):
        reasons.append("concurrent mmh3")
    if any(sample.swap_mib > max_swap_mib for sample in loads):
        reasons.append("swapping")
    if any(
        sample.other_gpu_seconds is not None
        and 100 * sample.other_gpu_seconds > max_other_gpu * sample.seconds
        for sample in loads
    ):
        reasons.append("other GPU work")
    cpu = [load.other_cpu for load in loads]
    if max(cpu) - min(cpu) > max_cpu_gap:
        reasons.append("uneven CPU load")
    level = "busy" if max(cpu) > max_other_cpu else "quiet"
    return level, reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=tuple(PROMPTS))
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--prompt")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--sizes", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--native-mp4",
        action="store_true",
        help="time VideoToolbox instead of raw video. Keyframes can vary even between baseline runs",
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="also run candidate seeds in separate processes",
    )
    parser.add_argument(
        "--max-other-gpu",
        type=float,
        default=10.0,
        help="maximum other GPU client time as a percentage of wall time where available",
    )
    parser.add_argument(
        "--max-other-cpu",
        type=float,
        default=50.0,
        help="highest other CPU percentage for quiet rounds",
    )
    parser.add_argument(
        "--idle-wait",
        type=int,
        default=0,
        metavar="SECONDS",
        help="wait up to SECONDS for no other mmh3 and CPU and GPU loads within limits",
    )
    parser.add_argument(
        "--max-cpu-gap",
        type=float,
        default=10.0,
        help="percentage points within one round",
    )
    parser.add_argument(
        "--max-swap-mib",
        type=float,
        default=64.0,
        help="swap reads plus writes per invocation",
    )
    args = parser.parse_args()
    if args.native_mp4 and args.kind != "video":
        parser.error("--native-mp4 needs video")
    if not (
        0 <= args.max_other_cpu <= 100
        and 0 <= args.max_other_gpu <= 100
        and 0 <= args.max_cpu_gap <= 100
        and 0 <= args.max_swap_mib < math.inf
    ):
        parser.error("use percentages in 0..100 and non-negative swap MiB")
    if args.idle_wait < 0:
        parser.error("--idle-wait must be non-negative")
    if args.rounds < 1 or min(args.sizes) < 1:
        parser.error("choose positive sizes and rounds")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.seeds)) != len(
        args.seeds
    ):
        parser.error("use each seed and batch size once")
    if any(seed < 0 or seed >= 2**64 for seed in args.seeds):
        parser.error("seeds must fit in a u64")
    output = []
    if args.kind == "image":
        flags = ["image", "--width", "2048", "--height", "2048"]
        extension = ".png"
    else:
        flags = [
            "generate",
            "--width",
            "640",
            "--height",
            "384",
            "--frames",
            "73",
            "--steps",
            "2",
            "--schedule",
            "pih3",
            "--attention",
            "sol",
            "--sparse-start",
            "0",
            "--dwd",
            "minimax_h3_pih3_2step_dwd.safetensors",
        ]
        if args.native_mp4:
            extension = ".mp4"
        else:
            extension = ".nut"
            output = [
                "--ffmpeg",
                "-loglevel",
                "error",
                "-c:v",
                "rawvideo",
                "-threads",
                "1",
                "-c:a",
                "pcm_f32le",
            ]
    flags += [
        "--prompt",
        args.prompt or PROMPTS[args.kind],
        "--models",
        str(args.models),
    ]
    root: Path = args.directory
    root.mkdir(parents=True)
    seeds = [str(seed) for seed in args.seeds]
    order = [0, *([-1] if args.single else []), *args.sizes]
    with (root / "settings.json").open("x") as stream:
        json.dump(vars(args), stream, default=str, indent=2)
    samples: dict[str, dict[int, list[float]]] = {
        level: {size: [] for size in order} for level in ["quiet", "busy"]
    }
    reference: dict[str, list[str]] = {}
    for trial in range(args.rounds):
        window: dict[int, float] = {}
        all_loads: list[Load] = []
        for size in order:
            directory = root / f"round-{trial}-size-{size}"
            directory.mkdir()
            loads = []
            binary = args.baseline if size == 0 else args.candidate
            for label in seeds if size <= 0 else ["batch"]:
                params = (
                    ["--seed", label]
                    if size <= 0
                    else ["--seeds", ",".join(seeds), "--batch-size", str(size)]
                )
                name = (label if size <= 0 else "{seed}") + extension
                if args.idle_wait:
                    wait_for_slot(
                        args.idle_wait, args.max_other_cpu, args.max_other_gpu
                    )
                loads.append(
                    run(
                        directory,
                        [
                            str(binary.resolve()),
                            *flags,
                            *params,
                            "--out",
                            str(directory / name),
                            *output,
                        ],
                        label,
                    )
                )
            elapsed = sum(load.seconds for load in loads)
            window[size] = elapsed
            all_loads.extend(loads)
            other_cpu = sum(load.seconds * load.other_cpu for load in loads) / elapsed
            swap_mib = sum(load.swap_mib for load in loads)
            outputs = {seed: hashes(directory / (seed + extension)) for seed in seeds}
            if not reference:
                reference = outputs
            row = {
                "trial": trial,
                "size": size,
                "seconds": elapsed,
                "overlap": any(load.overlap for load in loads),
                "other_cpu_percent": other_cpu,
                "swap_mib": swap_mib,
                "other_gpu_percent": (
                    100 * sum(load.other_gpu_seconds or 0 for load in loads) / elapsed
                    if all(load.other_gpu_seconds is not None for load in loads)
                    else None
                ),
                "invocations": [asdict(load) for load in loads],
                "seeds": seeds,
                "hashes": outputs,
                "equal": outputs == reference,
            }
            with (root / "results.jsonl").open("a") as stream:
                print(json.dumps(row), file=stream)
            print(
                trial,
                size,
                f"{elapsed:.3f}s",
                f"other CPU {other_cpu:.1f}% swap {swap_mib:.1f} MiB",
                flush=True,
            )
            if outputs != reference:
                raise RuntimeError(f"different decoded output in {directory}")
        level, reasons = conditions(
            all_loads,
            args.max_other_cpu,
            args.max_swap_mib,
            args.max_cpu_gap,
            args.max_other_gpu,
        )
        with (root / "rounds.jsonl").open("a") as stream:
            print(
                json.dumps({"trial": trial, "load": level, "excluded": reasons}),
                file=stream,
            )
        if reasons:
            print("Excluded round", trial, ", ".join(reasons), flush=True)
        else:
            for size, elapsed in window.items():
                samples[level][size].append(elapsed)
        order.reverse()
    for level, group in samples.items():
        for size, seconds in group.items():
            if seconds:
                latency = statistics.median(seconds)
                paired = statistics.median(
                    base / test for base, test in zip(group[0], seconds, strict=True)
                )
                print(
                    f"size {size}   {len(seconds)} {level} rounds   {latency:.3f}s total   {paired:.3f}x"
                )
    if not any(group[0] for group in samples.values()):
        raise RuntimeError("no matched rounds, see rounds.jsonl")


if __name__ == "__main__":
    main()
