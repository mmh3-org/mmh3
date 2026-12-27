"""Load accounting, paired order and media checks without the model checkpoints."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from tools import benchmark_seeds as b


class Bench(unittest.TestCase):
    def test_levels(self):
        for level, rows, expected in [
            ("quiet", [26, 36], []),
            ("quiet", [12, 31], ["uneven CPU load"]),
            ("busy", [76, 80], []),
            ("busy", [17, 80], ["uneven CPU load"]),
        ]:
            loads = [b.Load(2, 2, 100, a + 2, 0, False) for a in rows]
            self.assertEqual(b.conditions(loads, 50, 64, 10), (level, expected))
        load = b.Load(1, 10, 100, 6, 64.01, True)
        self.assertEqual(load.other_cpu, 0)
        self.assertEqual(
            b.conditions([load], 50, 64, 10)[1], ["concurrent mmh3", "swapping"]
        )

    def test_gpu_meter(self):
        with patch.object(
            b,
            "gpu_clients",
            side_effect=[
                {(1, 1): 1, (2, 2): 125000000},
                {(1, 1): 5000, (2, 2): 250000000},
                {(3, 3): 250000000, (2, 2): 125000000},
                None,
            ],
        ):
            g = b.GpuMeter()
            g.sample(1)
            self.assertEqual(g.seconds, 0.125)
            g.sample(1)
            self.assertEqual(g.seconds, 0.375)
            g.sample(1)
            self.assertIsNone(g.seconds)
        high = b.Load(1, 0, 1, 0, 0, False, 0.2)
        self.assertEqual(b.conditions([high], 50, 64, 10)[1], ["other GPU work"])
        self.assertFalse(b.conditions([high], 50, 64, 10, 20)[1])

    def test_clients(self):
        cases = [
            {
                "IOUserClientCreator": "pid 12, process",
                "AppUsage": [{"accumulatedGPUTime": 12}, {"accumulatedGPUTime": 31}],
                "IORegistryEntryID": 400,
            },
            {
                "IOUserClientCreator": "pid 13, name",
                "AppUsage": [],
                "IORegistryEntryID": 111,
            },
        ]
        with (
            patch.object(b.sys, "platform", "darwin"),
            patch.object(
                b.subprocess, "check_output", return_value=b.plistlib.dumps(cases)
            ),
        ):
            self.assertEqual(b.gpu_clients(), {(12, 400): 43})

    def test_gpu_idle(self):
        with (
            patch.object(b.psutil, "cpu_percent", return_value=20),
            patch.object(b, "competing_run", return_value=False),
            patch.object(
                b,
                "gpu_clients",
                side_effect=[
                    {(1, 1): 0},
                    {(1, 1): 1000000000},
                    {(1, 1): 2000000000},
                    {(1, 1): 2000000000},
                ],
            ) as g,
        ):
            b.wait_for_slot(5, 50)
            self.assertEqual(g.call_count, 4)

    def test_names(self):
        for name, expected in [
            ("mmh3", 1),
            ("mmh3-batch", 1),
            ("current-mmh3-batch", 1),
            ("mmh3_test", 1),
            ("speed", 0),
            ("ammh3", 0),
            (None, 0),
        ]:
            with patch.object(
                b.psutil, "process_iter", return_value=[NS(pid=42, info={"name": name})]
            ):
                self.assertEqual(b.competing_run(32), bool(expected))
                self.assertFalse(b.competing_run(42))

    def test_idle(self):
        with (
            patch.object(b, "gpu_clients", return_value=None),
            patch.object(b.psutil, "cpu_percent", side_effect=[52.0, 20.0, 20.0]),
            patch.object(b, "competing_run", side_effect=[True, False]) as run,
        ):
            b.wait_for_slot(10, 50.0)
            self.assertEqual(run.call_count, 2)
        self.assertRaises(TimeoutError, b.wait_for_slot, 0, 50.0)

    def test_rounds(self):
        seen = []

        def write(directory, args, label):
            seen.append((directory.name, label))
            out = Path(args[args.index("--out") + 1])
            if label == "batch":
                seeds = args[args.index("--seeds") + 1].split(",")
                self.assertEqual(seeds, ["1", "2"])
            else:
                seeds = [args[args.index("--seed") + 1]]
            for seed in seeds:
                Path(str(out).replace("{seed}", seed)).write_text(seed)
            return b.Load(len(seeds) * 2, 1, 100, 40, 0, False)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "seeds"
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "benchmark_seeds",
                        "image",
                        "baseline",
                        "candidate",
                        str(out),
                        "--single",
                        "--rounds",
                        "2",
                        "--seeds",
                        "1",
                        "2",
                    ],
                ),
                patch.object(b, "run", write),
                patch.object(b, "hashes", lambda path: [path.read_text()]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                b.main()
            results = [
                json.loads(line)
                for line in (out / "results.jsonl").read_text().splitlines()
            ]
            self.assertEqual([r["size"] for r in results], [0, -1, 1, 2, 2, 1, -1, 0])
            self.assertEqual(len(seen), 12)
            self.assertTrue(all(r["equal"] for r in results))
            self.assertEqual({r["seconds"] for r in results}, {4})

    def test_hashes_ignores_streamhash_v2_headers(self):
        v1_video = "0,v,SHA256=aaaa\n1,a,SHA256=bbbb\n"
        v2_video = (
            "#format: stream checksums\n"
            "#version: 2\n"
            "#hash: SHA256\n"
            "#stream#, size, hash\n"
            "0,    1024, aaaa\n"
            "1,     512, bbbb\n"
        )
        v2_image = "#format: stream checksums\n#version: 2\n0, 4096, cccc\n"
        with patch.object(b.subprocess, "check_output", return_value=v1_video):
            self.assertEqual(
                b.hashes(Path("clip.nut")), ["0,v,SHA256=aaaa", "1,a,SHA256=bbbb"]
            )
        with patch.object(b.subprocess, "check_output", return_value=v2_video):
            self.assertEqual(
                b.hashes(Path("clip.nut")), ["0,    1024, aaaa", "1,     512, bbbb"]
            )
        with patch.object(b.subprocess, "check_output", return_value=v2_image):
            self.assertEqual(b.hashes(Path("frame.png")), ["0, 4096, cccc"])

    def test_run_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            success = b.run(Path(tmp), [sys.executable, "-c", 'print("ok")'], "passed")
            self.assertGreater(success.seconds, 0)
            self.assertEqual((Path(tmp) / "passed.log").read_text().strip(), "ok")
            self.assertRaises(
                RuntimeError,
                b.run,
                Path(tmp),
                [sys.executable, "-c", "raise SystemExit(3)"],
                "failed",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
