import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from toolbox import bench
from toolbox.util import REPO_ROOT

FIX = Path(__file__).resolve().parent / "data" / "phase0"


def copy_fixture(drop_json=True):
    d = Path(tempfile.mkdtemp(prefix="tbx-phase0-")) / "results"
    shutil.copytree(FIX, d)
    if drop_json:
        for p in d.glob("*.json"):
            p.unlink()
    return d


class BenchTable(unittest.TestCase):
    """tbx bench table on a real phase0 results folder (formats from a hardware run)."""

    def rows_by(self, rows):
        return {(r["label"], r["prompt"]): r for r in rows}

    def check_reference(self, rows):
        r = self.rows_by(rows)
        self.assertEqual(len(rows), 9)
        def near(label, prompt, pp=None, tg=None, tpr=None):
            row = r[(label, prompt)]
            if pp is not None:
                self.assertAlmostEqual(float(row["pp_tok_s"]), pp, places=1)
            if tg is not None:
                self.assertAlmostEqual(float(row["tg_tok_s"]), tg, places=1)
            if tpr is not None:
                self.assertAlmostEqual(float(row["tokens_per_round"]), tpr, places=2)
        near("citron-python-256k-ordinary", "python (65024)", pp=3683.9, tg=177.2)
        near("citron-python-256k-dflash", "python (65024)", pp=3797.5, tg=291.2, tpr=3.92)
        near("citron-llama-python-64k", "python (65024)", pp=1562.9, tg=86.3)
        near("llamabench-iq4xs-1card", "pp512", pp=2391.4)
        near("llamabench-iq4xs-1card", "pp4096", pp=2909.0)
        near("llamabench-iq4xs-1card", "tg128", tg=96.3)
        near("llamabench-q4kxl-2card-layer", "pp512", pp=2151.1)
        near("llamabench-q4kxl-2card-layer", "pp4096", pp=2854.7)
        near("llamabench-q4kxl-2card-layer", "tg128", tg=64.0)
        self.assertEqual(r[("llamabench-q4kxl-2card-layer", "tg128")]["gpus"], "2 (layer split)")
        self.assertEqual(r[("citron-python-256k-dflash", "python (65024)")]["backend"], "citron dflash")
        self.assertAlmostEqual(float(r[("citron-python-256k-ordinary", "python (65024)")]["peak_vram_gib"]), 18.181, places=3)
        # llama steps have no VRAM line: peak from vram.csv over the step's window in run.log (both cards summed)
        self.assertAlmostEqual(float(r[("llamabench-q4kxl-2card-layer", "pp512")]["peak_vram_gib"]), 23.26, places=2)

    def test_parses_step_outputs_of_older_runs(self):
        self.check_reference(bench.collect_rows(str(copy_fixture())))

    def test_summarize_writes_one_json_per_step_and_table_reads_them(self):
        d = copy_fixture()
        written = bench.summarize(str(d))
        self.assertEqual(sorted(p.name for p in written), [
            "citron-llama-python-64k.json", "citron-python-256k-dflash.json", "citron-python-256k-ordinary.json",
            "llamabench-iq4xs-1card.json", "llamabench-q4kxl-2card-layer.json"])
        rows = json.loads((d / "citron-python-256k-dflash.json").read_text())
        self.assertIsInstance(rows, list)
        for k in ("label", "backend", "gpus", "quant", "ctx", "prompt", "pp_tok_s", "tg_tok_s", "tokens_per_round",
                  "peak_vram_gib"):
            self.assertIn(k, rows[0])
        for p in d.glob("*.out"):   # the JSON alone is enough
            p.unlink()
        self.check_reference(bench.collect_rows(str(d)))

    def run_cli(self, *args):
        return subprocess.run([str(REPO_ROOT / "tbx"), "bench", *args], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=60)

    def test_cli_table_renders_rows(self):
        r = self.run_cli("table", str(copy_fixture()))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("| citron-python-256k-dflash |", r.stdout)
        self.assertIn("3.92", r.stdout)

    def test_cli_table_warns_and_fails_on_zero_rows(self):
        d = Path(tempfile.mkdtemp(prefix="tbx-empty-"))
        (d / "run.log").write_text("nothing\n")
        r = self.run_cli("table", str(d))
        self.assertEqual(r.returncode, 1)
        self.assertIn("warning: tbx bench table: no benchmark rows", r.stderr)
        r = self.run_cli("table", str(d / "missing"))
        self.assertEqual(r.returncode, 2)

    def test_phase0_writes_summaries(self):
        src = (REPO_ROOT / "bench" / "phase0-run.sh").read_text()
        self.assertIn("python3 -m naviforge.bench summarize", src)
        self.assertLess(src.index("naviforge.bench summarize"), src.index("render: tbx bench table"))

    def test_module_summarize_writes_json(self):
        """phase0 runs 'python3 -m toolbox.bench summarize'; without a __main__ guard that exited 0, wrote nothing."""
        d = copy_fixture()
        try:
            r = subprocess.run([sys.executable, "-m", "toolbox.bench", "summarize", str(d)], cwd=REPO_ROOT,
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            names = sorted(p.name for p in d.glob("*.json"))
            self.assertEqual(names, sorted(p.stem + ".json" for p in FIX.glob("*.out")))
            self.assertEqual(len(names), 5)
            for p in d.glob("*.json"):
                rows = json.loads(p.read_text())
                self.assertTrue(rows and all(r["label"] == p.stem for r in rows), p.name)
        finally:
            shutil.rmtree(d.parent, ignore_errors=True)

    def test_module_unknown_command_is_an_error(self):
        r = subprocess.run([sys.executable, "-m", "toolbox.bench", "nosuchcmd"], cwd=REPO_ROOT,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)




class PeakJunctionTempTests(unittest.TestCase):
    def test_thermal_peak_out_and_samples(self):
        import json as _json
        from naviforge import thermal
        with tempfile.TemporaryDirectory() as td:
            sysfs = Path(td) / "sys"
            hw = sysfs / "class" / "drm" / "card0" / "device" / "hwmon" / "hwmon0"
            hw.mkdir(parents=True)
            (hw / "temp2_label").write_text("junction\n")
            (hw / "temp2_input").write_text("78500\n")
            peak_p = Path(td) / "peak.json"
            samp_p = Path(td) / "thermal.csv"
            reason = thermal.watch(str(sysfs), ["card0"], str(Path(td) / "stop"), str(Path(td) / "pid"),
                                   limit_c=100.0, sustain_s=5.0, interval=0.05, sleep=lambda _: None,
                                   max_checks=2, peak_out=str(peak_p), samples_out=str(samp_p))
            self.assertIsNone(reason)
            data = _json.loads(peak_p.read_text())
            self.assertEqual(data["peak_junction_c"], 78.5)
            self.assertEqual(data["cards"]["card0"], 78.5)
            self.assertIn("ts,card0", samp_p.read_text())

    def test_render_and_summarize_include_peak_temp_column_when_present(self):
        import json as _json
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "citron-python-64k-dflash.out").write_text(
                "prompt eval 65024 tokens in 17.651 s (3683.9 tokens/s)\n"
                "prompt 65024, first token 17.1 s (3683.9 tok/s), 256 emitted, 291.24 emitted tokens/s\n"
            )
            (d / "citron-python-64k-dflash.thermal.json").write_text(_json.dumps({"peak_junction_c": 84.3}))
            (d / "citron-english-256k-ordinary.out").write_text(
                "prompt eval 65024 tokens in 17.651 s (3683.9 tokens/s)\n"
                "decode 177.213 emitted tokens/s after first token\n"
            )
            written = bench.summarize(str(d))
            self.assertEqual(len(written), 2)
            j1 = _json.loads((d / "citron-python-64k-dflash.json").read_text())
            self.assertEqual(j1[0]["peak_junction_c"], 84.3)
            tbl = bench.table(str(d))
            self.assertIn("peak °C", tbl)
            self.assertIn("| 84.3 |", tbl)
            self.assertIn("| — |", tbl)


class MidnightRolloverTests(unittest.TestCase):
    """A run that crosses 00:00 UTC (23:59:46 UTC -> 00:02:53 UTC): run.log stamps are time-only, CSV stamps epoch."""

    STEPS = [  # (label, start HH:MM:SS, end HH:MM:SS, day offset start, day offset end, peak C, vram MiB sum)
        ("citron-python-256k-ordinary", "23:59:48", "00:00:12", 0, 1, 69.0, 17000),
        ("citron-python-256k-dflash", "00:00:12", "00:00:38", 1, 1, 75.0, 17500),
        ("citron-llama-python-64k", "00:00:38", "00:01:28", 1, 1, 85.0, 17600),
        ("llamabench-iq4xs-1card", "00:01:28", "00:01:52", 1, 1, 79.0, 19000),
        ("llamabench-q4kxl-2card-layer", "00:01:52", "00:02:28", 1, 1, 72.0, 23000),
    ]

    def setUp(self):
        import datetime as _dt
        self.dt = _dt
        self.t0 = _dt.datetime(2026, 12, 17, 23, 59, 46, tzinfo=_dt.timezone.utc).timestamp()
        self.d = Path(tempfile.mkdtemp(prefix="tbx-midnight-"))
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        for label in {s[0] for s in self.STEPS}:
            src = FIX / f"{label}.out"
            shutil.copy(src, self.d / src.name)

    def epoch(self, hms, day_off):
        h, m, s = (int(x) for x in hms.split(":"))
        base = self.dt.datetime(2026, 12, 17 + day_off, h, m, s, tzinfo=self.dt.timezone.utc)
        return base.timestamp()

    def write_run(self, full_dates=False):
        log = ["[23:59:46 UTC] results -> /lab/results/phase0-x"]
        for label, a, b, da, db, _, _ in self.STEPS:
            pa = ("2026-12-%02d " % (17 + da)) if full_dates else ""
            pb = ("2026-12-%02dT" % (17 + db)) if full_dates else ""
            log.append(f"[{pa}{a} UTC] >>> {label}")
            log.append(f"[{pb}{b}{'' if not full_dates else 'Z'}] <<< {label} rc=0")
        log.append("[00:02:53 UTC] done")
        (self.d / "run.log").write_text("\n".join(log) + "\n")
        therm = ["ts,card0,card1"]
        vram = ["t,card0,card1"]
        t = self.t0
        while t <= self.t0 + 190:
            temp, mem = 40.0, 1000
            for label, a, b, da, db, peak, mib in self.STEPS:
                if self.epoch(a, da) + 2 <= t <= self.epoch(b, db) - 2:   # clear of the +/-1 s window edges
                    temp, mem = peak, mib
            therm.append(f"{t:.2f},{temp:.2f},38.00")
            vram.append(f"{t:.2f},{mem * 2**20 // 2},{mem * 2**20 // 2}")
            t += 1.0
        (self.d / "thermal.csv").write_text("\n".join(therm) + "\n")
        (self.d / "vram.csv").write_text("\n".join(vram) + "\n")

    def test_temp_peaks_across_midnight_utc(self):
        self.write_run()
        peaks = bench._temp_peaks(self.d)
        self.assertEqual({k: round(v, 1) for k, v in peaks.items()}, {s[0]: s[5] for s in self.STEPS})

    def test_vram_peaks_across_midnight_utc(self):
        self.write_run()
        peaks = bench._vram_peaks(self.d)
        self.assertEqual(sorted(peaks), sorted(s[0] for s in self.STEPS))
        for s in self.STEPS:
            self.assertAlmostEqual(peaks[s[0]], s[6] * 2**20 / 2**30, places=3)

    def test_full_utc_timestamps_in_run_log(self):
        self.write_run(full_dates=True)
        self.assertEqual({k: round(v, 1) for k, v in bench._temp_peaks(self.d).items()},
                         {s[0]: s[5] for s in self.STEPS})
        self.assertEqual(len(bench._vram_peaks(self.d)), len(self.STEPS))

    def test_table_shows_peak_c_column_for_midnight_run(self):
        self.write_run()
        bench.summarize(str(self.d))
        tbl = bench.table(str(self.d))
        self.assertIn("peak °C", tbl)
        for s in self.STEPS:
            row = [ln for ln in tbl.splitlines() if ln.startswith(f"| {s[0]} |")]
            self.assertTrue(row, s[0])
            for ln in row:
                self.assertTrue(ln.rstrip().endswith(f"| {s[5]:.1f} |"), ln)

    def test_same_day_run_unchanged(self):
        peaks = bench._vram_peaks(FIX)
        self.assertAlmostEqual(peaks["llamabench-q4kxl-2card-layer"], 23.263, places=2)


class Phase0ArgForwardingTests(unittest.TestCase):
    """tbx bench phase0 passes every phase0-run.sh flag through (argparse used to reject --quick)."""

    def forwarded(self, *args):
        from unittest import mock
        seen = {}

        def fake_call(cmd, *a, **kw):
            seen["cmd"] = list(cmd)
            return 0
        with mock.patch.object(bench.subprocess, "call", fake_call):
            rc = bench.main(["phase0", *args])
        self.assertEqual(rc, 0)
        self.assertEqual(seen["cmd"][:2], ["bash", str(REPO_ROOT / "bench" / "phase0-run.sh")])
        return seen["cmd"][2:]

    def test_quick_and_dry_run_in_any_order(self):
        self.assertEqual(self.forwarded("--quick", "--dry-run"), ["--quick", "--dry-run"])
        self.assertEqual(self.forwarded("--dry-run", "--quick"), ["--dry-run", "--quick"])
        self.assertEqual(self.forwarded("--", "--quick", "--dry-run"), ["--quick", "--dry-run"])

    def test_all_documented_flags(self):
        flags = ["--dry-run", "--gpu", "1", "--card", "card1", "--two-card", "--quick", "--ram-sweep",
                 "--rig", "configs/rigs/example.toml", "--rig-guards", "--allow-prod-down"]
        self.assertEqual(self.forwarded(*flags), flags)
        script = (REPO_ROOT / "bench" / "phase0-run.sh").read_text()
        for f in flags:
            if f.startswith("--"):
                self.assertIn(f + ")", script)

    def test_cli_phase0_quick_dry_run(self):
        r = subprocess.run([str(REPO_ROOT / "tbx"), "bench", "phase0", "--quick", "--dry-run"], cwd=REPO_ROOT,
                           capture_output=True, text=True, timeout=120)
        self.assertNotIn("unrecognized arguments", r.stderr)
        self.assertNotIn("unknown arg", r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()


class StampZones(unittest.TestCase):
    """run.log stamps used to be local time-only ([19:05:00 EST]) but were read as UTC, so on any rig not set to
    UTC every step window missed its samples by the UTC offset: no peak VRAM / peak C at all (or, on a run longer
    than the offset, another step's samples). phase0 now writes UTC dates; old local stamps are read in the zone
    of the machine running the table, and stamps in any other zone are skipped rather than guessed."""

    def restamp(self, fmt):
        import re
        d = copy_fixture()
        log = d / "run.log"

        def conv(m):
            import datetime
            t = datetime.datetime.strptime("2026-12-16 " + m.group(1), "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=datetime.timezone.utc)
            return fmt(t)
        log.write_text(re.sub(r"\[(\d\d:\d\d:\d\d) UTC\]", conv, log.read_text()))
        return d

    def peaks_in_tz(self, d, tz):
        code = ("import sys; sys.path.insert(0, %r); from naviforge import bench; "
                "print(len(bench._vram_peaks(__import__('pathlib').Path(%r))))" % (str(REPO_ROOT), str(d)))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                           env={**os.environ, "TZ": tz})
        self.assertEqual(r.returncode, 0, r.stderr)
        return int(r.stdout.strip())

    def test_new_utc_date_stamps(self):
        d = self.restamp(lambda t: "[%s]" % t.strftime("%Y-%m-%d %H:%M:%S UTC"))
        self.assertEqual(self.peaks_in_tz(d, "America/New_York"), 5)
        self.assertEqual(self.peaks_in_tz(d, "UTC"), 5)

    def test_legacy_local_stamps(self):
        import datetime
        est = datetime.timezone(datetime.timedelta(hours=-5), "EST")
        d = self.restamp(lambda t: "[%s]" % t.astimezone(est).strftime("%H:%M:%S EST"))
        self.assertEqual(self.peaks_in_tz(d, "America/New_York"), 5)   # read where they were written
        self.assertEqual(self.peaks_in_tz(d, "UTC"), 0)                # unknown zone here: skipped, not shifted

    def test_phase0_stamps_utc_with_date(self):
        src = (REPO_ROOT / "bench" / "phase0-run.sh").read_text()
        self.assertIn("say() { echo \"[$(date -u '+%F %T UTC')] $*\"; }", src)
