import os
import socket
import subprocess
import sys
import tempfile
import unittest

from tests.helpers import fake_sysfs
from toolbox.util import REPO_ROOT

SCRIPT = str(REPO_ROOT / "bench" / "phase0-run.sh")
RIG = str(REPO_ROOT / "configs" / "rigs" / "example.toml")


def closed_port():
    """A port that is bound (so nothing else can take it) but not listening: connections are refused."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    return s, s.getsockname()[1]


def rig_with_prod_port(port: int) -> str:
    text = open(RIG).read().replace("prod_required_ports = [18200]", f"prod_required_ports = [{port}]")
    text = text.replace("prod_watch_ports = [18201, 18202]", "prod_watch_ports = []")
    fd, path = tempfile.mkstemp(suffix=".toml")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    return path


def run(now, *args, sysfs=None):
    env = {k: v for k, v in os.environ.items() if k not in ("TBX_RIG", "TBX_PROD_HOST")}
    env.update({"TBX_NOW": now, "TBX_SYSFS": sysfs or fake_sysfs(), "TBX_LAB": "/nonexistent-lab"})
    return subprocess.run(["bash", SCRIPT, *args], capture_output=True, text=True, env=env, timeout=60)


class Phase0Guards(unittest.TestCase):
    def setUp(self):
        self.sock, self.port = closed_port()
        self.rig = rig_with_prod_port(self.port)

    def tearDown(self):
        self.sock.close()
        os.unlink(self.rig)

    def test_syntax(self):
        self.assertEqual(subprocess.run(["bash", "-n", SCRIPT]).returncode, 0)

    def test_no_rig_guards_by_default(self):
        r = run("2026-12-14 09:00", "--dry-run")   # a Monday inside the reference rig's window
        self.assertNotEqual(r.returncode, 3, r.stdout)
        self.assertIn("rig guards off", r.stdout)
        self.assertNotIn("REFUSE", r.stdout)

    def test_rig_guards_need_a_rig(self):
        self.assertEqual(run("2026-12-14 17:00", "--rig-guards").returncode, 2)

    def test_refuses_in_rig_window(self):
        r = run("2026-12-14 09:00", "--rig", self.rig, "--rig-guards")
        self.assertEqual(r.returncode, 3, r.stdout)
        self.assertIn("time window", r.stdout)

    def test_refuses_early_morning_headroom(self):
        r = run("2026-12-15 07:00", "--rig", self.rig, "--rig-guards")
        self.assertEqual(r.returncode, 3, r.stdout)

    def test_weekend_allowed(self):
        r = run("2026-12-12 09:00", "--rig", self.rig, "--rig-guards", "--dry-run")
        self.assertIn("time guard OK", r.stdout)

    def test_window_that_crosses_midnight(self):
        """The phase0 guard compared START <= now < END too: an overnight window (21:00-06:00) never refused."""
        text = open(self.rig).read().replace('phase0_block = ["06:00", "16:00"]', 'phase0_block = ["21:00", "06:00"]')
        with open(self.rig, "w") as fh:
            fh.write(text)
        for now, refused in (("2026-12-16 23:00", True), ("2026-12-17 03:00", True), ("2026-12-19 03:00", True),
                             ("2026-12-17 12:00", False), ("2026-12-21 03:00", False)):
            out = run(now, "--rig", self.rig, "--rig-guards", "--dry-run").stdout
            self.assertEqual("time guard would REFUSE" in out, refused, (now, out[-400:]))

    def test_watchdog_span_crosses_midnight(self):
        src = open(SCRIPT).read()
        funcs = src[src.index("weekday_listed() {"):src.index("\n", src.index("weekday_listed() {"))] + "\n"
        funcs += src[src.index("in_span() {"):src.index("in_window() {")]
        self.assertIn('in_span "$h" "$d" "$RIG_WATCHDOG" "$RIG_BLOCK_END"', src)
        for now, dow, fires in (("2200", 3, True), ("0300", 4, True), ("0300", 6, True), ("1200", 4, False),
                                ("0300", 1, False), ("0800", 1, True)):
            start = "0750" if now == "0800" else "2150"
            end = "1600" if now == "0800" else "0600"
            r = subprocess.run(["bash", "-c", funcs + f"RIG_WEEKDAYS='1 2 3 4 5'; in_span {now} {dow} {start} {end}"])
            self.assertEqual(r.returncode == 0, fires, (now, dow, start, end))

    def test_refuses_when_prod_unhealthy_after_window(self):
        r = run("2026-12-14 17:00", "--rig", self.rig, "--rig-guards")
        self.assertEqual(r.returncode, 3, r.stdout)
        self.assertIn(f"prod :{self.port} unhealthy", r.stdout)

    def test_dry_run_reports_skips_for_busy_cards(self):
        r = run("2026-12-14 17:00", "--rig", self.rig, "--rig-guards", "--dry-run")
        self.assertIn("would REFUSE", r.stdout)
        self.assertIn("skip", r.stdout)

    def test_no_pattern_kill(self):
        src = open(SCRIPT).read()
        self.assertNotIn("pkill", src)
        self.assertIn("run_tracked", src)


if __name__ == "__main__":
    unittest.main()


class Phase0Quoting(unittest.TestCase):
    def test_rig_values_are_not_executed_and_lab_path_may_contain_spaces(self):
        d = tempfile.mkdtemp(prefix="tbx p0 ")
        marker = os.path.join(d, "pwned")
        text = open(RIG).read().replace('name = "example"', f'name = "x$(touch {marker})`touch {marker}`"')
        rig = os.path.join(d, "rig file.toml")
        with open(rig, "w") as fh:
            fh.write(text)
        lab = os.path.join(d, "my lab")
        os.makedirs(os.path.join(lab, "models", "unsloth", "UD-Q4_K_XL"))
        open(os.path.join(lab, "models", "unsloth", "UD-Q4_K_XL", "m-00001-of-00002.gguf"), "w").close()
        env = {k: v for k, v in os.environ.items() if k not in ("TBX_RIG", "TBX_PROD_HOST")}
        env.update({"TBX_NOW": "2026-12-14 17:00", "TBX_SYSFS": fake_sysfs(), "TBX_LAB": lab})
        r = subprocess.run(["bash", SCRIPT, "--rig", rig, "--dry-run"], capture_output=True, text=True, env=env, timeout=60)
        self.assertFalse(os.path.exists(marker))
        self.assertNotIn("unexpected line", r.stdout)
        self.assertNotIn("No such file", r.stdout + r.stderr)
        self.assertNotIn("unbound variable", r.stderr)

    def test_watchdog_kill_reads_a_checked_pid(self):
        text = open(SCRIPT).read()
        self.assertNotIn('kill -TERM "$(cat', text)
        self.assertIn('case "$pid" in', text)


def run_lab(*args, free_gib=19.0):
    """Dry run against a fake lab with a 2-card Q4_K_XL model file and two cards with free_gib free each."""
    lab = tempfile.mkdtemp(prefix="tbx-lab-")
    q = os.path.join(lab, "models", "unsloth", "UD-Q4_K_XL")
    os.makedirs(q)
    open(os.path.join(q, "m-00001-of-00002.gguf"), "w").close()
    used = int(20464 - free_gib * 1024)
    env = {k: v for k, v in os.environ.items() if k not in ("TBX_RIG", "TBX_PROD_HOST")}
    env.update({"TBX_SYSFS": fake_sysfs(cards=(("card0", 20464, used), ("card1", 20464, used))), "TBX_LAB": lab})
    return subprocess.run(["bash", SCRIPT, "--dry-run", *args], capture_output=True, text=True, env=env, timeout=60)


class Phase0OneCard(unittest.TestCase):
    """'phase0-run.sh --gpu 1' still planned the 2-card llama-bench step and ran the citron-bench llama step
    on whichever card Mesa picked, so card0 got load during a card1-only run."""

    def test_two_card_step_planned_without_gpu(self):
        r = run_lab()
        self.assertIn("llamabench-q4kxl-2card-layer", r.stdout)

    def test_gpu_skips_the_two_card_step(self):
        r = run_lab("--gpu", "1")
        self.assertNotIn("llamabench-q4kxl-2card-layer", r.stdout)
        self.assertIn("skip 2-card split: --gpu 1", r.stdout)

    def test_two_card_opt_in(self):
        self.assertIn("llamabench-q4kxl-2card-layer", run_lab("--gpu", "1", "--two-card").stdout)

    def test_gpu_sets_the_card_and_is_validated(self):
        r = run_lab("--gpu", "1", free_gib=5.0)
        self.assertIn("free on card1", r.stdout)      # the VRAM checks look at card1, not the default card0
        self.assertEqual(run_lab("--gpu", "x").returncode, 2)

    def test_llama_step_is_pinned(self):
        line = next(ln for ln in open(SCRIPT) if ln.strip().startswith("citron-llama-python-64k)"))
        self.assertIn('NODEVICE_SELECT=1 GGML_VK_VISIBLE_DEVICES="$GPU"', line)


class Phase0ResultsFolder(unittest.TestCase):
    """Two runs started in the same minute shared results/phase0-YYYYmmdd-HHMM and the second one inherited the
    first one's .watchdog-stop flag."""

    def folder(self, r):
        return next(ln.split("results folder: ", 1)[1] for ln in r.stdout.splitlines() if "results folder: " in ln)

    def test_back_to_back_runs_get_different_folders(self):
        a, b = self.folder(run_lab()), self.folder(run_lab())
        self.assertNotEqual(os.path.basename(a), os.path.basename(b))
        self.assertRegex(os.path.basename(a), r"^phase0-\d{8}-\d{6}-\d+$")

    def test_existing_folder_is_refused_not_reused(self):
        src = open(SCRIPT).read()
        self.assertNotIn('mkdir -p "$OUT"', src)
        self.assertIn('if ! mkdir "$OUT"', src)


class Phase0MissingOptionValue(unittest.TestCase):
    """'--gpu' / '--card' / '--rig' as the last argument used to stop with bash's '$2: unbound variable'."""

    def run_args(self, *args):
        env = {k: v for k, v in os.environ.items() if k not in ("TBX_RIG", "TBX_PROD_HOST")}
        return subprocess.run(["bash", SCRIPT, "--dry-run", *args], capture_output=True, text=True, env=env, timeout=60)

    def test_missing_value_is_a_clean_error(self):
        for opt, want in (("--gpu", "--gpu needs a Vulkan index"), ("--card", "--card needs a card name"),
                          ("--rig", "--rig needs a rig profile file")):
            for args in ((opt,), ("--quick", opt)):
                r = self.run_args(*args)
                out = r.stdout + r.stderr
                self.assertEqual(r.returncode, 2, (args, out))
                self.assertIn(want, out, args)
                self.assertNotIn("unbound variable", out, args)

    def test_values_still_accepted(self):
        r = run_lab("--gpu", "1", "--card", "card1")
        out = r.stdout + r.stderr
        self.assertNotIn("unbound variable", out)
        self.assertNotIn("needs a", out)                  # the value checks did not fire
        self.assertIn("card1", out)
        self.assertIn("skip 2-card split: --gpu 1", out)


class ThermalGuard(unittest.TestCase):
    """Nothing in the repo watched GPU temperatures (an external watchdog did that, and its cap
    writes all failed). toolbox.thermal stops the running phase0 step when a card stays at or above the limit."""

    def card_temp(self, sysfs, card, milli):
        from pathlib import Path
        hw = Path(sysfs) / "class" / "drm" / card / "device" / "hwmon" / "hwmon3"
        (hw / "temp2_input").write_text(str(milli))

    def test_sustained_heat_stops_the_step(self):
        import subprocess
        import tempfile
        from pathlib import Path
        from toolbox import thermal
        s = fake_sysfs()
        self.card_temp(s, "card0", 72000)
        self.card_temp(s, "card1", 101000)
        d = Path(tempfile.mkdtemp())
        step = subprocess.Popen(["sleep", "30"])
        self.addCleanup(step.kill)
        (d / "step.pid").write_text(str(step.pid))
        t = [0.0]
        reason = thermal.watch(s, ["card0", "card1"], str(d / "stop"), str(d / "step.pid"), limit_c=100, sustain_s=5,
                               interval=1, clock=lambda: t[0], sleep=lambda dt: t.__setitem__(0, t[0] + dt),
                               max_checks=20, out=lambda *a, **k: None)
        self.assertIn("card1", reason)
        self.assertTrue((d / "stop").exists())
        self.assertEqual(step.wait(5), -15)          # SIGTERM

    def test_brief_spike_or_cool_cards_do_nothing(self):
        import tempfile
        from pathlib import Path
        from toolbox import thermal
        s = fake_sysfs()
        self.card_temp(s, "card0", 95000)
        self.card_temp(s, "card1", 60000)
        d = Path(tempfile.mkdtemp())
        temps = iter([101000, 101000, 99000, 101000, 101000, 99000] * 5)
        t = [0.0]

        def sleep(dt):
            t[0] += dt
            self.card_temp(s, "card0", next(temps))
        reason = thermal.watch(s, ["card0", "card1"], str(d / "stop"), str(d / "none.pid"), limit_c=100, sustain_s=5,
                               interval=1, clock=lambda: t[0], sleep=sleep, max_checks=25, out=lambda *a, **k: None)
        self.assertIsNone(reason)
        self.assertFalse((d / "stop").exists())

    def test_junction_label_is_preferred(self):
        from pathlib import Path
        from toolbox import thermal
        s = fake_sysfs()
        hw = Path(s) / "class" / "drm" / "card0" / "device" / "hwmon" / "hwmon3"
        (hw / "temp1_input").write_text("88000")
        (hw / "temp1_label").write_text("junction\n")
        (hw / "temp2_input").write_text("40000")
        self.assertEqual(thermal.junction_c(s, "card0"), 88.0)
        self.assertIsNone(thermal.junction_c(s, "card9"))

    def test_phase0_starts_the_guard(self):
        src = open(SCRIPT).read()
        self.assertIn("python3 -m naviforge.thermal", src)
        self.assertIn('${THERM:+"$THERM"}', src)

    def test_invalid_limit_is_refused_before_any_work(self):
        for bad in ("100C", "abc", "0", "inf"):
            env = {k: v for k, v in os.environ.items() if k not in ("TBX_RIG", "TBX_PROD_HOST")}
            env.update({"TBX_SYSFS": fake_sysfs(), "TBX_LAB": "/nonexistent-lab", "TBX_ABORT_JUNCTION_C": bad})
            r = subprocess.run(["bash", SCRIPT, "--dry-run"], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(r.returncode, 2, (bad, r.stdout))
            self.assertIn("invalid TBX_ABORT_JUNCTION_C", r.stdout)

    def test_guard_is_supervised_and_bad_timing_values_are_refused(self):
        src = open(SCRIPT).read()
        self.assertIn("THERMAL GUARD EXITED", src)
        self.assertLess(src.index('${GUARDMON:+"$GUARDMON"}'), src.index('${THERM:+"$THERM"} 2>/dev/null\' EXIT'))
        for args in (["--sustain", "nan"], ["--sustain", "inf"], ["--interval", "-1"], ["--interval", "0"]):
            r = subprocess.run([sys.executable, "-m", "toolbox.thermal", "--check-limit", "--limit", "100", *args],
                               capture_output=True, text=True, timeout=30, cwd=REPO_ROOT)
            self.assertEqual(r.returncode, 2, (args, r.stderr))

    def test_guard_must_start_and_sampler_honours_tbx_sysfs(self):
        src = open(SCRIPT).read()
        self.assertIn("thermal guard exited at start", src)
        self.assertIn('python3 - "$OUT/vram.csv" "$SYSFS" $CARDS', src)
        self.assertNotIn('"/sys/class/drm/', src)

    def test_parse_limit_and_unreadable_warning(self):
        import argparse
        import tempfile
        from pathlib import Path
        from toolbox import thermal
        self.assertEqual(thermal.parse_limit("95.5"), 95.5)
        for bad in ("100C", "", "0", "-3", "nan", "inf", "151"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=bad):
                thermal.parse_limit(bad)
        msgs = []
        d = Path(tempfile.mkdtemp())
        reason = thermal.watch(fake_sysfs(), ["card0"], str(d / "stop"), str(d / "pid"), max_checks=8,
                               sleep=lambda dt: None, out=lambda *a, **k: msgs.append(a[0]), allow_unreadable=True)
        self.assertIsNone(reason)
        self.assertEqual(len([m for m in msgs if "no junction temperature readable" in m]), 1)
        self.assertFalse((d / "stop").exists())

    def test_unreadable_at_start_fails_closed(self):
        import tempfile
        from pathlib import Path
        from toolbox import thermal
        d = Path(tempfile.mkdtemp())
        reason = thermal.watch(fake_sysfs(), ["card0", "card1"], str(d / "stop"), str(d / "pid"), max_checks=3,
                               sleep=lambda dt: None, out=lambda *a, **k: None)
        self.assertIn("refusing to run unguarded", reason)
        self.assertIn("refusing to run unguarded", (d / "stop").read_text())

    def test_card_going_unreadable_fails_closed_after_n_polls(self):
        import tempfile
        from pathlib import Path
        from toolbox import thermal
        s = fake_sysfs()
        self.card_temp(s, "card0", 60000)
        self.card_temp(s, "card1", 60000)
        d = Path(tempfile.mkdtemp())
        polls = [0]

        def sleep(dt):
            polls[0] += 1
            if polls[0] == 2:      # card1's sensor disappears after the second poll
                (Path(s) / "class" / "drm" / "card1" / "device" / "hwmon" / "hwmon3" / "temp2_input").unlink()
            if polls[0] == 4:      # card0 flickers once: a single miss resets, it never reaches 5 in a row
                (Path(s) / "class" / "drm" / "card0" / "device" / "hwmon" / "hwmon3" / "temp2_input").unlink()
            if polls[0] == 5:
                self.card_temp(s, "card0", 60000)
        reason = thermal.watch(s, ["card0", "card1"], str(d / "stop"), str(d / "pid"), max_checks=20,
                               sleep=sleep, out=lambda *a, **k: None, max_unreadable=5)
        self.assertIn("card1 junction temperature unreadable for 5 consecutive polls", reason)
        self.assertEqual(polls[0], 6)             # polls 3..7 missed card1; aborted on the 7th poll
        self.assertTrue((d / "stop").exists())

    def test_cli_exit_status(self):
        import tempfile
        from pathlib import Path
        d = Path(tempfile.mkdtemp())
        r = subprocess.run([sys.executable, "-m", "toolbox.thermal", "--sysfs", fake_sysfs(), "--stop", str(d / "stop"),
                            "--pid-file", str(d / "pid"), "card0"], capture_output=True, text=True, timeout=30,
                           cwd=str(REPO_ROOT))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("refusing to run unguarded", r.stdout)
