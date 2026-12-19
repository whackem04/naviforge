import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toolbox import serve


class FakeProc:
    def __init__(self, rc=None):
        self.returncode = rc
        self.pid = 1

    def poll(self):
        return self.returncode


class FakeResp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class WaitReady(unittest.TestCase):
    def test_waits_until_all_healthy(self):
        calls = {"n": 0}

        def opener(url, timeout):
            calls["n"] += 1
            if "b" in url and calls["n"] < 4:
                raise OSError("not yet")
            return FakeResp()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(serve.wait_ready([("a", "http://a/health"), ("b", "http://b/health")], [FakeProc()], 10,
                                             interval=0.01, opener=opener))

    def test_fails_fast_when_a_process_dies(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(serve.wait_ready([("a", "http://a")], [FakeProc(1)], 10, interval=0.01,
                                              opener=lambda *a, **k: (_ for _ in ()).throw(OSError())))

    def test_times_out(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(serve.wait_ready([("a", "http://a")], [FakeProc()], 0.05, interval=0.01,
                                              opener=lambda *a, **k: (_ for _ in ()).throw(OSError())))


class RunSupervision(unittest.TestCase):
    def test_no_leaked_log_handles_and_children_stopped(self):
        # backends are real (harmless) sleep processes; readiness fails -> everything is stopped, exit 5
        with tempfile.TemporaryDirectory() as lab:
            preset = Path(lab) / "p.toml"
            preset.write_text('name = "t"\n[[instances]]\nname = "x"\nkind = "llama.cpp"\nport = 18081\n'
                              'model = "m.gguf"\nbin = "/bin/sleep"\nextra_args = []\n'
                              '[router]\nlisten = "127.0.0.1:18099"\n[[backends]]\nname = "x"\nurl = "http://127.0.0.1:18081"\n')
            started = []
            real_popen = serve.subprocess.Popen

            def popen(cmd, **kw):
                p = real_popen(["sleep", "30"], stdout=kw.get("stdout"), stderr=kw.get("stderr"),
                               start_new_session=kw.get("start_new_session", False))
                self.assertTrue(kw.get("start_new_session"))
                started.append(p)
                return p
            fds_before = len(os.listdir("/proc/self/fd"))
            with mock.patch.object(serve.subprocess, "Popen", popen), \
                    mock.patch.object(serve, "wait_ready", return_value=False), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = serve.main([str(preset), "--lab", lab, "--run"])
            self.assertEqual(rc, 5)
            self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)   # handlers restored
            self.assertEqual(len(os.listdir("/proc/self/fd")), fds_before)
            self.assertTrue(all(p.poll() is not None for p in started))
            self.assertTrue((Path(lab) / "logs" / "serve-x.log").exists())
            self.assertEqual(len(list((Path(lab) / "logs").glob("serve-x-*.log"))), 1)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:   # a zombie still answers kill(0); count it as gone
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class SupervisorStop(unittest.TestCase):
    def wait_file(self, path, timeout=5.0):
        import time
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if path.exists() and path.read_text().strip():
                return int(path.read_text())
            time.sleep(0.02)
        self.fail("child never wrote its pid file")

    def test_kills_whole_group_including_grandchildren(self):
        with tempfile.TemporaryDirectory() as d:
            pidf = Path(d) / "gc"
            sup = serve.Supervisor(grace=5)
            p = sup.spawn("x", ["sh", "-c", f"sleep 60 & echo $! > {pidf}; wait"])
            gc = self.wait_file(pidf)
            self.assertEqual(os.getpgid(p.pid), p.pid)          # own session / group
            self.assertNotEqual(os.getpgid(p.pid), os.getpgrp())
            sup.stop()
            self.assertIsNotNone(p.poll())
            import time
            t0 = time.monotonic()
            while _alive(gc) and time.monotonic() - t0 < 5:
                time.sleep(0.05)
            self.assertFalse(_alive(gc), "grandchild survived stop()")


    def test_group_killed_after_leader_exited_and_was_reaped(self):
        """getpgid fails once the leader is reaped, so the group was never signalled."""
        import sys
        import time
        with tempfile.TemporaryDirectory() as d:
            pidf = Path(d) / "gc"
            leader = ("import subprocess, sys\n"
                      "g = subprocess.Popen([sys.executable, '-c', "
                      "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'])\n"
                      f"open({str(pidf)!r}, 'w').write(str(g.pid))\n")
            sup = serve.Supervisor(grace=1)
            p = sup.spawn("x", [sys.executable, "-c", leader])
            gc = self.wait_file(pidf)
            try:
                p.wait(10)                                   # leader gone and reaped before stop()
                self.assertTrue(_alive(gc))
                sup.stop()
                t0 = time.monotonic()
                while _alive(gc) and time.monotonic() - t0 < 5:
                    time.sleep(0.05)
                self.assertFalse(_alive(gc), "grandchild that ignores SIGTERM survived stop()")
            finally:
                try:
                    os.kill(gc, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_escalates_to_sigkill_and_is_idempotent(self):
        import time
        with tempfile.TemporaryDirectory() as d:
            ready = Path(d) / "r"
            sup = serve.Supervisor(grace=0.5)
            p = sup.spawn("x", ["sh", "-c", f"trap '' TERM; echo $$ > {ready}; while :; do sleep 0.1; done"])
            self.wait_file(ready)
            t0 = time.monotonic()
            sup.stop()
            self.assertLess(time.monotonic() - t0, 5)
            self.assertEqual(p.poll(), -signal.SIGKILL)
            sup.stop()                                          # second call is a no-op

    def test_signal_handler_only_sets_the_flag(self):
        sup = serve.Supervisor(grace=1)
        p = sup.spawn("x", ["sleep", "30"])
        try:
            sup.request_stop(signal.SIGTERM, None)
            self.assertTrue(sup.stop_requested.is_set())
            self.assertEqual(sup.signum, signal.SIGTERM)
            self.assertIsNone(p.poll())                         # nothing was stopped inside the handler
        finally:
            sup.stop()
        self.assertIsNotNone(p.poll())

    def test_sigterm_during_run_stops_cleanly(self):
        with tempfile.TemporaryDirectory() as lab:
            preset = Path(lab) / "p.toml"
            preset.write_text('name = "t"\n[[instances]]\nname = "x"\nkind = "llama.cpp"\nport = 18081\n'
                              'model = "m.gguf"\nbin = "/bin/sleep"\nextra_args = []\n'
                              '[router]\nlisten = "127.0.0.1:18099"\n[[backends]]\nname = "x"\nurl = "http://127.0.0.1:18081"\n')
            started = []
            real_popen = serve.subprocess.Popen

            def popen(cmd, **kw):
                p = real_popen(["sleep", "30"], start_new_session=kw.get("start_new_session", False))
                started.append(p)
                return p

            def ready(*a, **kw):
                os.kill(os.getpid(), signal.SIGTERM)            # arrives while the router is running
                return True
            with mock.patch.object(serve.subprocess, "Popen", popen), \
                    mock.patch.object(serve, "wait_ready", ready), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                rc = serve.main([str(preset), "--lab", lab, "--run"])
            self.assertEqual(rc, 0)
            self.assertIn("got signal", out.getvalue())
            self.assertEqual(len(started), 2)                   # backend + router
            self.assertTrue(all(p.poll() is not None for p in started))
            self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)

    def test_wait_ready_stops_on_event(self):
        import threading
        ev = threading.Event()
        ev.set()
        self.assertFalse(serve.wait_ready([("a", "http://a")], [FakeProc()], 100, interval=0.01,
                                          opener=lambda *a, **k: (_ for _ in ()).throw(OSError()), stop_event=ev))

@unittest.skipUnless(sys.platform.startswith("linux"), "needs Linux pseudo-terminals and PR_SET_PDEATHSIG")
class HangupAndParentDeath(unittest.TestCase):
    """SIGHUP ended tbx serve without cleanup, and children in their own sessions were orphaned."""

    def alive(self, pid):
        return _alive(pid)

    def descendants(self, pid):
        kids = []
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    if int((d / "stat").read_text().rsplit(")", 1)[1].split()[1]) == pid:
                        kids.append(int(d.name))
                except (OSError, IndexError, ValueError):
                    pass
        out = []
        for k in kids:
            out.append(k)
            out += self.descendants(k)
        return out

    def preset(self, lab):
        fake = Path(lab) / "fake-backend"
        fake.write_text("#!/bin/sh\nexec sleep 300\n")
        fake.chmod(0o755)
        preset = Path(lab) / "p.toml"
        preset.write_text('name = "t"\n[[instances]]\nname = "x"\nkind = "llama.cpp"\nport = 18081\n'
                          f'model = "m.gguf"\nbin = "{fake}"\n[router]\nlisten = "127.0.0.1:18099"\n'
                          '[[backends]]\nname = "x"\nurl = "http://127.0.0.1:18081"\n')
        return preset

    def start_on_pty(self, lab):
        import pty
        master, slave = pty.openpty()

        def ctty():
            import fcntl
            import termios
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)
        repo = Path(serve.__file__).resolve().parent.parent
        proc = subprocess.Popen([sys.executable, "-m", "toolbox.cli", "serve", str(self.preset(lab)), "--lab", lab,
                                 "--run"], stdin=slave, stdout=slave, stderr=slave, cwd=str(repo), preexec_fn=ctty)
        os.close(slave)
        return proc, master

    def wait_backend(self, proc):
        import time
        t0 = time.monotonic()
        while time.monotonic() - t0 < 20:
            kids = [k for k in self.descendants(proc.pid) if self.alive(k)]
            if any(b"sleep" in Path(f"/proc/{k}/cmdline").read_bytes() for k in kids
                   if Path(f"/proc/{k}/cmdline").exists()):
                return kids
            if proc.poll() is not None:
                break
            time.sleep(0.1)
        self.fail("backend did not start")

    def cleanup(self, pids):
        import time
        time.sleep(0.2)
        for k in pids:
            try:
                os.kill(k, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def test_hangup_stops_the_backends(self):
        import time
        with tempfile.TemporaryDirectory() as lab:
            proc, master = self.start_on_pty(lab)
            kids = self.wait_backend(proc)
            try:
                os.close(master)                               # terminal closed: SIGHUP to the foreground group
                proc.wait(10)
                t0 = time.monotonic()
                while any(self.alive(k) for k in kids) and time.monotonic() - t0 < 5:
                    time.sleep(0.05)
                self.assertFalse([k for k in kids if self.alive(k)], "backend orphaned after SIGHUP")
            finally:
                self.cleanup(kids)
                if proc.poll() is None:
                    proc.kill()
                proc.wait()

    def test_backend_dies_when_serve_is_killed(self):
        import time
        with tempfile.TemporaryDirectory() as lab:
            proc, master = self.start_on_pty(lab)
            kids = self.wait_backend(proc)
            try:
                proc.send_signal(signal.SIGKILL)               # no cleanup can run: PR_SET_PDEATHSIG must do it
                proc.wait(10)
                t0 = time.monotonic()
                while any(self.alive(k) for k in kids) and time.monotonic() - t0 < 5:
                    time.sleep(0.05)
                self.assertFalse([k for k in kids if self.alive(k)], "backend survived SIGKILL of tbx serve")
            finally:
                self.cleanup(kids)
                os.close(master)


if __name__ == "__main__":
    unittest.main()


class WarmUp(unittest.TestCase):
    """Citron's /health is 200 before the model is loaded; serve now reports listening and loaded separately."""

    def test_citron_gets_one_token_request_llama_does_not(self):
        seen = []

        def opener(req, timeout=3):
            seen.append((req.full_url, req.data))
            return FakeResp()
        insts = [{"name": "gen", "kind": "citron", "port": 18080}, {"name": "aux", "kind": "llama.cpp", "port": 18085}]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertTrue(serve.warm_up(insts, [FakeProc()], 60, opener=opener))
        self.assertEqual([u for u, _ in seen], ["http://127.0.0.1:18080/v1/chat/completions"])
        self.assertIn(b'"max_tokens": 1', seen[0][1])
        self.assertNotIn(b'"temperature"', seen[0][1])   # default sampling: Citron binds its graph per sampling config
        self.assertNotIn(b'"model"', seen[0][1])      # Citron answers 404 when "model" does not match its own name
        self.assertIn("gen model loaded after", out.getvalue())
        self.assertIn("aux model loaded (llama-server", out.getvalue())

    def test_failed_warmup_is_not_ready(self):
        def opener(req, timeout=3):
            raise OSError("connection reset")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertFalse(serve.warm_up([{"name": "gen", "kind": "citron", "port": 1}], [FakeProc()], 5, opener=opener))
        self.assertIn("warm-up request failed", out.getvalue())

    def test_listening_is_reported_not_ready(self):
        with mock.patch("urllib.request.urlopen", lambda url, timeout=3: FakeResp()), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(serve.wait_ready([("a", "http://a/health")], [FakeProc()], 10, interval=0.01))
        self.assertIn("a listening after", out.getvalue())
        self.assertNotIn("ready after", out.getvalue())

    def test_run_stops_when_warmup_fails(self):
        with tempfile.TemporaryDirectory() as lab:
            preset = Path(lab) / "p.toml"
            preset.write_text('name = "t"\n[[instances]]\nname = "x"\nkind = "llama.cpp"\nport = 18081\n'
                              'model = "m.gguf"\nbin = "/bin/sleep"\nextra_args = []\n'
                              '[router]\nlisten = "127.0.0.1:18099"\n[[backends]]\nname = "x"\nurl = "http://127.0.0.1:18081"\n')
            real_popen = serve.subprocess.Popen
            with mock.patch.object(serve.subprocess, "Popen", lambda cmd, **kw: real_popen(["sleep", "30"], start_new_session=True)), \
                    mock.patch.object(serve, "wait_ready", return_value=True), \
                    mock.patch.object(serve, "warm_up", return_value=False) as wu, \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                rc = serve.main([str(preset), "--lab", lab, "--run"])
            self.assertEqual(rc, 5)
            self.assertTrue(wu.called)
            self.assertIn("did not load", out.getvalue())


class PerRunLogs(unittest.TestCase):
    def test_each_run_gets_its_own_file_and_the_link_follows(self):
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d)
            a = serve.run_log(logs, "gen", "20261215-170000-1"); a.write_text("a")
            b = serve.run_log(logs, "gen", "20261215-180000-2"); b.write_text("b")
            self.assertNotEqual(a, b)
            self.assertEqual((logs / "serve-gen.log").read_text(), "b")
            self.assertEqual(a.read_text(), "a")

    def test_old_regular_log_is_moved_aside_and_the_link_takes_its_place(self):
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d)
            (logs / "serve-gen.log").write_text("old")
            (logs / "serve-gen.legacy.log").write_text("older")     # an earlier legacy file is not overwritten
            with contextlib.redirect_stdout(io.StringIO()) as out:
                a = serve.run_log(logs, "gen", "s")
            a.write_text("new")
            self.assertEqual((logs / "serve-gen.legacy.log").read_text(), "older")
            self.assertEqual((logs / "serve-gen.legacy-2.log").read_text(), "old")
            self.assertTrue((logs / "serve-gen.log").is_symlink())
            self.assertEqual((logs / "serve-gen.log").read_text(), "new")
            self.assertIn("moved the old serve-gen.log to serve-gen.legacy-2.log", out.getvalue())

    def test_unmovable_old_log_is_kept_with_a_message(self):
        with tempfile.TemporaryDirectory() as d:
            logs = Path(d)
            (logs / "serve-gen.log").write_text("old")
            with contextlib.redirect_stdout(io.StringIO()) as out, \
                    mock.patch.object(Path, "rename", side_effect=OSError("read-only")):
                serve.run_log(logs, "gen", "s")
            self.assertFalse((logs / "serve-gen.log").is_symlink())
            self.assertEqual((logs / "serve-gen.log").read_text(), "old")
            self.assertIn("this run's log is serve-gen-s.log", out.getvalue())
