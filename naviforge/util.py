"""Small shared helpers (stdlib only)."""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import shlex
import shutil
import socket
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GIB = 1024 ** 3
DATA_DIR = Path(__file__).resolve().parent / "data"
REPO_ROOT = Path(__file__).resolve().parent.parent
# A non-editable `pip install .` puts toolbox/ in site-packages with no bench/, backends/ or evals/ next to it, so
# REPO_ROOT then points at site-packages. Commands that need checkout files go through checkout_file().
IN_CHECKOUT = (REPO_ROOT / "pyproject.toml").is_file() and (REPO_ROOT / "bench").is_dir()
EVAL_DATA_DIR = (REPO_ROOT / "evals" / "data" if IN_CHECKOUT else
                 Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "naviforge" / "evals")


def checkout_file(rel: str, what: str) -> Path:
    """REPO_ROOT / rel, or exit with a clear message when tbx runs from an install without the source checkout."""
    p = REPO_ROOT / rel
    if not p.exists():
        raise SystemExit(f"tbx: {what} needs the source checkout ({rel} not found next to the installed package). "
                         "Clone the repository and use `pip install -e .` (or run ./tbx from it).")
    return p


def gib(nbytes: float) -> float:
    """Bytes as GiB."""
    return nbytes / GIB


def positive_int(text: str) -> int:
    """argparse type for counts and sizes that must be >= 1 (a 0 or negative --limit or --ctx is a mistake, and
    `if limit:` or a slice would otherwise read 0 as "all" and -2 as "all but the last 2")."""
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}") from None
    if v < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {v}")
    return v


def nonnegative_int(text: str) -> int:
    """argparse type for counts where 0 has a meaning (no retries; 0 = no limit) but a negative value would be read
    as a slice from the end or as zero attempts."""
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}") from None
    if v < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {v}")
    return v


def load_catalog() -> dict:
    """The model catalog (toolbox/data/catalog.json)."""
    with open(DATA_DIR / "catalog.json", encoding="utf-8") as fh:
        return json.load(fh)


def which(tool: str) -> str | None:
    """Path of a tool on PATH, or None."""
    return shutil.which(tool)


def niced(cmd: list[str]) -> list[str]:
    """Prefix a command with nice/ionice so a production server keeps priority."""
    prefix = []
    if which("nice"):
        prefix += ["nice", "-n", "19"]
    if which("ionice"):
        prefix += ["ionice", "-c3"]
    return prefix + cmd


def fmt_cmd(cmd: list[str] | str, env: dict | None = None) -> str:
    """Shell-quoted command line with env assignments, for printing plans."""
    text = cmd if isinstance(cmd, str) else " ".join(shlex.quote(c) for c in cmd)
    if env:
        text = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items()) + " " + text
    return text


def run(cmd: list[str], dry_run: bool, env: dict | None = None, cwd: str | None = None) -> int:
    """Print a command (dry run) or run it; returns the exit code."""
    print(("[dry-run] " if dry_run else "+ ") + fmt_cmd(cmd, env) + (f"   (cwd={cwd})" if cwd else ""))
    if dry_run:
        return 0
    full_env = dict(os.environ)
    if env:
        full_env.update({k: str(v) for k, v in env.items()})
    return subprocess.call(cmd, env=full_env, cwd=cwd)


def read_text(path: Path | str, default: str | None = None) -> str | None:
    """Read and strip a text file, or return default if it cannot be read."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


class SafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follow only http(s) redirects, and drop the API key when a redirect leaves the original origin, so a
    redirecting endpoint cannot collect the bearer token. (urllib itself already refuses file:// redirects; this
    also refuses ftp://, which it would follow.) Used by urlopen below and by tbx eval."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        if urllib.parse.urlsplit(newurl).scheme not in ("http", "https"):
            raise urllib.error.URLError(f"refusing redirect to non-http(s) URL {newurl!r}")
        a, b = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
        if (a.scheme, a.hostname, a.port) != (b.scheme, b.hostname, b.port):
            new.remove_header("Authorization")
        return new


_DIRECT = urllib.request.build_opener(SafeRedirects, urllib.request.ProxyHandler({}))   # no proxy, safe redirects
_KEYED = urllib.request.build_opener(SafeRedirects)   # the environment's proxy settings, safe redirects


def is_loopback_url(url: str) -> bool:
    """True when the URL's host is localhost (or a *.localhost name), 127.0.0.0/8 or ::1."""
    try:
        host = (urllib.parse.urlsplit(str(url)).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def urlopen(req, timeout=socket._GLOBAL_DEFAULT_TIMEOUT):
    """urllib.request.urlopen, except that a loopback URL never goes through a proxy.

    Python takes http_proxy / https_proxy / all_proxy from the environment and skips them only for hosts listed in
    no_proxy. With a proxy exported and no no_proxy entry for 127.0.0.1, the router sent every backend health check
    and every prompt to that proxy; a proxy on another machine cannot reach this machine's loopback, so all backends
    then looked down. Every call to the toolbox's own servers (router backends, tbx serve / tbx try readiness, the
    bench and eval clients) goes through here. Other hosts keep the environment's proxy settings.

    A request that carries an Authorization header follows a redirect to another origin without it (SafeRedirects):
    urllib copies every header into the redirected request, so a router backend that answered 302 to another host
    received the router's api_key_env key, on the health check and on a chat request turned into a GET."""
    url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
    if is_loopback_url(url):
        return _DIRECT.open(req, timeout=timeout)
    if isinstance(req, urllib.request.Request) and req.has_header("Authorization"):
        return _KEYED.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)
