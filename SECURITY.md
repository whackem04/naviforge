# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue: use **Report a vulnerability** on the repository's
**Security** tab (GitHub private vulnerability reporting). Include the commit or version, the command or request you
ran, and what happened. Please give a fix time to land before you disclose the problem publicly.

## Supported versions

Fixes go to `main` and the latest release (0.1.x).

## Scope

In scope is what Navi Forge itself does:

* the router (`tbx router`): request parsing and limits, CORS and the bearer token, backend API keys
  (`api_key_env`), and the code it runs for `tbx_tests`;
* the bubblewrap sandbox for model-generated code (router `allow_code_exec`, the trader eval, `bench/eval_hard.py`,
  `bench/eval_modes.py`);
* `tbx tune` and the thermal guard: a cap that ends up higher than the card's default or its live cap, or a restore
  that does not put back what `apply` recorded;
* downloads and builds (`tbx try`, `tbx build`, `install.sh`): pinning and verification.

Out of scope:

* bugs in llama.cpp, Citron or other upstream projects; report those upstream. `naviforge/build.py` pins the revisions
  that `tbx build` uses;
* anything that needs a setting the README tells you not to use, such as a router on a non-loopback address without a
  VPN in front (see *Safety model* and *Router security* in the README).
