# Contributing

* Python >= 3.11, standard library only. Run `bash tools/check.sh` (lint + tests) before sending a change.
* The toolbox itself is stdlib only; grading the trader eval's coding tasks needs `numpy` and `pandas`, and the tests
  of the older pytest grading path also need `pytest` (`pip install -r tools/ci-requirements.txt`). Without pytest
  those tests are skipped, not failed.
* Keep commands dry-run by default; anything that writes or starts servers needs an explicit flag.
* Servers bind 127.0.0.1 unless explicitly configured otherwise.
* Report measured numbers only, with the hardware, driver and model stated.
* Do not add undervolting or overclocking code.
* Patches to Citron go in `backends/citron/patches/` with a header saying what they change and the upstream revision they apply to.
