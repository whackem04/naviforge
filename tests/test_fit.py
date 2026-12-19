import unittest

from toolbox import fit as F


class FitCalibration(unittest.TestCase):
    def test_iq3_256k_matches_upstream_xtx_peak(self):
        r = F.fit("gsq-rco-iq3_xxs", "citron", 1, 24.0, 64.0, 262_144, True, "single", reserve=0)
        # upstream XTX board peak 17.357 GiB (benchmark.md)
        self.assertAlmostEqual(r.cards[0].total, 17.357, delta=0.05)

    def test_iq3_256k_fits_one_xt(self):
        r = F.fit("gsq-rco-iq3_xxs", "citron", 1, 19.98, 31.0, 262_144, True, "single", cache_ram_gib=2.0)
        self.assertTrue(r.fits_vram)
        # measured XT peak 18.496 GiB leaves ~1.48 GiB free (the XTX-calibrated model said > 2 GiB)
        self.assertGreater(r.cards[0].free, 1.0)

    def test_q4km_64k_matches_upstream_peak(self):
        r = F.fit("ud-q4_k_m", "citron", 1, 24.0, 64.0, 65_536, True, "single", reserve=0)
        self.assertAlmostEqual(r.cards[0].total, 23.416, delta=0.12)

    def test_q4km_does_not_fit_one_xt(self):
        r = F.fit("ud-q4_k_m", "citron", 1, 19.98, 31.0, 65_536, True, "single")
        self.assertFalse(r.fits_vram)

    def test_dual_has_independent_cards_and_double_ram(self):
        one = F.fit("gsq-rco-iq3_xxs", "citron", 1, 19.98, 31.0, 65_536, True, "single", cache_ram_gib=2.0)
        two = F.fit("gsq-rco-iq3_xxs", "citron", 2, 19.98, 31.0, 65_536, True, "dual", cache_ram_gib=2.0)
        self.assertEqual(len(two.cards), 2)
        self.assertAlmostEqual(two.cards[0].total, one.cards[0].total, places=6)
        self.assertGreater(two.host_ram_need, one.host_ram_need)

    def test_split_balances_cards(self):
        r = F.fit("ud-q4_k_xl", "llama.cpp", 2, 19.98, 31.0, 65_536, False, "split")
        self.assertAlmostEqual(r.cards[0].free, r.cards[1].free, delta=0.01)
        self.assertTrue(r.fits_vram)

    def test_kv_scales_linearly(self):
        a = F.fit("gsq-rco-iq3_xxs", "citron", 1, 19.98, 31.0, 65_536, False, "single")
        b = F.fit("gsq-rco-iq3_xxs", "citron", 1, 19.98, 31.0, 131_072, False, "single")
        self.assertAlmostEqual(b.cards[0].kv, 2 * a.cards[0].kv, places=6)

    def test_errors(self):
        with self.assertRaises(KeyError):
            F.fit("nope")
        with self.assertRaises(ValueError):
            F.fit("gsq-rco-iq3_xxs", gpus=1, mode="dual")
        with self.assertRaises(ValueError):
            F.fit("gsq-rco-iq2_s", backend="citron")

    def test_cli_exit_codes(self):
        fixed = ["--gpus", "1", "--vram", "19.98", "--ram", "31"]
        self.assertEqual(F.main(["--model", "gsq-rco-iq3_xxs", "--ctx", "262144", "--cache-ram", "2", *fixed]), 0)
        self.assertEqual(F.main(["--model", "ud-q4_k_m", "--ctx", "65536", *fixed]), 2)
        self.assertEqual(F.main(["--model", "gsq-rco-iq3_xxs", "--ctx", "262144", "--cache-ram", "2",
                                 "--gpus", "1", "--vram", "19.98", "--ram", "8"]), 0)  # RAM short is advisory

    def test_detect_host(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            for i, b in enumerate([21458059264, 21458059264, 536870912]):
                os.makedirs(f"{d}/card{i}/device")
                open(f"{d}/card{i}/device/mem_info_vram_total", "w").write(str(b))
            open(f"{d}/meminfo", "w").write("MemTotal:       32768000 kB\n")
            n, v, r = F.detect_host(d, f"{d}/meminfo")
            self.assertEqual(n, 2)
            self.assertAlmostEqual(v, 19.98, delta=0.01)
            self.assertAlmostEqual(r, 31.25, delta=0.01)

    def test_xt_matches_measured_reference_rig_peaks(self):
        d = F.fit("gsq-rco-iq3_xxs", "citron", 1, 19.98, 31.0, 262_144, True, "single", reserve=0)
        n = F.fit("gsq-rco-iq3_xxs", "citron", 1, 19.98, 31.0, 262_144, False, "single", reserve=0)
        self.assertAlmostEqual(d.cards[0].total, 18.496, delta=0.01)   # Phase 0 Citron board sampler
        self.assertAlmostEqual(n.cards[0].total, 17.815, delta=0.01)

    def test_sweep_runs(self):
        cat = F.load_catalog()
        rows = F.sweep(2, 19.98, 31.0)
        per_model = sum(len(m["backends"]) for m in cat["models"]) * 2 * 3   # dual + split, 64K/128K/256K
        self.assertEqual(len(rows), per_model)
        self.assertEqual({r.mode for r in rows}, {"dual", "split"})
        by_key = {(r.model, r.backend, r.mode, r.ctx): r for r in rows}
        self.assertTrue(by_key[("gsq-rco-iq3_xxs", "citron", "dual", 262_144)].fits)
        self.assertFalse(all(r.fits for r in rows))


class PresetFitDrift(unittest.TestCase):
    def test_preset_description_numbers_match_fit(self):
        import glob
        import re
        import tomllib
        from toolbox.util import REPO_ROOT
        checked = 0
        for f in glob.glob(str(REPO_ROOT / "configs" / "presets" / "*.toml")):
            with open(f, "rb") as fh:
                p = tomllib.load(fh)
            self.assertNotRegex(p.get("description", ""), r"\best\.", f)   # no free-floating estimates
            m = re.search(r"fit: ([\d.]+) GiB of ([\d.]+)", p.get("description", ""))
            if not m:
                continue
            inst = p["instances"][0]
            r = F.fit("gsq-rco-iq3_xxs", "citron", 1, float(m.group(2)), 31.0, inst["ctx"], bool(inst.get("draft")),
                      "single", cache_ram_gib=inst.get("cache_ram_mib", 2048) / 1024)
            self.assertAlmostEqual(r.cards[0].total, float(m.group(1)), delta=0.006, msg=f)
            checked += 1
        self.assertGreaterEqual(checked, 1)

    def test_cache_ram_default_matches_serve_and_warning(self):
        import inspect
        from toolbox import serve
        self.assertEqual(inspect.signature(F.fit).parameters["cache_ram_gib"].default, 2.0)
        self.assertIn('cache_ram_mib", 2048', inspect.getsource(serve.backend_cmd))
        quiet = F.fit("gsq-rco-iq3_xxs", "citron", 1, 19.98, 31.0, 65536, True, "single")
        self.assertFalse(any("cache" in w for w in quiet.warnings))
        loud = F.fit("gsq-rco-iq3_xxs", "citron", 1, 19.98, 31.0, 65536, True, "single", cache_ram_gib=8.0)
        self.assertTrue(any("2 GiB" in w for w in loud.warnings))


if __name__ == "__main__":
    unittest.main()
