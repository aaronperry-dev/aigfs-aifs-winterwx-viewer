import datetime as dt
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import qpf_calibration as q
import fetch_aifs_pipeline_2 as p

NOW = dt.datetime(2026, 12, 20, 18, tzinfo=dt.timezone.utc)
LONS = np.round(np.arange(-127.0, -63.9, 0.25), 4)
LATS = np.round(np.arange(53.0, 22.9, -0.25), 4)


def synthetic_case(rng, n=4000):
    """Observed amounts plus a forecast that drizzles too often and under-does heavy totals."""
    obs = np.where(rng.random(n) < 0.35, rng.gamma(0.8, 6.0, n), 0.0)
    fcst = np.where(obs > 0, obs ** 0.85, np.where(rng.random(n) < 0.3, rng.uniform(0.1, 1.5, n), 0.0))
    return rng.permutation(fcst), obs


class QuantileMapTests(unittest.TestCase):
    def setUp(self):
        self.f, self.o = synthetic_case(np.random.default_rng(1), 200000)
        self.m = q.QuantileMap.fit(self.f, self.o)

    def test_monotone_and_zero_preserved(self):
        x = np.linspace(0, 120, 2001)
        y = self.m(x)
        self.assertEqual(self.m(np.array([0.0]))[0], 0.0)
        self.assertTrue(np.all(np.diff(y) >= -1e-9))

    def test_corrects_distribution(self):
        y = self.m(self.f)
        for p in (0.9, 0.97, 0.99):
            self.assertLess(abs(np.quantile(y, p) - np.quantile(self.o, p)), 0.15 * np.quantile(self.o, p) + 0.2)
        # Spurious light amounts are cut back toward the observed dry frequency.
        self.assertLess(abs(np.mean(y >= 0.25) - np.mean(self.o >= 0.25)), abs(np.mean(self.f >= 0.25) - np.mean(self.o >= 0.25)))

    def test_tail_is_linear_and_bounded(self):
        top = self.m.fq[-1]
        a, b = self.m(np.array([top, top + 50.0]))
        self.assertAlmostEqual(b - a, 50 * self.m.top_ratio, places=6)
        self.assertTrue(q.TOP_RATIO_LIMITS[0] <= self.m.top_ratio <= q.TOP_RATIO_LIMITS[1])
        x = np.array([1.0, 5.0, 300.0])
        y = self.m(x)
        self.assertTrue(np.all(y <= x * q.RATIO_LIMITS[1] + 1e-9) and np.all(y >= x * q.RATIO_LIMITS[0] - 1e-9))

    def test_json_roundtrip(self):
        m2 = q.QuantileMap.from_json(json.loads(json.dumps(self.m.to_json())))
        x = np.linspace(0, 80, 50)
        np.testing.assert_allclose(m2(x), self.m(x), rtol=1e-3, atol=0.02)


class GeometryTests(unittest.TestCase):
    def test_box_slices_on_model_grid(self):
        rs, cs = q.box_slices(LATS, LONS)
        blat, blon = q.box_axes()
        np.testing.assert_allclose(LATS[rs], blat)
        np.testing.assert_allclose(LONS[cs], blon)
        self.assertIsNone(q.box_slices(LATS + 0.1, LONS))

    def test_taper(self):
        w = q.taper_weights(np.array([44.0, 49.5, 51.0, 30.0]), np.array([-70.0, -83.0, -100.0]))
        self.assertEqual(w[0, 0], 1.0)
        self.assertAlmostEqual(w[1, 0], 0.5)
        self.assertAlmostEqual(w[0, 1], 0.0)
        self.assertEqual(w[2, 0], 0.0)
        self.assertEqual(w[3, 2], 0.0)

    def test_lead_bins_cover_all_steps(self):
        self.assertTrue(all(q.lead_bin(s) is not None for s in p.STEPS))

    def test_stage4_regrid_average_and_coverage(self):
        blat, blon = q.box_axes()
        lat = np.r_[np.full(12, blat[3]), np.full(5, blat[5]), [blat[3]]]
        lon = np.r_[np.full(12, blon[4]), np.full(5, blon[6]), [blon[4]]] + 360  # Stage IV longitudes are 0-360
        val = np.r_[np.full(12, 4.0), np.full(5, 9.0), [9999.0]]
        g = q.regrid_stage4(val, lat, lon)
        self.assertAlmostEqual(g[3, 4], 4.0)
        self.assertTrue(np.isnan(g[5, 6]))           # too few points
        self.assertEqual(int(np.isfinite(g).sum()), 1)


class FitApplyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write_history(self, cycles, wet_bias=1.4, wet_steps=None):
        rng = np.random.default_rng(7)
        blat, blon = q.box_axes()
        shape = (len(blat), len(blon))
        for k in range(cycles):
            init = NOW - dt.timedelta(hours=12 * (k + 2))
            arch = q.ForecastArchive("aifs", init, self.dir)
            full = np.zeros((len(LATS), len(LONS)))
            rs, cs = q.box_slices(LATS, LONS)
            for step in p.STEPS:
                valid = init + dt.timedelta(hours=step)
                path = self.dir / "obs" / (valid.strftime("%Y%m%d%H") + ".npz")
                if path.exists():
                    with np.load(path) as z:
                        obs = z["obs_mm"]
                else:
                    wet = 0.3 if wet_steps is None or step in wet_steps else 0.0
                    obs = np.where(rng.random(shape) < wet, rng.gamma(0.8, 6.0, shape), 0.0).astype("<f4")
                    obs[:3] = np.nan
                    q._save_npz(path, obs_mm=obs)
                full[rs, cs] = np.nan_to_num(obs) * wet_bias
                arch.add(step, full.copy(), LATS, LONS)
            arch.save()

    def test_insufficient_cases_stay_uncalibrated(self):
        self.write_history(3, wet_steps={60, 120, 180, 240})   # one storm's worth of wet periods per bin
        table = q.fit("aifs", NOW, self.dir)
        self.assertTrue(all(b["map"] is None for b in table["bins"].values()))
        self.assertIsNone(q.load("aifs", self.dir))
        self.assertIsNone(q.load("aigfs", self.dir))   # no table at all

    def test_fit_removes_wet_bias_and_scales_snow(self):
        self.write_history(12)
        table = q.fit("aifs", NOW, self.dir)
        self.assertTrue(all(b["map"] for b in table["bins"].values()))
        self.assertAlmostEqual(table["bins"]["0"]["bias_ratio"], 1.4, delta=0.03)
        cal = q.load("aifs", self.dir)
        tp = np.full((len(LATS), len(LONS)), 10.0)
        sf = tp * 0.5
        out, sf2, applied = cal.apply(12, tp, sf, LATS, LONS)
        self.assertTrue(applied)
        r, c = int(np.flatnonzero(LATS == 44.0)[0]), int(np.flatnonzero(LONS == -71.0)[0])
        self.assertAlmostEqual(out[r, c], 10 / 1.4, delta=0.6)
        self.assertEqual(out[0, 0], 10.0)                       # far outside the box: raw
        np.testing.assert_allclose(sf2, out * 0.5, rtol=1e-6)   # snow share kept
        self.assertEqual(cal.apply(300, tp, sf, LATS, LONS)[2], False)

    def test_prune(self):
        old = NOW - dt.timedelta(days=q.KEEP_DAYS + 1)
        q._save_npz(self.dir / "obs" / (old.strftime("%Y%m%d%H") + ".npz"), obs_mm=np.zeros(1))
        q._save_npz(self.dir / "obs" / (NOW.strftime("%Y%m%d%H") + ".npz"), obs_mm=np.zeros(1))
        self.assertEqual(q.prune(NOW, self.dir), 1)

    def test_corrupt_table_ignored(self):
        (self.dir / "tables").mkdir()
        (self.dir / "tables" / "qpf_aifs.json").write_text("{not json")
        self.assertIsNone(q.load("aifs", self.dir))


class SeedAndRebuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.live, self.seed = Path(self.tmp.name) / "calib", Path(self.tmp.name) / "seed"
        table = {"fitted_utc": "2026-12-20T00:00:00+00:00", "window": "60 days", "region": {}, "bins": {
            "0": {"map": {"fcst_mm": [0, 4, 16], "obs_mm": [0, 2, 8], "top_ratio": 0.5}}}}
        (self.seed / "tables").mkdir(parents=True)
        (self.seed / "tables" / "qpf_aifs.json").write_text(json.dumps(table))

    def test_seed_used_when_live_missing_or_empty(self):
        with patch.object(q, "CALIB_DIR", self.live), patch.object(q, "SEED_DIR", self.seed):
            self.assertIsNotNone(q.load("aifs"))
            (self.live / "tables").mkdir(parents=True)
            (self.live / "tables" / "qpf_aifs.json").write_text(json.dumps(
                {"fitted_utc": "x", "window": "60 days", "region": {}, "bins": {"0": {"map": None}}}))
            self.assertEqual(q.load("aifs").table["fitted_utc"], "2026-12-20T00:00:00+00:00")
            self.assertIsNone(q.load("aifs", self.live))   # explicit directory: no seed fallback

    def test_rebuild_only_when_uncalibrated_and_flag_set(self):
        cached = {"id": "20261220_00z", "cycle": "00Z", "init_time_utc": "2026-12-20T00:00:00+00:00", "schema_version": 8}
        init = dt.datetime(2026, 12, 20, tzinfo=dt.timezone.utc)
        for flag, entry, expect in ((True, cached, True), (False, cached, False),
                                    (True, dict(cached, qpf_calibration={"method": "x"}), False)):
            with patch.object(p, "latest_valid_cycle", return_value=entry), \
                    patch.object(p, "publish_single_cycle"), \
                    patch.object(p.qpf_calibration, "load", return_value=object()), \
                    patch.object(p, "discover_latest_available_run", return_value=(init, "ecmwf", None)) as disc, \
                    patch.object(p, "generate_cycle", return_value=True) as gen:
                p.update_latest(None, init + dt.timedelta(hours=8), Path(self.tmp.name), {}, rebuild_uncalibrated=flag)
                self.assertEqual(disc.call_args.kwargs["newer_than"] < init, expect)
                self.assertEqual(gen.call_args.kwargs.get("force", False), expect)


class PipelineWiringTests(unittest.TestCase):
    """generate_cycle archives raw QPF, applies the table and publishes the raw field."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.docs = self.root / "docs"; (self.docs / "data").mkdir(parents=True)

    def run_cycle(self, calibrator):
        run = dt.datetime(2026, 12, 18, 12, tzinfo=dt.timezone.utc)
        lats, lons = np.array([44.0, 43.75]), np.array([-71.0, -70.75])
        grid = (lons, lats, 0.25, 0.25)
        seen = []

        def reader(client, run_dt, step, channel, grid_in=None):
            meta = {"units": "kg m**-2", "step_type": "accum", "start_step": max(step - 6, 0), "end_step": step}
            fields = {"zs": np.zeros((2, 2))}
            if step:
                fields["tp"] = (np.full((2, 2), 8.0), meta)
            return fields, grid, "ecmwf"

        def interval(prev, d, prev_probs, tp, sf):
            seen.append(tp.copy())
            a = {k: np.zeros((2, 2), np.uint8 if v[1] == "uint8" else np.float32)
                 for k, v in p.FIELDS.items() if k not in p.OPTIONAL_FIELDS}
            a["precip_6h_in"] = np.asarray(tp * p.MM_TO_IN, "<f4")
            return a, "test", None

        class Client:
            total_bytes = 0; total_requests = 0

        archive_dir = self.root / "calib"
        with patch.object(p, "read_step", reader), patch.object(p, "diagnose", lambda f: {"has_omega": True}), \
                patch.object(p, "endpoint_probs", lambda d, s=None: (None, None)), \
                patch.object(p, "interval_products", interval), \
                patch.object(p.qpf_calibration, "load", lambda model: calibrator), \
                patch.object(p.qpf_calibration, "CALIB_DIR", archive_dir), \
                patch.object(p, "MODEL", "aifs"):
            self.assertTrue(p.generate_cycle(Client(), run, "ecmwf", self.docs, p.load_manifest(self.docs / "data/manifest.json")))
        return seen, archive_dir, json.loads((self.docs / "data/manifest.json").read_text())

    def frame(self, manifest, step):
        e = manifest["cycles"][0]
        with zipfile.ZipFile(self.docs / e["files"][str(step)]) as z:
            return json.loads(z.read("header.json")), z

    def test_without_table_raw_passthrough_and_archive(self):
        seen, archive_dir, m = self.run_cycle(None)
        self.assertTrue(all(np.all(s == 8.0) for s in seen))
        self.assertIsNone(m["cycles"][0]["qpf_calibration"])
        h, _ = self.frame(m, 6)
        self.assertNotIn("precip_6h_raw_in", h["fields"])
        # grid lacks the full box, so nothing is archived and the run still succeeds
        self.assertFalse(list(archive_dir.glob("fcst/*/*.npz")))

    def test_with_table_calibrated_and_raw_published(self):
        table = {"fitted_utc": "2026-12-18T00:00:00+00:00", "window": "60 days by init",
                 "region": {**q.BOX, "taper_deg": q.TAPER_DEG},
                 "bins": {"0": {"map": {"fcst_mm": [0, 4, 16], "obs_mm": [0, 2, 8], "top_ratio": 0.5}}}}
        seen, _, m = self.run_cycle(q.Calibrator("aifs", table))
        self.assertAlmostEqual(float(seen[0][0, 0]), 4.0, places=5)   # F006 is in bin 0 -> halved
        self.assertTrue(np.all(seen[-1] == 8.0))                       # F240 bin has no map -> raw
        self.assertEqual(m["cycles"][0]["qpf_calibration"]["steps"], list(range(6, 49, 6)))
        h, _ = self.frame(m, 6)
        self.assertIn("precip_6h_raw_in", h["fields"])
        self.assertEqual(h["qpf_calibration"]["method"], "stage4_quantile_map_6h")
        self.assertIsNone(self.frame(m, 240)[0]["qpf_calibration"])


if __name__ == "__main__":
    unittest.main()
