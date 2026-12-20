#!/usr/bin/env python3
"""Rolling quantile-mapping calibration of AIFS / AIGFS 6-hour QPF against NCEP Stage IV.

How it works
  1. Every forecast cycle the pipeline archives its raw 6-hour QPF over a Northeast box
     (calib/fcst/<model>/<cycle>.npz, tenths of mm).
  2. `fetch-obs` pulls Stage IV 6-hour analyses (NOMADS pcpanl, HRAP ~4.7 km) and averages
     them onto the same 0.25 deg cells (calib/obs/<YYYYMMDDHH>.npz).
  3. `fit` pairs forecast and observed amounts at matching valid times over the last
     WINDOW_DAYS days and builds one quantile map per model and lead-time bin
     (calib/tables/qpf_<model>.json). Mapping is distributional (CDF matching), so timing
     and placement errors do not enter it; it corrects how often each amount is forecast.
  4. The pipeline applies the map to each 6-hour interval inside the box, fading to the raw
     model over TAPER_DEG outside it, and scales native snowfall water by the same ratio.

Safeguards: a bin with too few wet cases stays uncalibrated (identity); above the highest
fitted quantile the top correction is carried linearly rather than extrapolated; mapped
amounts are kept within RATIO_LIMITS of raw. Nothing here can stop a forecast run: any
error leaves the raw QPF in place.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

log = logging.getLogger("qpf_calibration")

ROOT = Path(__file__).resolve().parents[1]
CALIB_DIR = Path(os.environ.get("QPF_CALIB_DIR", ROOT / "calib"))
# Committed back-fill (scripts/qpf_backfill.py: archived runs vs MRMS Pass 2). Read alongside CALIB_DIR
# so tables exist from day one; it ages out of the rolling window on its own and is never pruned.
SEED_DIR = ROOT / "calib_seed"
# Verification box (cell centres on the 0.25 deg model grid): NY/PA north through New England.
BOX = {"lat_max": 48.0, "lat_min": 40.0, "lon_min": -80.0, "lon_max": -66.5}
RES = 0.25
TAPER_DEG = 3.0                       # calibration fades to raw over this distance outside BOX
LEAD_BINS = ((6, 48), (54, 120), (126, 240))   # interval end step (h), inclusive
WINDOW_DAYS = 60                      # rolling fit window (by forecast init)
KEEP_DAYS = WINDOW_DAYS + 12          # prune archives older than this
PROB_LEVELS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.91, 0.93, 0.95, 0.96, 0.97,
               0.98, 0.985, 0.99, 0.993, 0.995, 0.997, 0.998)
WET_MM = 2.5                          # an observed "wet" 6-h cell
MIN_WET_PAIRS = 1500                  # observed wet cells needed per bin
MIN_WET_TIMES = 12                    # distinct 6-h periods (~3+ storms) with >= 5% of the box wet
RATIO_LIMITS = (0.25, 3.0)            # mapped/raw kept in this range for raw >= 1 mm
TOP_RATIO_LIMITS = (0.5, 2.0)         # slope used above the highest fitted quantile
OBS_LAG_H = 30                        # Stage IV periods must have ended this long ago (late RFC data)
OBS_LOOKBACK_DAYS = 7                 # NOMADS pcpanl keeps about a week
STAGE4_URL = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/pcpanl/prod/pcpanl.{d}/st4_conus.{d}{h}.06h.grb2"
MIN_HRAP_POINTS = 10                  # Stage IV points needed to fill one 0.25 deg cell (~25 expected)


# ---------------------------------------------------------------- box geometry
def box_axes():
    lats = np.round(np.arange(BOX["lat_max"], BOX["lat_min"] - RES / 2, -RES), 4)
    lons = np.round(np.arange(BOX["lon_min"], BOX["lon_max"] + RES / 2, RES), 4)
    return lats, lons


def box_slices(lat: np.ndarray, lon: np.ndarray) -> Optional[Tuple[slice, slice]]:
    """Row/column slices of BOX in a regular grid (lats descending); None if the grid differs."""
    blat, blon = box_axes()
    try:
        r0 = int(np.flatnonzero(np.isclose(lat, blat[0]))[0])
        c0 = int(np.flatnonzero(np.isclose(lon, blon[0]))[0])
    except IndexError:
        return None
    rs, cs = slice(r0, r0 + len(blat)), slice(c0, c0 + len(blon))
    if not (np.allclose(lat[rs], blat) and np.allclose(lon[cs], blon)):
        return None
    return rs, cs


def taper_weights(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """1 inside BOX, falling linearly to 0 at TAPER_DEG outside it (2-D, lats x lons)."""
    dlat = np.maximum(np.maximum(BOX["lat_min"] - lat, lat - BOX["lat_max"]), 0)
    dlon = np.maximum(np.maximum(BOX["lon_min"] - lon, lon - BOX["lon_max"]), 0)
    wy = np.clip(1 - dlat / TAPER_DEG, 0, 1)
    wx = np.clip(1 - dlon / TAPER_DEG, 0, 1)
    return wy[:, None] * wx[None, :]


def lead_bin(step: int) -> Optional[int]:
    for i, (a, b) in enumerate(LEAD_BINS):
        if a <= step <= b:
            return i
    return None


def _atomic_write(path: Path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=path.suffix + ".tmp")
    os.close(fd)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _save_npz(path: Path, **arrays):
    def w(tmp):
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
    _atomic_write(path, w)


def _to_tenths(mm: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.nan_to_num(mm, nan=0) * 10), 0, 65534).astype("<u2")


# ---------------------------------------------------------------- quantile map
class QuantileMap:
    """Monotone piecewise-linear map from forecast to observed amounts (mm)."""

    def __init__(self, fq, oq, top_ratio):
        self.fq = np.asarray(fq, float)
        self.oq = np.asarray(oq, float)
        self.top_ratio = float(top_ratio)

    @classmethod
    def fit(cls, fcst: np.ndarray, obs: np.ndarray) -> "QuantileMap":
        fq = np.quantile(fcst, PROB_LEVELS)
        oq = np.quantile(obs, PROB_LEVELS)
        # Knots start at (0, 0); keep strictly increasing forecast knots and non-decreasing obs.
        kf, ko = [0.0], [0.0]
        for f, o in zip(fq, oq):
            if f > kf[-1] + 0.05:
                kf.append(float(f)); ko.append(float(max(o, ko[-1])))
        top = ko[-1] / kf[-1] if kf[-1] > 0 else 1.0
        return cls(kf, ko, float(np.clip(top, *TOP_RATIO_LIMITS)))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        if len(self.fq) < 2:
            return x.copy()
        y = np.interp(x, self.fq, self.oq)
        above = x > self.fq[-1]
        y = np.where(above, self.oq[-1] + (x - self.fq[-1]) * self.top_ratio, y)
        y = np.minimum(y, x * RATIO_LIMITS[1])
        y = np.where(x >= 1.0, np.maximum(y, x * RATIO_LIMITS[0]), y)
        return np.maximum(y, 0)

    def to_json(self):
        return {"fcst_mm": [round(v, 2) for v in self.fq], "obs_mm": [round(v, 2) for v in self.oq],
                "top_ratio": round(self.top_ratio, 3)}

    @classmethod
    def from_json(cls, d):
        return cls(d["fcst_mm"], d["obs_mm"], d["top_ratio"])


class Calibrator:
    """Applies a model's fitted tables to full-domain 6-hour grids."""

    def __init__(self, model: str, table: dict):
        self.model = model
        self.table = table
        self.maps: Dict[int, QuantileMap] = {
            int(k): QuantileMap.from_json(v["map"]) for k, v in table["bins"].items() if v.get("map")}
        self._w = None

    def summary(self) -> dict:
        return {"method": "stage4_quantile_map_6h", "fitted_utc": self.table["fitted_utc"],
                "window": self.table["window"], "region": self.table["region"],
                "lead_bins_h": [list(LEAD_BINS[k]) for k in sorted(self.maps)]}

    def apply(self, step: int, tp: np.ndarray, sf: Optional[np.ndarray], lat: np.ndarray, lon: np.ndarray):
        """Returns (tp, sf, applied). sf keeps its share of tp."""
        b = lead_bin(step)
        if b is None or b not in self.maps:
            return tp, sf, False
        if self._w is None or self._w.shape != tp.shape:
            self._w = taper_weights(np.asarray(lat), np.asarray(lon))
        w = self._w
        mapped = self.maps[b](tp)
        out = w * mapped + (1 - w) * tp
        if sf is not None:
            ratio = np.divide(out, tp, out=np.ones_like(tp), where=tp > 0)
            sf = np.minimum(sf * ratio, out)
        return out, sf, True


def load(model: str, calib_dir: Path = None) -> Optional[Calibrator]:
    """Live table if it calibrates anything, else the committed seed table (default dirs only)."""
    cal = _load_one(model, (calib_dir or CALIB_DIR) / "tables" / f"qpf_{model}.json")
    if cal is None and calib_dir is None and SEED_DIR != CALIB_DIR:
        cal = _load_one(model, SEED_DIR / "tables" / f"qpf_{model}.json")
        if cal is not None:
            log.info("Using committed seed QPF calibration for %s (fitted %s)", model, cal.table["fitted_utc"])
    return cal


def _load_one(model: str, path: Path) -> Optional[Calibrator]:
    try:
        table = json.loads(path.read_text())
        cal = Calibrator(model, table)
    except FileNotFoundError:
        log.info("No QPF calibration table for %s yet (collecting); QPF uncalibrated", model)
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("Ignoring unreadable QPF calibration table %s: %s", path, exc)
        return None
    if not cal.maps:
        log.info("QPF calibration for %s: not enough cases yet; QPF uncalibrated", model)
        return None
    return cal


# ---------------------------------------------------------------- forecast archive
class ForecastArchive:
    """Collects a cycle's raw 6-hour QPF inside BOX; save() after the cycle publishes."""

    def __init__(self, model: str, run_dt: dt.datetime, calib_dir: Path = None):
        self.model, self.run_dt = model, run_dt
        self.dir = (calib_dir or CALIB_DIR) / "fcst" / model
        self.steps: List[int] = []
        self.data: List[np.ndarray] = []
        self.slices = None
        self.ok = True

    def add(self, step: int, tp_mm: np.ndarray, lat: np.ndarray, lon: np.ndarray):
        if not self.ok:
            return
        if self.slices is None:
            self.slices = box_slices(np.asarray(lat), np.asarray(lon))
            if self.slices is None:
                log.warning("Model grid does not contain the calibration box; not archiving QPF")
                self.ok = False
                return
        rs, cs = self.slices
        self.steps.append(int(step))
        self.data.append(_to_tenths(tp_mm[rs, cs]))

    def save(self):
        if not self.ok or not self.steps:
            return None
        path = self.dir / (self.run_dt.strftime("%Y%m%d%H") + ".npz")
        steps, data = np.array(self.steps, "<i2"), np.stack(self.data)
        _save_npz(path, steps=steps, qpf_tenths_mm=data)
        log.info("Archived raw QPF for calibration: %s (%d steps)", path.name, len(steps))
        return path


# ---------------------------------------------------------------- Stage IV
def regrid_stage4(values, lats, lons, missing=9999.0) -> np.ndarray:
    """Average Stage IV points into BOX cells (nearest cell centre); NaN where under-sampled."""
    blat, blon = box_axes()
    v = np.asarray(values, float)
    lons = (np.asarray(lons, float) + 180) % 360 - 180
    r = np.rint((blat[0] - np.asarray(lats, float)) / RES).astype(int)
    c = np.rint((lons - blon[0]) / RES).astype(int)
    ok = (r >= 0) & (r < len(blat)) & (c >= 0) & (c < len(blon)) & np.isfinite(v) & (v != missing) & (v >= 0)
    idx = r[ok] * len(blon) + c[ok]
    n = len(blat) * len(blon)
    s = np.bincount(idx, weights=v[ok], minlength=n)
    k = np.bincount(idx, minlength=n)
    out = np.where(k >= MIN_HRAP_POINTS, s / np.maximum(k, 1), np.nan)
    return out.reshape(len(blat), len(blon))


def decode_stage4(raw: bytes) -> np.ndarray:
    import eccodes
    h = eccodes.codes_new_from_message(raw)
    try:
        if eccodes.codes_get(h, "stepRange") not in ("0-6", "6"):
            raise ValueError(f"Not a 6-hour accumulation: {eccodes.codes_get(h, 'stepRange')}")
        vals = eccodes.codes_get_values(h)
        lats = eccodes.codes_get_array(h, "latitudes")
        lons = eccodes.codes_get_array(h, "longitudes")
        missing = eccodes.codes_get(h, "missingValue")
    finally:
        eccodes.codes_release(h)
    return regrid_stage4(vals, lats, lons, missing)


def fetch_obs(now: dt.datetime, calib_dir: Path = None, session=None) -> int:
    """Download any missing Stage IV 6-hour periods in the lookback window. Returns count added."""
    import requests
    session = session or requests.Session()
    obs_dir = (calib_dir or CALIB_DIR) / "obs"
    newest = (now - dt.timedelta(hours=OBS_LAG_H)).replace(minute=0, second=0, microsecond=0)
    newest -= dt.timedelta(hours=newest.hour % 6)
    added = 0
    t = newest
    while t >= now - dt.timedelta(days=OBS_LOOKBACK_DAYS):
        path = obs_dir / (t.strftime("%Y%m%d%H") + ".npz")
        if not path.exists():
            url = STAGE4_URL.format(d=t.strftime("%Y%m%d"), h=t.strftime("%H"))
            try:
                r = session.get(url, timeout=60, headers={"User-Agent": "aigfs-aifs-winterwx-viewer qpf-calibration"})
                if r.status_code == 404:
                    log.info("Stage IV %s not on NOMADS", t.strftime("%Y%m%d%H"))
                else:
                    r.raise_for_status()
                    grid = decode_stage4(r.content)
                    _save_npz(path, obs_mm=grid.astype("<f4"))
                    added += 1
            except Exception as exc:  # one bad file never stops the rest
                log.warning("Stage IV %s skipped: %s", t.strftime("%Y%m%d%H"), exc)
        t -= dt.timedelta(hours=6)
    log.info("Stage IV: %d new 6-hour analyses", added)
    return added


# ---------------------------------------------------------------- fit
def _init_of(path: Path) -> dt.datetime:
    return dt.datetime.strptime(path.stem, "%Y%m%d%H").replace(tzinfo=dt.timezone.utc)


def collect_pairs(model: str, now: dt.datetime, calib_dir: Path = None):
    """{bin: (fcst list, obs list, wet-period set)} from archived forecasts and observed QPE.

    With the default directory the committed seed is read too; live files win on name clashes
    (live truth is Stage IV, seed truth MRMS Pass 2)."""
    base = calib_dir or CALIB_DIR
    dirs = [base] + ([SEED_DIR] if calib_dir is None and SEED_DIR != base else [])
    fcst_files = {}
    for d in reversed(dirs):
        for path in (d / "fcst" / model).glob("*.npz"):
            fcst_files[path.name] = path
    pairs = {b: ([], [], set()) for b in range(len(LEAD_BINS))}
    obs_cache: Dict[str, Optional[np.ndarray]] = {}
    nf = 0
    for _, path in sorted(fcst_files.items()):
        init = _init_of(path)
        if init < now - dt.timedelta(days=WINDOW_DAYS):
            continue
        try:
            with np.load(path) as z:
                steps, qpf = z["steps"], z["qpf_tenths_mm"].astype(float) / 10
        except Exception as exc:
            log.warning("Skipping unreadable %s: %s", path, exc)
            continue
        nf += 1
        for step, f in zip(steps, qpf):
            b = lead_bin(int(step))
            if b is None:
                continue
            key = (init + dt.timedelta(hours=int(step))).strftime("%Y%m%d%H")
            if key not in obs_cache:
                op = next((d / "obs" / f"{key}.npz" for d in dirs if (d / "obs" / f"{key}.npz").exists()), base / "obs" / f"{key}.npz")
                try:
                    with np.load(op) as z:
                        obs_cache[key] = z["obs_mm"].astype(float)
                except FileNotFoundError:
                    obs_cache[key] = None
                except Exception as exc:
                    log.warning("Skipping unreadable %s: %s", op, exc)
                    obs_cache[key] = None
            o = obs_cache[key]
            if o is None or o.shape != f.shape:
                continue
            m = np.isfinite(o)
            if not m.any():
                continue
            pairs[b][0].append(f[m]); pairs[b][1].append(o[m])
            if np.mean(o[m] >= WET_MM) >= 0.05:
                pairs[b][2].add(key)
    return pairs, nf


def fit(model: str, now: dt.datetime, calib_dir: Path = None) -> dict:
    base = calib_dir or CALIB_DIR
    pairs, nfiles = collect_pairs(model, now, calib_dir)   # default dir also reads the seed
    bins = {}
    for b, (fl, ol, wet_times) in pairs.items():
        f = np.concatenate(fl) if fl else np.zeros(0)
        o = np.concatenate(ol) if ol else np.zeros(0)
        n_wet = int(np.sum(o >= WET_MM))
        info = {"lead_h": list(LEAD_BINS[b]), "pairs": int(f.size), "obs_wet_cells": n_wet,
                "wet_periods": len(wet_times), "map": None}
        if f.size:
            info["bias_ratio"] = round(float(f.sum() / o.sum()), 3) if o.sum() > 0 else None
            info["fcst_wet_freq"] = round(float(np.mean(f >= WET_MM)), 4)
            info["obs_wet_freq"] = round(float(np.mean(o >= WET_MM)), 4)
        if n_wet >= MIN_WET_PAIRS and len(wet_times) >= MIN_WET_TIMES:
            info["map"] = QuantileMap.fit(f, o).to_json()
        bins[str(b)] = info
    table = {"model": model, "fitted_utc": now.replace(microsecond=0).isoformat(),
             "window": f"{WINDOW_DAYS} days", "forecast_cycles": nfiles,
             "region": {**BOX, "taper_deg": TAPER_DEG}, "truth": "NCEP Stage IV 6-h (live); MRMS MultiSensor QPE Pass 2 6-h (back-fill)",
             "min_wet_pairs": MIN_WET_PAIRS, "min_wet_periods": MIN_WET_TIMES, "bins": bins}
    path = base / "tables" / f"qpf_{model}.json"
    _atomic_write(path, lambda tmp: Path(tmp).write_text(json.dumps(table, indent=1)))
    for b, info in bins.items():
        log.info("%s lead %s h: %d pairs, %d wet cells, %d wet periods, bias %s -> %s", model, info["lead_h"],
                 info["pairs"], info["obs_wet_cells"], info["wet_periods"], info.get("bias_ratio"),
                 "calibrated" if info["map"] else "identity (too few cases)")
    return table


def prune(now: dt.datetime, calib_dir: Path = None) -> int:
    base = calib_dir or CALIB_DIR
    cutoff = now - dt.timedelta(days=KEEP_DAYS)
    n = 0
    for path in list(base.glob("fcst/*/*.npz")) + list(base.glob("obs/*.npz")):
        try:
            if _init_of(path) < cutoff:
                path.unlink(); n += 1
        except ValueError:
            continue
    log.info("Pruned %d calibration files older than %d days", n, KEEP_DAYS)
    return n


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["fetch-obs", "fit", "prune", "all"])
    p.add_argument("--models", default="aifs,aigfs")
    a = p.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    if a.command in ("fetch-obs", "all"):
        fetch_obs(now)
    if a.command in ("fit", "all"):
        for m in a.models.split(","):
            fit(m, now)
    if a.command in ("prune", "all"):
        prune(now)


if __name__ == "__main__":
    main()
