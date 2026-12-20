#!/usr/bin/env python3
"""One-time back-fill of QPF calibration cases from archived runs (no waiting for new storms).

Forecasts: AIFS Single from ECMWF's AWS open-data bucket, AIGFS from NOAA's AWS bucket
(noaa-nws-graphcastgfs-pds, same layout as NOMADS). Only the precipitation messages are read
(HTTP range requests), reduced to the calibration box and saved in qpf_calibration's format.
Truth: NOAA MRMS MultiSensor QPE 06H Pass 2 (AWS noaa-mrms-pds), averaged from 0.01 deg onto
the 0.25 deg box cells. Stage IV stays the live truth; the two are both gauge-corrected
radar QPE and agree closely at 0.25 deg over the Northeast.

  python scripts/qpf_backfill.py --start 2026-11-15 --end 2026-12-19 --out calib_seed
  python scripts/qpf_calibration.py fit   (or the workflow) then reads calib_seed as well.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import datetime as dt
import gzip
import json
import logging
import time
from pathlib import Path
import numpy as np
import requests
import qpf_calibration as q

log = logging.getLogger("qpf_backfill")
AIFS = "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"
AIGFS = "https://noaa-nws-graphcastgfs-pds.s3.amazonaws.com"
MRMS = ("https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_06H_Pass2_00.00/{d}/"
        "MRMS_MultiSensor_QPE_06H_Pass2_00.00_{d}-{h}0000.grib2.gz")
STEPS = list(range(6, 246, 6))
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "aigfs-aifs-winterwx-viewer qpf-backfill"
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))


def get(url, rng=None, tries=6):
    for i in range(tries):
        try:
            r = SESSION.get(url, timeout=60, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else None)
            if r.status_code == 404:
                return None
            if r.status_code in (200, 206):
                return r.content
        except requests.RequestException:
            pass
        time.sleep(min(30, 1.5 * 2 ** i))
    raise RuntimeError(f"Failed after {tries} tries: {url}")


def decode_box(raw):
    """GRIB2 message on a regular 0.25 deg lat/lon grid -> box values (mm)."""
    import eccodes
    h = eccodes.codes_new_from_message(raw)
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        la0, lo0 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees"), eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        dj, di = eccodes.codes_get(h, "jDirectionIncrementInDegrees"), eccodes.codes_get(h, "iDirectionIncrementInDegrees")
        scan_neg = eccodes.codes_get(h, "jScansPositively") == 0
        units = eccodes.codes_get(h, "units")
        v = eccodes.codes_get_values(h).reshape(nj, ni)
    finally:
        eccodes.codes_release(h)
    lats = la0 - dj * np.arange(nj) if scan_neg else la0 + dj * np.arange(nj)
    lons = (lo0 + di * np.arange(ni) + 180) % 360 - 180
    blat, blon = q.box_axes()
    r = [int(np.argmin(abs(lats - x))) for x in blat]
    c = [int(np.argmin(abs(lons - x))) for x in blon]
    out = v[np.ix_(r, c)].astype(float)
    if units.strip().lower() == "m":
        out *= 1000
    return out


# ---------------------------------------------------------------- forecasts
def aifs_cycle(run):
    ymd, hh = run.strftime("%Y%m%d"), run.strftime("%H")
    base = f"{AIFS}/{ymd}/{hh}z/aifs-single/0p25/oper/{ymd}{hh}0000"
    cum = {}
    for step in STEPS:
        idx = get(f"{base}-{step}h-oper-fc.index")
        if idx is None:
            return None
        rec = next((json.loads(l) for l in idx.decode().splitlines() if '"param": "tp"' in l), None)
        if rec is None:
            return None
        raw = get(f"{base}-{step}h-oper-fc.grib2", (rec["_offset"], rec["_offset"] + rec["_length"] - 1))
        cum[step] = decode_box(raw)        # tp accumulated from F000
    prev, out = 0, []
    for step in STEPS:
        out.append(np.maximum(cum[step] - prev, 0)); prev = cum[step]
    return out


def aigfs_cycle(run):
    ymd, hh = run.strftime("%Y%m%d"), run.strftime("%H")
    out = []
    for step in STEPS:
        url = f"{AIGFS}/aigfs.{ymd}/{hh}/model/atmos/grib2/aigfs.t{hh}z.sfc.f{step:03d}.grib2"
        idx = get(url + ".idx")
        if idx is None:
            return None
        lines = idx.decode().strip().splitlines()
        want = f":APCP:surface:{step - 6}-{step} hour acc fcst:"
        i = next((k for k, l in enumerate(lines) if want in l), None)
        if i is None:
            return None
        start = int(lines[i].split(":")[1])
        end = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
        raw = get(url, (start, end))
        out.append(decode_box(raw))
    return out


def backfill_cycle(model, run, out_dir):
    path = out_dir / "fcst" / model / (run.strftime("%Y%m%d%H") + ".npz")
    if path.exists():
        return "cached"
    data = (aifs_cycle if model == "aifs" else aigfs_cycle)(run)
    if data is None:
        return "missing"
    q._save_npz(path, steps=np.array(STEPS, "<i2"), qpf_tenths_mm=np.stack([q._to_tenths(a) for a in data]))
    return "ok"


# ---------------------------------------------------------------- MRMS truth
def mrms_box(raw_gz):
    import eccodes
    h = eccodes.codes_new_from_message(gzip.decompress(raw_gz))
    try:
        ni, nj = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
        la0, lo0 = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees"), eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees")
        dj, di = eccodes.codes_get(h, "jDirectionIncrementInDegrees"), eccodes.codes_get(h, "iDirectionIncrementInDegrees")
        v = eccodes.codes_get_values(h).reshape(nj, ni)
    finally:
        eccodes.codes_release(h)
    lats = la0 - dj * np.arange(nj)            # MRMS scans north to south
    lons = (lo0 + di * np.arange(ni) + 180) % 360 - 180
    blat, blon = q.box_axes()
    rr = np.rint((blat[0] - lats) / q.RES).astype(int)
    cc = np.rint((lons - blon[0]) / q.RES).astype(int)
    rk = np.flatnonzero((rr >= 0) & (rr < len(blat)))
    ck = np.flatnonzero((cc >= 0) & (cc < len(blon)))
    sub = v[rk[0]:rk[-1] + 1, ck[0]:ck[-1] + 1].astype(float)
    R, C = np.meshgrid(rr[rk[0]:rk[-1] + 1], cc[ck[0]:ck[-1] + 1], indexing="ij")
    ok = sub >= 0                               # MRMS uses -3 / -999 for no coverage
    idx = (R * len(blon) + C)[ok]
    n = len(blat) * len(blon)
    s = np.bincount(idx, weights=sub[ok], minlength=n)
    k = np.bincount(idx, minlength=n)
    need = 0.5 * (q.RES / 0.01) ** 2
    out = np.where(k >= need, s / np.maximum(k, 1), np.nan).reshape(len(blat), len(blon))
    # Keep only cells Stage IV (the live truth) also covers, so both truths verify the same area.
    cov = q.ROOT / "calib_seed" / "stage4_coverage.npy"
    if cov.exists():
        out = np.where(np.load(cov), out, np.nan)
    return out


def backfill_obs(t, out_dir):
    path = out_dir / "obs" / (t.strftime("%Y%m%d%H") + ".npz")
    if path.exists():
        return "cached"
    raw = get(MRMS.format(d=t.strftime("%Y%m%d"), h=t.strftime("%H")))
    if raw is None:
        return "missing"
    q._save_npz(path, obs_mm=mrms_box(raw).astype("<f4"))
    return "ok"


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="first init date YYYY-MM-DD")
    p.add_argument("--end", required=True, help="last init date YYYY-MM-DD")
    p.add_argument("--models", default="aifs,aigfs")
    p.add_argument("--cycles", default="00,12")
    p.add_argument("--out", default=str(q.ROOT / "calib_seed"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = Path(a.out)
    d0 = dt.datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    d1 = dt.datetime.strptime(a.end, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    runs = []
    d = d0
    while d <= d1:
        runs += [d.replace(hour=int(h)) for h in a.cycles.split(",")]
        d += dt.timedelta(days=1)
    now = dt.datetime.now(dt.timezone.utc)
    # Truth for every valid time any run reaches, up to now (MRMS Pass 2 lags ~1 h).
    times, t = [], runs[0] + dt.timedelta(hours=6)
    while t <= min(runs[-1] + dt.timedelta(hours=240), now - dt.timedelta(hours=3)):
        times.append(t); t += dt.timedelta(hours=6)
    jobs = [("obs", t) for t in times] + [(m, r) for r in runs for m in a.models.split(",")]
    counts = {}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(backfill_obs if kind == "obs" else backfill_cycle, *((x, out) if kind == "obs" else (kind, x, out))): (kind, x)
                for kind, x in jobs}
        for i, f in enumerate(cf.as_completed(futs), 1):
            kind, x = futs[f]
            try:
                res = f.result()
            except Exception as exc:
                res = "error"; log.warning("%s %s: %s", kind, x, exc)
            counts[(kind, res)] = counts.get((kind, res), 0) + 1
            if i % 25 == 0 or i == len(futs):
                log.info("%d/%d done %s", i, len(futs), dict(sorted((f"{k}:{r}", n) for (k, r), n in counts.items())))


if __name__ == "__main__":
    main()
