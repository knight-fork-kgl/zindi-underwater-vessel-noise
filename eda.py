"""Compare test windows vs pure background windows on simple energy statistics."""
import glob
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, "work")
from calibrate import load_windows, BANDS

def stats(Xdb):
    P = 10 ** (np.nan_to_num(Xdb, nan=-np.inf) / 10.0)
    P = np.where(np.isfinite(Xdb), P, 0.0)
    tot = P.sum(axis=(1, 2))
    per_min = P.sum(axis=2)  # (n,15)
    top1 = per_min.max(axis=1) / np.maximum(tot, 1e-30)
    top3 = np.sort(per_min, axis=1)[:, -3:].sum(axis=1) / np.maximum(tot, 1e-30)
    # per-band: max minute / median minute energy
    med = np.median(P, axis=1)
    peak_ratio = (P.max(axis=1) / np.maximum(med, 1e-30))
    return top1, top3, np.log10(peak_ratio).mean(axis=1)

test = pd.read_csv("Test.csv")
cols = [c for c in test.columns if c != "ID"]
Xt = test[cols].to_numpy(float).reshape(-1, 15, 25)
paths = sorted(glob.glob("work/acoustics/*.parquet"))
small = [p for p in paths if any(s in p for s in ("03_", "06_", "10_", "04_"))]
wins = np.array(load_windows(small, 300))
for name, X in (("test", Xt), ("background", wins)):
    t1, t3, pr = stats(X)
    print(f"{name:10s} n={len(X)} top1min share: mean={t1.mean():.3f} p50={np.median(t1):.3f} | top3: mean={t3.mean():.3f} | log10 peak/med per band: mean={pr.mean():.2f}")
print("test missing frac:", float((~np.isfinite(Xt)).mean()), "bg missing frac:", float((~np.isfinite(wins)).mean()))
