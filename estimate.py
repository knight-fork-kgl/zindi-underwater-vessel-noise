"""Underwater estimator: per-window background subtraction in linear energy.
For each test window (15 minutes x 25 bands, dB):
  background[band] = q-th percentile across minutes of that window (passage is transient,
  so most minutes are background-dominated for most bands)
  added = clip(P - B, 0); share = sum(added) / sum(P) over finite cells
  score = max over minutes of (added_minute / P_minute), clipped to [0,1] (evidence of a passage)
Parameters are calibrated ONLY on synthetic mixtures built from the unlabelled
South African background parquet (see calibrate.py), never on test inputs.
Usage: .venv/bin/python estimate.py Test.csv out.csv [q]
"""
import sys
import numpy as np
import pandas as pd

def estimate(test_csv, out_csv, q=10.0):
    test = pd.read_csv(test_csv, dtype={"ID": str})
    cols = [c for c in test.columns if c != "ID"]
    X = test[cols].to_numpy(dtype=np.float64).reshape(len(test), 15, 25)
    P = 10.0 ** (X / 10.0)
    finite = np.isfinite(P)
    P0 = np.where(finite, P, np.nan)
    B = np.nanpercentile(P0, q, axis=1, keepdims=True)  # (n,1,25)
    added = np.where(finite, np.clip(P - B, 0, None), 0.0)
    denom = np.where(finite, P, 0.0).sum(axis=(1, 2))
    share = added.sum(axis=(1, 2)) / np.maximum(denom, 1e-30)
    per_min_added = added.sum(axis=2)
    per_min_total = np.where(finite, P, 0.0).sum(axis=2)
    minute_share = per_min_added / np.maximum(per_min_total, 1e-30)
    score = minute_share.max(axis=1)
    out = pd.DataFrame({"ID": test["ID"],
                        "share_added_vessel": np.clip(share, 0, 1),
                        "score_added_vessel": np.clip(score, 0, 1)})
    out.to_csv(out_csv, index=False)
    print(f"wrote {out_csv}: {len(out)} rows, share mean={out.share_added_vessel.mean():.4f} "
          f"median={out.share_added_vessel.median():.4f} max={out.share_added_vessel.max():.4f}")
    return out

if __name__ == "__main__":
    q = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    estimate(sys.argv[1], sys.argv[2], q)
