"""Train a share regressor on synthetic mixtures (real backgrounds + simulated passages).
Passage families: gaussian bump / trapezoid / ramp / double bump.
Spectra: tilted, low-freq-emphasis, or smoothed-random. Envelope family and station
can be held out for honest evaluation. Features are window-level energy statistics.
Usage: .venv/bin/python train_synth.py [predict]  -> writes out/submission_v2_synth.csv
"""
import glob, sys
import numpy as np
import pandas as pd
import sys as _s
_s.path.insert(0, "work")
from calibrate import load_windows, BANDS

rng = np.random.default_rng(7)
FREQS = np.array([float(b.split("_")[1]) for b in BANDS])

def envelope(kind):
    m = np.arange(15)
    if kind == "gauss":
        c, w = rng.uniform(2, 12), rng.uniform(0.7, 3.2)
        e = np.exp(-0.5 * ((m - c) / w) ** 2)
    elif kind == "trap":
        a, b = sorted(rng.uniform(0, 14, 2))
        e = np.clip(np.minimum(m - a + 1, b - m + 1), 0, 1) * 1.0
        e = np.maximum(e, 0)
    elif kind == "ramp":
        c = rng.uniform(4, 10)
        e = 1 / (1 + np.exp(-(m - c) / rng.uniform(0.8, 2.0)))
        if rng.random() < 0.5:
            e = e[::-1]
    else:  # double
        e = np.zeros(15)
        for _ in range(2):
            c, w = rng.uniform(1, 13), rng.uniform(0.6, 1.8)
            e += np.exp(-0.5 * ((m - c) / w) ** 2) * rng.uniform(0.5, 1)
    return e / max(e.max(), 1e-9)

def spectrum(kind):
    b = np.arange(25)
    if kind == "tilt":
        s_db = rng.uniform(-2.0, 0.3) * (b - 8) / 5.0 + rng.normal(0, 1.2, 25)
    elif kind == "lowfreq":
        peak = rng.uniform(1, 6)
        s_db = -np.abs(b - peak) * rng.uniform(0.5, 1.4) + rng.normal(0, 1.0, 25)
    else:  # smooth random
        s_db = np.convolve(rng.normal(0, 3.5, 25), np.ones(5) / 5, mode="same")
    return 10 ** (s_db / 10.0)

def make_mixture2(bg_db, share):
    P = 10 ** (bg_db / 10.0)
    env = envelope(rng.choice(["gauss", "trap", "ramp", "double"]))
    spec = spectrum(rng.choice(["tilt", "lowfreq", "smooth"]))
    add_unit = env[:, None] * spec[None, :]
    scale = (share / (1 - share)) * P.sum() / add_unit.sum()
    M = P + scale * add_unit
    return 10 * np.log10(M)

def features(Xdb):
    """Xdb (15,25) with NaN -> feature vector (handles one window)."""
    P = 10 ** (Xdb / 10.0)
    fin = np.isfinite(P)
    P0 = np.where(fin, P, np.nan)
    tot = np.nansum(np.where(fin, P, 0.0))
    feats = {}
    per_min = np.where(fin, P, 0.0).sum(axis=1)
    pm = per_min / max(tot, 1e-30)
    feats["top1"] = pm.max(); feats["top3"] = np.sort(pm)[-3:].sum()
    feats["min_ent"] = float(-(pm[pm > 0] * np.log(pm[pm > 0])).sum())
    med = np.nanmedian(P0, axis=0)
    for q, a in ((50, 1.0), (50, 2.0), (25, 2.0), (10, 2.0)):
        B = np.nanpercentile(P0, q, axis=0) * a
        ex = np.where(fin, np.clip(P - B[None, :], 0, None), 0.0).sum() / max(tot, 1e-30)
        feats[f"ex_q{q}_a{a}"] = ex
    for gi, (lo, hi) in enumerate(((0, 8), (8, 17), (17, 25))):
        Pg = P[:, lo:hi]; fg = fin[:, lo:hi]
        Bg = np.nanmedian(np.where(fg, Pg, np.nan), axis=0)
        exg = np.where(fg, np.clip(Pg - Bg[None, :], 0, None), 0.0).sum() / max(np.where(fg, Pg, 0.0).sum(), 1e-30)
        feats[f"ex_g{gi}"] = exg
        feats[f"lvl_g{gi}"] = float(np.log10(np.nanmean(np.where(fg, Pg, np.nan)) + 1e-30))
    peak_med = np.nanmax(P0, axis=0) / np.maximum(med, 1e-30)
    feats["peakmed_mean"] = float(np.nanmean(np.log10(peak_med)))
    feats["peakmed_max"] = float(np.nanmax(np.log10(peak_med)))
    med_db = 10 * np.log10(np.maximum(med, 1e-30))
    feats["tilt"] = float(np.polyfit(np.log10(FREQS), med_db, 1)[0])
    feats["lvl_tot"] = float(np.log10(tot))
    feats["miss"] = float((~fin).mean())
    # minutes above their band medians coherently: count bands exceeding +6dB per minute, max/mean
    above = (Xdb > (10 * np.log10(np.maximum(med, 1e-30)))[None, :] + 6) & fin
    feats["above_max"] = float(above.sum(axis=1).max())
    feats["above_mean"] = float(above.sum(axis=1).mean())
    return feats

def build_cases(wins, n_per=2):
    rows, ys = [], []
    for w in wins:
        for _ in range(n_per):
            s = float(rng.uniform(0, 0.95))
            mix = make_mixture2(w, s)
            rows.append(features(mix)); ys.append(s)
    return pd.DataFrame(rows), np.array(ys)

def main():
    paths = sorted(glob.glob("work/acoustics/*.parquet"))
    train_paths = [p for p in paths if not any(s in p for s in ("01_", "13_"))]
    hold_paths = [p for p in paths if any(s in p for s in ("01_", "13_"))]
    wins_tr = load_windows(train_paths, 900)
    wins_ho = load_windows(hold_paths, 250)
    print("train windows", len(wins_tr), "holdout-station windows", len(wins_ho))
    Xtr, ytr = build_cases(wins_tr, 2)
    Xho, yho = build_cases(wins_ho, 2)
    from lightgbm import LGBMRegressor
    from sklearn.metrics import mean_squared_error
    m = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, subsample=0.9,
                      colsample_bytree=0.9, random_state=42, n_jobs=4)
    m.fit(Xtr, ytr)
    for name, X, y in (("synth-random", Xtr, ytr), ("synth-holdout-stations", Xho, yho)):
        p = np.clip(m.predict(X), 0, 1)
        rmse = float(np.sqrt(mean_squared_error(y, p)))
        const = float(np.sqrt(mean_squared_error(y, np.full_like(y, ytr.mean()))))
        print(f"{name}: RMSE={rmse:.4f} (const {const:.4f})")
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        test = pd.read_csv("Test.csv")
        cols = [c for c in test.columns if c != "ID"]
        Xt = test[cols].to_numpy(float).reshape(len(test), 15, 25)
        F = pd.DataFrame([features(x) for x in Xt])
        raw = np.clip(m.predict(F), 0, 1)
        # shrink toward the synthetic mean to hedge passage-model mismatch
        pred = 0.75 * raw + 0.25 * float(ytr.mean())
        sample = pd.read_csv("sample_submission.csv")
        out = pd.DataFrame({"ID": sample["ID"], "share_added_vessel": np.clip(pred, 0, 1)})
        # score: evidence = max-minute excess share from the raw window estimator
        sys.path.insert(0, "work")
        from estimate import estimate as _e  # noqa - not used; score computed below
        P = 10 ** (Xt / 10.0); fin = np.isfinite(P)
        B = np.nanpercentile(np.where(fin, P, np.nan), 50, axis=1, keepdims=True)
        added = np.where(fin, np.clip(P - B, 0, None), 0.0)
        per_min = added.sum(axis=2) / np.maximum(np.where(fin, P, 0.0).sum(axis=2), 1e-30)
        out["score_added_vessel"] = np.clip(per_min.max(axis=1), 0, 1)
        out = out[["ID", "share_added_vessel", "score_added_vessel"]]
        out.to_csv("out/submission_v2_synth.csv", index=False)
        print("wrote out/submission_v2_synth.csv share mean", float(out.share_added_vessel.mean()),
              "median", float(out.share_added_vessel.median()))

if __name__ == "__main__":
    main()
