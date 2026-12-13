"""Calibrate the background-subtraction estimator on synthetic mixtures.
Backgrounds: real 15-minute windows from the unlabelled SA parquet files.
Passage: broadband bump (gaussian envelope over minutes x tilted spectrum),
scaled in linear energy to a known true share. Estimator variants are scored
by RMSE against the true share. No test inputs are used.
"""
import glob, sys
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
BANDS = [f"TOL_{f}" for f in ["31.6","39.8","50.1","63.1","79.4","100","125.9","158.5","199.5","251.2","316.2","398.1","501.2","631","794.3","1000","1258.9","1584.9","1995.3","2511.9","3162.3","3981.1","5011.9","6309.6","7943.3"]]

def load_windows(paths, max_windows=400):
    """Windows must be truly consecutive minutes from ONE recorder/file:
    group by (recorder, src_file), require ~60s steps, dur>=55, all 25 bands finite."""
    wins = []
    for p in paths:
        df = pd.read_parquet(p, columns=["t", "dur", "recorder", "src_file"] + BANDS)
        df = df.sort_values(["recorder", "src_file", "t"])
        for _, g in df.groupby(["recorder", "src_file"], sort=False):
            A = g[BANDS].to_numpy(dtype=np.float64)
            t = g["t"].to_numpy()
            dur = g["dur"].to_numpy(dtype=np.float64)
            ok = np.isfinite(A).all(axis=1) & (dur >= 55)
            step = np.full(len(g), 60.0)
            step[1:] = (t[1:] - t[:-1]) / np.timedelta64(1, "s")
            ok[1:] &= (step[1:] >= 50) & (step[1:] <= 70)
            ok[0] = False
            run = 0
            for i in range(len(A)):
                run = run + 1 if ok[i] else 0
                if run >= 15:
                    wins.append(A[i-14:i+1].copy())
                    run = 0
                if len(wins) >= max_windows:
                    return wins
    return wins

def make_mixture(bg_db, share):
    """bg_db: (15,25) dB. Returns mixture dB and true share actually realised."""
    P = 10 ** (bg_db / 10.0)
    total_bg = P.sum()
    if share <= 0:
        return bg_db.copy(), 0.0
    centre = rng.uniform(3, 11)
    width = rng.uniform(0.8, 3.0)
    env = np.exp(-0.5 * ((np.arange(15) - centre) / width) ** 2)
    tilt = rng.uniform(-1.5, 0.5)  # dB per band-step slope in power terms below
    shape_db = tilt * (np.arange(25) - 12) / 6.0 + rng.normal(0, 1.5, 25)
    shape = 10 ** (shape_db / 10.0)
    add_unit = env[:, None] * shape[None, :]
    scale = (share / (1 - share)) * total_bg / add_unit.sum()
    M = P + scale * add_unit
    true_share = (scale * add_unit).sum() / M.sum()
    return 10 * np.log10(M), true_share

def est_percentile(Xdb, q, alpha=1.0):
    P = 10 ** (Xdb / 10.0)
    B = np.percentile(P, q, axis=0, keepdims=True) * alpha
    added = np.clip(P - B, 0, None)
    return added.sum() / P.sum()

def est_quiet_minutes(Xdb, k=5, alpha=1.0):
    P = 10 ** (Xdb / 10.0)
    tot = P.sum(axis=1)
    quiet = np.argsort(tot)[:k]
    B = P[quiet].mean(axis=0, keepdims=True) * alpha
    added = np.clip(P - B, 0, None)
    return added.sum() / P.sum()

def main():
    paths = sorted(glob.glob("work/acoustics/*.parquet")) or sorted(glob.glob("acoustics/*.parquet"))
    if not paths:
        import zipfile
        zipfile.ZipFile("South_African_Real_Acoustics.zip").extractall("work")
        paths = sorted(glob.glob("work/acoustics/*.parquet"))
    small = [p for p in paths if any(s in p for s in ("03_", "06_", "10_", "04_"))]
    wins = load_windows(small, max_windows=300)
    print("background windows:", len(wins))
    shares = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
    cases = []
    for w in wins:
        for s in shares:
            mix, true_s = make_mixture(w, s)
            cases.append((mix, true_s))
    print("cases:", len(cases))
    variants = {}
    for q in (0, 10, 25, 50):
        for alpha in (1.0, 1.5, 2.0, 3.0):
            variants[f"pct{q}_a{alpha}"] = lambda X, q=q, a=alpha: est_percentile(X, q, a)
    for k in (3, 5, 8):
        for alpha in (1.0, 1.5, 2.0):
            variants[f"quiet{k}_a{alpha}"] = lambda X, k=k, a=alpha: est_quiet_minutes(X, k, a)
    results = {}
    for name, fn in variants.items():
        errs = np.array([fn(mix) - ts for mix, ts in cases])
        results[name] = (float(np.sqrt((errs ** 2).mean())), float(errs.mean()))
    for name, (rmse, bias) in sorted(results.items(), key=lambda kv: kv[1][0]):
        print(f"{name:16s} RMSE={rmse:.4f} bias={bias:+.4f}")
    # null check: what the starter constant 0.1 would give
    errs = np.array([0.1 - ts for _, ts in cases])
    print(f"{'const0.1':16s} RMSE={np.sqrt((errs**2).mean()):.4f} bias={errs.mean():+.4f}")

if __name__ == "__main__":
    main()
