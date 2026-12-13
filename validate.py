"""Underwater Vessel Noise: submission validator (stdlib only).
Usage: python validate.py submission.csv [SampleSubmission.csv]
Checks: exact columns, 0-1 ranges, no NaN/empty, size <60MB, ID set matches sample if given.
"""
import csv, math, os, sys

path = sys.argv[1]
sample = sys.argv[2] if len(sys.argv) > 2 else None
assert os.path.getsize(path) < 60 * 1024 * 1024, "over 60MB"
with open(path, newline="", encoding="utf-8") as f:
    r = csv.DictReader(f)
    assert r.fieldnames == ["ID", "share_added_vessel", "score_added_vessel"], r.fieldnames
    ids = []
    for row in r:
        ids.append(row["ID"])
        for c in ("share_added_vessel", "score_added_vessel"):
            v = float(row[c])
            assert math.isfinite(v) and 0.0 <= v <= 1.0, (c, row[c])
assert len(ids) == len(set(ids)), "duplicate IDs"
if sample:
    with open(sample, newline="", encoding="utf-8") as f:
        sids = [row["ID"] for row in csv.DictReader(f)]
    assert ids == sids, "ID order/set differs from sample"
print(f"OK: {len(ids)} rows")
