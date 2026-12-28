"""Offline inspection of training-target and architecture selection with the predictions held fixed."""

from evidence import *

data = {}
z = ZipFile("run8.zip")
for test, c, parts in scenarios(z):
    if c not in ("both", "single") or test in ("equal", "exchanged"):
        continue
    rows = {}
    for pair in ("SC", "RP"):
        sel = np.hstack([next(groups(a))[1] for a in pair])
        v = np.stack([parts[k][:, sel].mean(1) for k in ("truth", "mean", "RSS")], axis=1)
        rows[pair] = np.concatenate([v.mean(0, keepdims=True), v]).tolist()
    data[test] = rows

# The first entry of each group is the cohort. Compare each winner with the separate audit.
with open(out / "joint.csv") as f:
    for r in csv.DictReader(f):
        if (
            r["test"] not in data
            or r["contrast"] not in ("single", "both")
            or r["rule"] not in ("mean", "RSS")
        ):
            continue
        pair = r["pair"]
        if r["runs"] != ("grid" if pair == "SC" else "three"):
            continue
        v = np.array(data[r["test"]][pair])
        ids = [a + "-" + j for a in pair for j in "UNM"]
        best = v[:, 0].argmin(1)
        pick = v[:, 1 if r["rule"] == "mean" else 2].argmin(1)
        assert ids[best[0]] == r["clean"] and ids[pick[0]] == r["winner"]
        assert (best[1:] != pick[1:]).sum() == int(r["wrong"])
        cost = 100 * (v[0, 0, pick[0]] / v[0, 0, best[0]] - 1)
        assert abs(cost - float(r["cohort_pct"])) < 1.0e-8
print("Checked joint selections against model scores.")
