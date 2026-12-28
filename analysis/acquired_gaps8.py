"""Exploratory paired margins on acquired data, following inspection of the cohort results."""

from evidence import *

with open(out / "observed_people.csv") as f:
    scores = {
        (r["path"], r["arm"], r["kernel"], int(r["item"])): [
            float(r[k]) for k in ("U_net", "NAF", "MDTA")
        ]
        for r in csv.DictReader(f)
        if r["runs"] == ("grid" if r["arm"] in "SC" else "three")
    }
kernels = ("linear", "spline", "lanczos")
rows = []
for site, paths, n in [("0.3T", ["direct", "composed"], 25), ("64mT", ["HFC", "HFE"], 23)]:
    series = []
    descriptions = []
    for path in paths:
        for arm in "SCRP":
            x = np.array([[scores[path, arm, k, i] for k in kernels] for i in range(1, n + 1)])
            for a, b in itertools.combinations(range(3), 2):
                gaps = x[:, :, b] - x[:, :, a]
                for i, k in enumerate(kernels):
                    series.append(gaps[:, i])
                    descriptions.append([site, path, arm, archs[a], archs[b], k, "", n, ""])
                for i, j in itertools.combinations(range(3), 2):
                    series.append(gaps[:, j] - gaps[:, i])
                    descriptions.append(
                        [
                            site,
                            path,
                            arm,
                            archs[a],
                            archs[b],
                            kernels[j],
                            kernels[i],
                            n,
                            int((gaps[:, j] * gaps[:, i] < 0).sum()),
                        ]
                    )
    d = np.column_stack(series)
    assert d.shape == (n, 144)
    mu = d.mean(0)
    se = d.std(0, ddof=1) / np.sqrt(n)
    b = np.random.default_rng(8231226).multinomial(n, np.full(n, 1 / n), 20000) / n
    boot = b @ d
    q = np.quantile(abs((boot - mu) / se).max(1), 0.95)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    for j, key in enumerate(descriptions):
        rows.append(
            [
                *key,
                int((d[:, j] > 0).sum()),
                mu[j],
                lo[j],
                hi[j],
                se[j],
                q,
                mu[j] - q * se[j],
                mu[j] + q * se[j],
            ]
        )
    print(
        "Acquired",
        site,
        "paired margins and changes:",
        len(descriptions),
        "max critical value",
        round(q, 3),
    )
save(
    "acquired_gaps",
    "site path arm F G kernel minus_kernel n reversals positive mean lower upper se critical simultaneous_lower simultaneous_upper",
    rows,
)
