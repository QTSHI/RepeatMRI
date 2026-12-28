"""Exact gap along a change in conditional reference mean, including interactions with supervision."""

from evidence import *

z = ZipFile("run8.zip")
paths = []
interactions = []
cases = []
for tag, c, parts in scenarios(z):
    for pair in ("SC", "RP"):
        for run, a in groups(pair[0]):
            b = dict(groups(pair[1]))[run]
            risk = {
                k: np.stack([parts[k][:, sel].mean(1) for sel in (a, b)], axis=-1)
                for k in ("truth", "mean", "RSS")
            }
            fixed = {k: v[..., 0] - v[..., 1] for k, v in risk.items()}
            for i, model in enumerate(archs):
                d, h, r = (fixed[k][:, i] for k in ("truth", "mean", "RSS"))
                clean, mean, rss = map(np.mean, (d, h, r))
                cross = d * h < 0
                alpha = clean / (clean - mean) if clean * mean < 0 else ""
                paths.append(
                    [
                        tag,
                        c,
                        pair,
                        run,
                        model,
                        len(d),
                        clean,
                        mean,
                        rss,
                        (clean - mean) / 2,
                        (clean + mean) / 2,
                        alpha,
                        int((cross & (d > 0)).sum()),
                        int((cross & (d < 0)).sum()),
                        int((r * d < 0).sum()),
                        int((r * h < 0).sum()),
                    ]
                )
                if run in ("three", "grid"):
                    for j in range(len(d)):
                        cases.append(
                            [
                                tag,
                                c,
                                pair,
                                run,
                                model,
                                j + 1,
                                d[j],
                                h[j],
                                r[j],
                                d[j] / (d[j] - h[j]) if cross[j] else "",
                            ]
                        )
            for i, j in itertools.combinations(range(3), 2):
                clean, mean, rss = (risk[k][:, j] - risk[k][:, i] for k in ("truth", "mean", "RSS"))
                alignment = mean - clean
                dt = clean[:, 1] - clean[:, 0]
                db = alignment[:, 1] - alignment[:, 0]
                np.testing.assert_allclose(dt + db, mean[:, 1] - mean[:, 0], atol=1e-10, rtol=0)
                np.testing.assert_allclose(
                    db,
                    (fixed["truth"] - fixed["mean"])[:, j] - (fixed["truth"] - fixed["mean"])[:, i],
                    atol=1e-10,
                    rtol=0,
                )
                interactions.append(
                    [
                        tag,
                        c,
                        pair,
                        run,
                        archs[i],
                        archs[j],
                        *clean.mean(0),
                        *alignment.mean(0),
                        dt.mean(),
                        db.mean(),
                        (dt + db).mean(),
                        *(mean.mean(0)),
                        *rss.mean(0),
                    ]
                )
save(
    "offset_paths",
    "test contrast pair runs model n gap_clean gap_mean gap_rss alignment gap_half crossing second_to_first first_to_second rss_flips mean_vs_rss",
    paths,
)
save("offset_cases", "test contrast pair runs model item gap_clean gap_mean gap_rss crossing", cases)
save(
    "interactions",
    "test contrast pair runs F G clean_first clean_second shift_first shift_second delta_clean delta_shift delta_total final_first final_second rss_first rss_second",
    interactions,
)
print("Reference paths and architecture interactions verified:", len(paths), len(interactions))
