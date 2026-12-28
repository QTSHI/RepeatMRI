"""Matched E versus L outcomes and the narrower network's original training choices."""

from scoreio import *

z = ZipFile("run10.zip")
old = ZipFile("run8.zip")
models = measured(z)
summary = []
detail = []
for tag, d, _ in conditions(z, old):
    for pair in ("EL",) if tag == "colored" else ("EL", "SC", "RP"):
        for net in nets if pair == "EL" else ("Narrow",):
            for run in ("all", *pairs):
                prefix = [tag, pair, names[net], run]
                m = {
                    rule: np.stack([v[:, index(models, arm, net, run)].mean(1) for arm in pair], axis=1)
                    for rule, v in d.items()
                    if rule in ("truth", "RSS", "known", "NCE", "scaled")
                }
                clean = m["truth"]
                n = len(clean)
                best = clean.argmin(1)
                delta = clean[:, 1] - clean[:, 0]
                lo, hi = interval(delta)
                for rule, x in m.items():
                    selected = x.argmin(1)
                    cost = 100 * (clean[np.arange(n), selected] / clean.min(1) - 1)
                    pref = x[:, 1] - x[:, 0]
                    summary.append(
                        [
                            *prefix,
                            rule,
                            n,
                            *clean.mean(0),
                            delta.mean(),
                            lo,
                            hi,
                            int(best.sum()),
                            int(selected.sum()),
                            int((selected != best).sum()),
                            cost.mean(),
                            int((cost > 1).sum()),
                            pair[clean.mean(0).argmin()],
                            pair[x.mean(0).argmin()],
                            pref.mean(),
                        ]
                    )
                    detail.extend(
                        [
                            *prefix,
                            rule,
                            k + 1,
                            *clean[k],
                            *x[k],
                            pair[best[k]],
                            pair[selected[k]],
                            cost[k],
                        ]
                        for k in range(n)
                    )
write(
    "target10",
    "test pair model runs rule n clean_first clean_second second_minus_first lower upper best_second picked_second incorrect cost_pct over_1 cohort_best cohort_pick score_gap",
    summary,
)
write(
    "target_units10",
    "test pair model runs rule unit clean_first clean_second score_first score_second best picked cost_pct",
    detail,
)
for r in summary:
    if r[1] == "EL" and r[3] == "all" and r[4] == "RSS":
        print(
            r[0],
            r[2],
            "amplitude:",
            *[round(x, 1) for x in r[6:11]],
            "L selected by clean, RSS, wrong:",
            *r[11:14],
        )

# Observed preferences have no label of correctness. Pool contrasts equally per person.
obs = read(z, "scans10").reshape(25, 2, 6, -1).mean(1)
scan_summary = []
scan_people = []
for j in range(6):
    for net in nets:
        x = np.column_stack([obs[:, j, index(models, a, net)].mean(1) for a in "EL"])
        diff = x[:, 1] - x[:, 0]
        meta = ["direct" if j < 3 else "composed", ("linear", "spline", "lanczos")[j % 3], names[net]]
        scan_summary.append([*meta, *x.mean(0), diff.mean(), *interval(diff), int((diff < 0).sum())])
        scan_people.extend([*meta, u + 1, *x[u], diff[u]] for u in range(25))
# Order on the two-device set is person, reference grid, contrast, kernel.
ext = read(z, "transfer10").reshape(23, 2, 2, 3, -1).mean(2)
for j, device in enumerate(("HFC", "HFE")):
    for k, kernel in enumerate(("linear", "spline", "lanczos")):
        for net in nets:
            x = np.column_stack([ext[:, j, k, index(models, a, net)].mean(1) for a in "EL"])
            diff = x[:, 1] - x[:, 0]
            meta = [device, kernel, names[net]]
            scan_summary.append([*meta, *x.mean(0), diff.mean(), *interval(diff), int((diff < 0).sum())])
            scan_people.extend([*meta, u + 1, *x[u], diff[u]] for u in range(23))
write("real10", "path kernel model E L L_minus_E lower upper L_count", scan_summary)
write("real_units10", "path kernel model unit E L L_minus_E", scan_people)

tissue = read(z, "tissue10").mean(1)
results = []
for r, reg in enumerate(("CSF", "GM", "WM")):
    for net in nets:
        risk = np.column_stack([tissue[:, r, index(models, arm, net)].mean(1) for arm in "EL"])
        diff = risk[:, 1] - risk[:, 0]
        results.append(
            [reg, names[net], *risk.mean(0), diff.mean(), *interval(diff), int((diff < 0).sum())]
        )
write("tissue_loss10", "region model E L L_minus_E lower upper L_count", results)
