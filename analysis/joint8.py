"""Post hoc selection of one of six target/architecture candidates."""

from evidence import *

records = []
cases = []
for test, c, parts in scenarios(ZipFile("run8.zip")):
    for pair in ("SC", "RP"):
        names = np.array([a + "-" + m for a in pair for m in ("U", "N", "M")])
        runs = dict(groups(pair[1]))
        for run, pos in groups(pair[0]):
            idx = np.hstack((pos, runs[run]))
            losses = {k: v[:, idx].mean(1) for k, v in parts.items()}
            t = losses["truth"]
            n = len(t)
            best = t.argmin(1)
            mean = t.mean(0)
            ref = mean.argmin()
            external = (t.sum(0) - t).argmin(1)
            base = t[np.arange(n), external].mean()
            for rule, v in losses.items():
                if rule == "truth":
                    continue
                selected = v.argmin(1)
                win = v.mean(0).argmin()
                restricted = mean.reshape(2, 3)[win // 3].min()
                within = 100 * (mean[win] - restricted) / mean[ref]
                between = 100 * (restricted - mean[ref]) / mean[ref]
                overall = 100 * (mean[win] / mean[ref] - 1)
                assert abs(overall - between - within) < 1e-8
                cost = 100 * (t[np.arange(n), selected] / t.min(1) - 1)
                omit = (v.sum(0) - v).argmin(1)
                trial = t[np.arange(n), omit].mean()
                records.append(
                    [
                        test,
                        c,
                        pair,
                        run,
                        rule,
                        n,
                        names[ref],
                        names[win],
                        mean[ref],
                        mean[win],
                        within,
                        between,
                        overall,
                        10 * np.log10(mean[win] / mean[ref]),
                        (best != selected).sum(),
                        cost.mean(),
                        (cost > 1).sum(),
                        (cost > 5).sum(),
                        (omit != external).sum(),
                        100 * (trial / base - 1),
                    ]
                )
                if run == ("grid" if pair == "SC" else "three"):
                    for i in range(n):
                        cases.append(
                            [
                                test,
                                c,
                                pair,
                                rule,
                                i + 1,
                                names[best[i]],
                                names[selected[i]],
                                cost[i],
                                names[external[i]],
                                names[omit[i]],
                                t[i, external[i]],
                                t[i, omit[i]],
                            ]
                        )
save(
    "joint",
    "test contrast pair runs rule n clean winner best_mse selected_mse within_pct between_pct cohort_pct dB wrong regret_pct over_1 over_5 different_folds heldout_pct",
    records,
)
save(
    "joint_cases.csv",
    "test contrast pair rule item clean winner regret_pct clean_omitted winner_omitted base_mse selected_mse",
    cases,
)
print("Six-candidate comparisons:", len(records), "summaries,", len(cases), "case records.")
