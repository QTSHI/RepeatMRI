"""Replay the paired comparisons. The object being averaged across fits is always loss."""

from evidence import *

z = ZipFile("run8.zip")
summary = []
detail = []
decisions = []
shifts = []
changes = []
errors = {}
mechanisms = []
for tag, contrast, parts in scenarios(z):
    for arm in "SCRP":
        for group, idx in groups(arm):
            selected = {k: v[:, idx].mean(1) for k, v in parts.items()}
            truth = selected["truth"]
            n = len(truth)
            best = truth.argmin(1)
            cohort = truth.mean(0)
            leader = cohort.argmin()
            for rule, v in selected.items():
                pred = v.argmin(1)
                wrong = pred != best
                cost = 100 * (truth[np.arange(n), pred] / truth.min(1) - 1)
                errs = (cost[:, None] > [0.1, 1.0, 5.0]).sum(0)
                avg = v.mean(0)
                winner = avg.argmin()
                regret = 100 * (cohort[winner] / cohort[leader] - 1)
                key = (tag, contrast, arm, group, rule)
                summary.append(
                    [
                        *key,
                        n,
                        wrong.sum(),
                        cost.mean(),
                        *errs,
                        archs[leader],
                        archs[winner],
                        regret,
                        10 * np.log10(1 + regret / 100),
                        *avg,
                    ]
                )
                if group in ("grid", "three"):
                    errors[key] = (wrong, cost, pred)
                    for i in range(n):
                        detail.append(
                            [*key, i + 1, archs[best[i]], archs[pred[i]], int(wrong[i]), cost[i], *v[i]]
                        )
            for i, j in itertools.combinations(range(3), 2):
                change = {k: v[:, j] - v[:, i] for k, v in selected.items()}
                d = change["truth"]
                r = change["RSS"]
                h = change["mean"]
                shifts.append(
                    [
                        tag,
                        contrast,
                        arm,
                        group,
                        archs[i],
                        archs[j],
                        d.mean(),
                        r.mean(),
                        h.mean(),
                        (r - d).mean(),
                        (h - d).mean(),
                        (d * r < 0).sum(),
                        (d * h < 0).sum(),
                        (h * r < 0).sum(),
                    ]
                )
    for a, b in [("S", "C"), ("R", "P")]:
        for group, pos in groups(a):
            alt = dict(groups(b))[group]
            for j, model in enumerate(archs):
                # Positive difference favors the second member, i.e. centered or power corrected.
                gap = {k: (v[:, pos[:, j]] - v[:, alt[:, j]]).mean(1) for k, v in parts.items()}
                refa = parts["truth"][:, pos[:, j]].mean(1)
                refb = parts["truth"][:, alt[:, j]].mean(1)
                t = gap["truth"]
                for rule, d in gap.items():
                    cost = 100 * (np.where(d > 0, refb, refa) / np.minimum(refa, refb) - 1)
                    decisions.append(
                        [
                            tag,
                            contrast,
                            a + b,
                            group,
                            model,
                            rule,
                            len(d),
                            int((t > 0).sum()),
                            int((d > 0).sum()),
                            (d * t < 0).sum(),
                            cost.mean(),
                            refa.mean(),
                            refb.mean(),
                            t.mean(),
                            d.mean(),
                            (100 * (refa.mean() / refb.mean() - 1)),
                        ]
                    )
                    if group in ("grid", "three") and rule in ("RSS", "mean", "scaled", "NCE"):
                        for m in range(len(t)):
                            mechanisms.append(
                                [tag, contrast, a + b, group, model, rule, m + 1, t[m], d[m], cost[m]]
                            )
    for a, b, g in [("S", "C", "grid"), ("S", "C", "three"), ("R", "P", "three")]:
        tests = [(a, r, b, r) for r in ("RSS", "NCE", "scaled", "power", "mean", "projection")]
        tests += [(t, "NCE", t, "scaled") for t in (a, b)]
        for ar, r, br, q in tests:
            wa, ca, pa = errors[tag, contrast, ar, g, r]
            wb, cb, pb = errors[tag, contrast, br, g, q]
            x = cb - ca
            changes.append(
                [
                    tag,
                    contrast,
                    g,
                    ar,
                    r,
                    br,
                    q,
                    len(x),
                    int((pa != pb).sum()),
                    int((wa & ~wb).sum()),
                    int((~wa & wb).sum()),
                    int((wa & wb).sum()),
                    x.mean(),
                    *intervals(x),
                ]
            )
save(
    "summary",
    "test contrast arm runs rule n wrong regret_pct over_0.1 over_1 over_5 truth_winner selected cohort_cost_pct dB U_net NAF MDTA",
    summary,
)
save(
    "cases.csv",
    "test contrast arm runs rule item truth_winner selected wrong regret_pct U_net NAF MDTA",
    detail,
)
save(
    "training_choice",
    "test contrast pair runs architecture rule n better_second_clean better_second_rule wrong regret_pct first_MSE second_MSE clean_gap score_gap cohort_first_excess_pct",
    decisions,
)
save(
    "training_cases.csv",
    "test contrast pair runs architecture rule item clean_gap score_gap regret_pct",
    mechanisms,
)
save(
    "gaps",
    "test contrast arm runs F G clean_gap rss_gap expected_gap rss_shift mean_shift rss_flip mean_flip random_flip",
    shifts,
)
save(
    "paired_changes",
    "test contrast runs arm1 method1 arm2 method2 n switches corrected introduced both_wrong change_cost_pct low high",
    changes,
)
motion = []
motions = []
perkernel = []
dig = load(z, "digital8").mean(2)
for level, tag in enumerate(("matched", "low")):
    for arm in "SCRP":
        for group, idx in groups(arm):
            # Explicit indexing along the final dimension keeps the brain and target axes in place.
            v = dig[:, level][..., idx].mean(-2)
            truth = v[:, 0]
            best = truth.argmin(1)
            for rule, start in [("noisy", 7), ("noiseless", 15)]:
                loss = v[:, start : start + 8].reshape(20, 2, 4, 3)
                choices = loss.argmin(-1)
                ok = (choices == choices[:, :, :1]).all(-1)
                winner = choices[:, :, 0]
                wrong = ok & (winner != best[:, None])
                costs = 100 * (truth[np.arange(20)[:, None], winner] / truth.min(1)[:, None] - 1)
                cohort = loss.mean((0, 1))
                leaders = cohort.argmin(-1)
                tc = truth.mean(0)
                reg = 100 * (tc[leaders] / tc.min() - 1)
                motion.append(
                    [
                        tag,
                        arm,
                        group,
                        rule,
                        int(ok.sum()),
                        int(wrong.sum()),
                        wrong.any(1).sum(),
                        costs[ok].mean() if ok.any() else "",
                        int((ok & (costs > 1)).sum()),
                        archs[tc.argmin()],
                        *archs[leaders],
                        reg.min(),
                        reg.max(),
                    ]
                )
                if group in ("grid", "three"):
                    for j, k in enumerate(["linear", "B-spline", "Lanczos", "Fourier"]):
                        perkernel.append(
                            [tag, arm, group, rule, k, *cohort[j], archs[leaders[j]], reg[j]]
                        )
                    for i, h in itertools.product(range(20), range(2)):
                        motions.append(
                            [
                                tag,
                                arm,
                                group,
                                rule,
                                i + 1,
                                h,
                                archs[best[i]],
                                *archs[choices[i, h]],
                                int(ok[i, h]),
                                int(wrong[i, h]),
                                costs[i, h] if ok[i, h] else "",
                            ]
                        )
save(
    "motion",
    "test arm runs noise unanimous wrong brains_with_error regret_pct over_1 clean_best linear spline lanczos fourier min_cost_pct max_cost_pct",
    motion,
)
save(
    "motions",
    "test arm runs noise item shift truth linear spline lanczos fourier agreed wrong cost_if_agreed",
    motions,
)
save("kernels", "test arm runs noise kernel U_net NAF MDTA winner cohort_cost_pct", perkernel)

orders = []
individual = []
scanchoices = []
stability = []
for ds in ("scans", "transfer"):
    d = load(z, ds + "8")[..., :-1]
    if ds == "scans":
        data = d.reshape(25, 2, 2, 3, 72).mean(1)
        paths = ["direct", "composed"]
    else:
        data = d.reshape(23, 2, 2, 3, 72).mean(2)
        paths = ["HFC", "HFE"]
    for path, v in zip(paths, data.swapaxes(0, 1)):
        for arm in "SCRP":
            split = []
            for group, idx in groups(arm):
                u = v[..., idx].mean(-2)
                avg = u.mean(0)
                top = avg.argmin(-1)
                subject = u.argmin(-1)
                changed = (subject != subject[:, :1]).any(-1)
                loo = ((u.sum(0) - u) / (len(u) - 1)).argmin(-1)
                orders.append(
                    [
                        path,
                        arm,
                        group,
                        *archs[top],
                        int(len(set(top)) > 1),
                        int(changed.sum()),
                        len(u),
                        int((loo != top).any(1).sum()),
                        *(avg[:, 2] - avg[:, 0]),
                    ]
                )
                if group not in ("grid", "three"):
                    split.append(int(len(set(top)) > 1))
                else:
                    for k, kernel in enumerate(("linear", "spline", "lanczos")):
                        for i, row in enumerate(u[:, k]):
                            individual.append([path, arm, group, kernel, i + 1, *row])
            stability.append([path, arm, len(split), sum(split)])
        for a, b in [("S", "C"), ("R", "P")]:
            for group, pos in groups(a):
                alt = dict(groups(b))[group]
                diff = v[..., pos].mean(-2) - v[..., alt].mean(-2)
                for j, model in enumerate(archs):
                    scanchoices.append(
                        [
                            path,
                            a + b,
                            group,
                            model,
                            *diff[..., j].mean(0),
                            *np.sum(diff[..., j] > 0, 0),
                            len(diff),
                        ]
                    )
save(
    "observed",
    "path arm runs linear spline lanczos cohort_changed people_changed n omissions_changing_any_kernel linear_MDTA_minus_U spline_MDTA_minus_U lanczos_MDTA_minus_U",
    orders,
)
save("observed_fits", "path arm cells changing_winner", stability)
save("observed_people", "path arm runs kernel item U_net NAF MDTA", individual)
save(
    "observed_targets",
    "path pair runs model L_gap B_gap W_gap L_second_better B_second_better W_second_better n",
    scanchoices,
)

signal = []
for ds in ("native", "adjacent", "risk"):
    if ds == "risk" and "risk8.npy" not in z.namelist():
        continue
    x = load(z, "strata_" + ds)
    for q, tier in enumerate(("lower", "upper")):
        for i in range(50):
            v = x[i, :, q].mean(0)
            for arm in "SCRP":
                idx = next(groups(arm))[1]
                for j, model in enumerate(archs):
                    signal.append(
                        [
                            ds,
                            i // 2 + 1,
                            ["T1", "T2"][i % 2],
                            tier,
                            arm,
                            model,
                            int(v[3]),
                            v[4],
                            v[5],
                            v[6],
                            v[7 + idx[:, j]].mean(),
                            1e6 * v[79 + idx[:, j]].mean(),
                        ]
                    )
save(
    "signal",
    "test item contrast quartile arm model n sigma mean_t expected_offset signed_error mse",
    signal,
)
print(
    "Replayed",
    len(summary),
    "architecture selections and",
    len(decisions),
    "fixed-architecture training comparisons.",
)

if "tissue8.npy" in z.namelist():
    regional = []
    slab = load(z, "tissue8").mean(1)
    for i in range(20):
        for t, tissue in enumerate(("CSF", "GM", "WM")):
            x = slab[i, t]
            for arm in "SCRP":
                idx = next(groups(arm))[1]
                for a, model in enumerate(archs):
                    regional.append(
                        [
                            i + 1,
                            tissue,
                            arm,
                            model,
                            int(x[0]),
                            *x[1:5],
                            x[5 + idx[:, a]].mean(),
                            1e6 * x[77 + idx[:, a]].mean(),
                        ]
                    )
    save(
        "tissues",
        "brain tissue arm model voxels sigma mean_t expected_offset sample_offset signed_error mse",
        regional,
    )
