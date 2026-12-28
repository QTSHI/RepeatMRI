"""Fixed-label repeat and three-cell treatment effects, reported separately."""

from evidence import *

z = ZipFile("run8.zip")
scores = []
gaps = []
switches = []
for (tag, c, v), (tag2, c2, w) in zip(scenarios(z, challenge=False), scenarios(z, True), strict=True):
    assert (tag, c) == (tag2, c2)
    for k in v:
        pooled = [v[k][:, np.r_[0:9, 27:36]].reshape(-1, 2, 3, 3), w[k].reshape(-1, 2, 3, 3)]
        truth = [v["truth"][:, np.r_[0:9, 27:36]].reshape(-1, 2, 3, 3), w["truth"].reshape(-1, 2, 3, 3)]
        for run, idx in [("three", [0, 1, 2])] + [(f"{i}-{j}", [p]) for p, (i, j) in enumerate(diag)]:
            loss, tc = (np.stack([u[:, :, idx].mean(2) for u in items]) for items in (pooled, truth))
            n = loss.shape[1]
            for h, arm in enumerate(("S", "C")):
                x = loss[:, :, h]
                t = tc[:, :, h]
                y = x.argmin(2)
                best = t.argmin(2)
                regret = 100 * (np.take_along_axis(t, y[..., None], axis=2)[..., 0] / t.min(2) - 1)
                scores.append(
                    [
                        tag,
                        c,
                        arm,
                        run,
                        k,
                        n,
                        *(y != best).sum(1),
                        *(regret.mean(1)),
                        (y[1] != y[0]).sum(),
                        (best[1] != best[0]).sum(),
                        *archs[x.mean(1).argmin(1)],
                        *archs[t.mean(1).argmin(1)],
                    ]
                )
            for j, model in enumerate(archs):
                x = loss[:, :, :, j]
                m = tc[:, :, :, j]
                changes = x[1] - x[0]
                g = x[:, :, 0] - x[:, :, 1]
                cg = m[:, :, 0] - m[:, :, 1]
                gaps.append(
                    [
                        tag,
                        c,
                        run,
                        model,
                        k,
                        n,
                        *g.mean(1),
                        *abs(changes).mean(0),
                        *abs(g).mean(1),
                        *(g * cg < 0).sum(1),
                        (g[0] * g[1] < 0).sum(),
                    ]
                )
            if run == "three" and k == "truth":
                cell = np.stack(pooled)
                for j, model in enumerate(archs):
                    d = cell[:, :, :, :, j]
                    target = d[:, :, 0] - d[:, :, 1]
                    repeat = d[1] - d[0]
                    switches.append(
                        [
                            tag,
                            c,
                            model,
                            *abs(repeat).mean((0, 2)),
                            *abs(target).mean((1, 2)),
                            *target.mean((1, 2)),
                            int((target[0] * target[1] < 0).sum()),
                            n * 3,
                        ]
                    )
save(
    "repeated_models",
    "test contrast arm runs rule n errors_orig errors_again cost_orig cost_again switched_estimate switched_truth selection_orig selection_again truth_orig truth_again",
    scores,
)
save(
    "repeated_targets",
    "test contrast runs model rule n gap_orig gap_again abs_repeat_S abs_repeat_C abs_gap_orig abs_gap_again wrong_orig wrong_again switched",
    gaps,
)
save(
    "label_repeat",
    "test contrast model abs_repeat_S abs_repeat_C abs_effect_first abs_effect_again effect_first effect_again reversed case_fits",
    switches,
)
