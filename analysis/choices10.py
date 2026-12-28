"""Substitute the narrow U-Net while leaving the fitted competitors unchanged."""

from scoreio import *

z = ZipFile("run10.zip")
old = ZipFile("run8.zip")
current = measured(z)
original = measured(old, "measure8")
summary = []
examples = []
displacements = []
movement = []


def sample(arm, net, run, rule):
    v, labels = (r9, original) if arm in "SCRP" and net != "Narrow" else (r10, current)
    return v[rule][..., index(labels, arm, net, run)].mean(-1)


with open("findings/summary.csv") as f:
    previous = {
        (a["test"], a["arm"], a["rule"]): a
        for a in csv.DictReader(f)
        if a["runs"] == ("grid" if a["arm"] in "SC" else "three") and a["contrast"] in ("both", "single")
    }

for tag, r10, r9 in conditions(z, old):
    for arm in "EL" if tag == "colored" else "SCRPEL":
        available = (
            [("four", nets, "UNMW")]
            if arm in "EL"
            else [("main", nets[:3], "UNM"), ("narrow", ("Narrow", "NAF", "MDTA"), "WNM")]
        )
        for label, netset, ids in available:
            for run in ("all", "diagonal") if arm in "SC" else ("all",):
                key = [tag, arm, label, run]
                scores = {
                    name: np.stack([sample(arm, n, run, name) for n in netset], axis=-1) for name in r10
                }
                t = scores["truth"]
                n = len(t)
                u = np.arange(n)
                best = t.argmin(1)
                for name, v in scores.items():
                    if name in ("motion", "restored"):
                        winners = v.argmin(3)
                        nominee = winners[:, :, 0]
                        same = (winners == nominee[:, :, None]).all(2)
                        wrong = nominee != best[:, None]
                        cost = 100 * (t[u[:, None], nominee] / t.min(1)[:, None] - 1)
                        displacements.append(
                            [
                                *key,
                                name,
                                int(same.sum()),
                                int((wrong & same).sum()),
                                cost[same].mean() if same.any() else "",
                            ]
                        )
                        for i, j in np.ndindex(n, 2):
                            movement.append(
                                [
                                    *key,
                                    name,
                                    i + 1,
                                    j + 1,
                                    ids[best[i]],
                                    *[ids[k] for k in winners[i, j]],
                                    int(same[i, j]),
                                    cost[i, j] if same[i, j] else "",
                                ]
                            )
                        continue
                    picked = v.argmin(1)
                    cost = 100 * (t[u, picked] / t[u, best] - 1)
                    errors = int((picked != best).sum())
                    if label == "main" and run == "all":
                        ref = previous["paired" if tag == "primary" else tag, arm, name]
                        assert (
                            errors == int(ref["wrong"])
                            and abs(cost.mean() - float(ref["regret_pct"])) < 1.0e-8
                        )
                    summary.append(
                        [
                            *key,
                            name,
                            n,
                            ids[t.mean(0).argmin()],
                            ids[v.mean(0).argmin()],
                            errors,
                            cost.mean(),
                            int((cost > 1.0).sum()),
                            *interval(cost),
                        ]
                    )
                    if run == "all":
                        for i in u:
                            examples.append([*key, name, i + 1, ids[best[i]], ids[picked[i]], cost[i]])
write(
    "choices10", "test arm set runs rule n best picked wrong cost_pct above1 cost_low cost_high", summary
)
write("choice_units10", "test arm set runs rule unit best picked cost_pct", examples)
write("displacements10", "test arm set runs reference agreed wrong mean_regret_pct", displacements)
write(
    "move_units10",
    "test arm set runs reference brain displacement best linear spline lanczos fourier agreed regret_pct",
    movement,
)
for row in summary:
    if row[0] in ("matched", "primary", "colored") and row[2] != "main" and row[3:5] == ["all", "RSS"]:
        print(row[0], row[1], row[2], row[6:9], round(row[9], 3))
print("Original choices agree for all registered test conditions, including estimated NCE.")
