"""Select on all but one anatomy, compare the selected predictions on that anatomy."""

from evidence import *

outcomes = []
folds = []
for test, contrast, parts in scenarios(ZipFile("run8.zip")):
    if test not in ("matched", "paired", "risk") or contrast not in ("both", "single"):
        continue
    arms = {a: {k: v[:, next(groups(a))[1]].mean(1) for k, v in parts.items()} for a in "SCRP"}
    comparisons = [(a, archs, v) for a, v in arms.items()]
    for pair in ["SC", "RP"]:
        for j, name in enumerate(archs):
            d = {k: np.column_stack([arms[a][k][:, j] for a in pair]) for k in parts}
            comparisons.append((pair + "_" + name, np.array(list(pair)), d))
    for key, names, d in comparisons:
        t = d["truth"]
        n = len(t)
        baseline = (t.sum(0) - t).argmin(1)
        base = t[np.arange(n), baseline]
        for rule in ["RSS", "mean", "NCE", "scaled"]:
            s = d[rule]
            chosen = (s.sum(0) - s).argmin(1)
            held = t[np.arange(n), chosen]
            for i in range(n):
                other = np.arange(n) != i
                assert (
                    baseline[i] == t[other].mean(0).argmin() and chosen[i] == s[other].mean(0).argmin()
                )
                folds.append(
                    [test, key, rule, i + 1, names[baseline[i]], names[chosen[i]], base[i], held[i]]
                )
            outcomes.append(
                [
                    test,
                    key,
                    rule,
                    n,
                    names[t.mean(0).argmin()],
                    names[s.mean(0).argmin()],
                    int((baseline != chosen).sum()),
                    base.mean(),
                    held.mean(),
                    100 * (held.mean() / base.mean() - 1),
                ]
            )
save(
    "heldout",
    "test comparison rule n clean_choice score_choice different_folds base_MSE selected_MSE change_pct",
    outcomes,
)
save(
    "heldout_folds",
    "test comparison rule omitted clean_choice score_choice base_MSE selected_MSE",
    folds,
)
print(
    "Checked both selections directly for", len(folds), "omissions across", len(outcomes), "comparisons."
)
