"""Post hoc attribution of the amplitude MSE difference using the two recorded signal quartiles."""

from evidence import *

rows = []
detail = []
z = ZipFile("run8.zip")
for ds in ("native", "adjacent", "risk"):
    meta = [x for x in logs(z, "risk8" if ds == "risk" else "measure8", "Score") if x["dataset"] == ds]
    n = np.array([x["voxels"] for x in meta])
    y = load(z, "strata_" + ds).mean(1)
    whole = load(z, ds + "8")[:, :, 0, 0].mean(1)
    tail_mse = y[:, :, 79:] * 1.0e6
    tails = y[:, :, 3] / n[:, None]
    np.testing.assert_allclose(tails, 0.25, rtol=0, atol=0.001)
    for a, b in ("SC", "RP"):
        x = next(groups(a))[1]
        w = next(groups(b))[1]
        total = (whole[:, x] - whole[:, w]).mean(1)
        gaps = (tail_mse[:, :, x] - tail_mse[:, :, w]).mean(2)
        weighted = gaps * tails[:, :, None]
        middle = total - weighted.sum(1)
        for j, model in enumerate(archs):
            # Mean of the two contrast-specific contributions in each person.
            a0 = np.column_stack(
                [total[:, j], weighted[:, 0, j], middle[:, j], weighted[:, 1, j], gaps[:, :, j]]
            )
            people = a0.reshape(25, 2, 6).mean(1)
            avg = people.mean(0)
            lo, hi = intervals(people)
            rows.append([ds, a + b, model, *avg, *(100 * avg[1:4] / avg[0]), *lo[4:], *hi[4:]])
            detail.extend([[ds, a + b, model, i + 1, *v] for i, v in enumerate(people)])
cols = "test pair model"
metrics = "whole lower_contrib middle_contrib upper_contrib lower_gap upper_gap"
save(
    "signal_gains",
    cols + " " + metrics + " lower_pct middle_pct upper_pct lower_q025 upper_q025 lower_q975 upper_q975",
    rows,
)
save("signal_pairs", cols + " item " + metrics, detail)
print("Weighted MSE differences computed in", len(rows), "template and architecture comparisons.")
