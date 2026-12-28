"""Absolute S/C tissue errors and a separate exclusion of the lowest SNR quartile."""

from pathlib import Path
import csv, json, io
from zipfile import ZipFile
import numpy as np

z = ZipFile("run8.zip")
models = [
    json.loads(l[6:])["name"]
    for l in z.read("tissue8.log").decode().splitlines()
    if l.startswith("Model ")
]
assert models == [
    json.loads(l[6:])["name"]
    for l in z.read("measure8.log").decode().splitlines()
    if l.startswith("Model ")
]
vox = np.array(
    [
        json.loads(l[6:])["voxels"]
        for l in z.read("measure8.log").decode().splitlines()
        if l.startswith("Score ") and json.loads(l[6:])["dataset"] == "native"
    ]
)
m = len(models)
digital = np.load(io.BytesIO(z.read("tissue8.npy"))).mean(1)[:, :, 5 + m :] * 1e6
template = np.load(io.BytesIO(z.read("native8.npy")))[:, :, 0, 0].mean(1)
lo = np.load(io.BytesIO(z.read("strata_native.npy"))).mean(1)[:, 0]
n = lo[:, 3]
outside = (template * vox[:, None] - lo[:, 7 + m :] * n[:, None] * 1e6) / (vox - n)[:, None]
assert len(vox) == 50 and m == 72 and outside.min() > 0
groups = {key: digital[:, i] for i, key in enumerate(("CSF", "GM", "WM"))}
groups["AboveQ1"] = outside.reshape(25, 2, m).mean(1)
groups["Foreground"] = template.reshape(25, 2, m).mean(1)
old = {}
with open("findings/tissues.csv") as src:
    for r in csv.DictReader(src):
        old[r["tissue"], int(r["brain"]), r["arm"], r["model"]] = float(r["mse"])
records = []
summary = []
for region, x in groups.items():
    num = len(x)
    bootstrap = np.random.default_rng(8231226).multinomial(num, np.full(num, 1 / num), 20000) / num
    for k, arch in enumerate(("U-Net", "NAF", "MDTA")):
        full = []
        for a in "SC":
            idx = [
                j
                for j, key in enumerate(models)
                if key.startswith(a + "_" + arch.replace("-", "") + "_")
            ]
            assert len(idx) == 9
            val = x[:, idx].mean(1)
            if region in ("CSF", "GM", "WM"):
                np.testing.assert_allclose(
                    val, [old[region, i + 1, a, arch] for i in range(num)], rtol=1e-12
                )
            full.append(val)
        s, c = full
        diff = c - s
        records.extend([region, arch, i + 1, *v] for i, v in enumerate(zip(s, c, diff)))
        left, right = np.quantile(bootstrap @ diff, [0.025, 0.975])
        summary.append(
            [region, arch, num, s.mean(), c.mean(), diff.mean(), left, right, int((diff < 0).sum())]
        )
    print(region, [(r[1], round(r[3], 1), round(r[4], 1), round(r[5], 1), r[-1]) for r in summary[-3:]])
for name, cols, rows in [
    ("roi_units", "region model unit S C C_minus_S", records),
    ("roi_mse", "region model n S C C_minus_S lower upper improved", summary),
]:
    with (Path("findings") / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols.split())
        w.writerows(rows)
