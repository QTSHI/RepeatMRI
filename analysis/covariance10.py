"""Summarize complex background variation. Pool people equally before normalizing."""

import csv, io, sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np

z = ZipFile(sys.argv[1] if len(sys.argv) > 1 else "run10.zip")
rows = []
units = []
summary = []
upper = np.triu_indices(4, 1)


def corr(x):
    sd = np.sqrt(x.diagonal(axis1=-1, axis2=-2).real)
    return x / (sd[..., None, :] * sd[..., None])


for split in ("train", "validation", "test"):
    cov = np.load(io.BytesIO(z.read("cov_" + split + ".npy")))
    for k, method in enumerate(("difference", "single")):
        x = cov[:, :, k]
        peaks = abs(corr(x)[:, :, upper[0], upper[1]]).max(-1)
        for i, c in enumerate(x):
            for j, contrast in enumerate(("T1", "T2")):
                units.append([split, i + 1, contrast, method, peaks[i, j], *c[j].diagonal().real])
        for group, c in [("both", x.mean(1)), ("T1", x[:, 0]), ("T2", x[:, 1])]:
            p = c.mean(0)
            r = corr(p)
            e = np.linalg.eigvalsh(p)
            a = abs(r[upper])
            mx = a.argmax()
            peaks_subject = peaks.mean(1) if group == "both" else peaks[:, 0 if group == "T1" else 1]
            for i, j in np.ndindex(4, 4):
                rows.append(
                    [
                        split,
                        method,
                        group,
                        len(c),
                        i + 1,
                        j + 1,
                        p[i, j].real,
                        p[i, j].imag,
                        r[i, j].real,
                        r[i, j].imag,
                        abs(r[i, j]),
                    ]
                )
            se = np.random.default_rng(8231226).multinomial(
                len(c), np.full(len(c), 1 / len(c)), 20000
            ) / len(c)
            pooled = (se @ c.reshape(len(c), 16)).reshape(-1, 4, 4)
            boot = abs(corr(pooled)[:, upper[0], upper[1]]).max(-1)
            interval = np.quantile(boot, [0.025, 0.975])
            summary.append(
                [
                    split,
                    method,
                    group,
                    len(c),
                    int(upper[0][mx]) + 1,
                    int(upper[1][mx]) + 1,
                    a.max(),
                    *interval,
                    np.median(peaks_subject),
                    p.diagonal().real.max() / p.diagonal().real.min(),
                    (e.sum() ** 2 / (e @ e)),
                    p.trace().real,
                ]
            )
            if group == "both":
                print(
                    split,
                    method,
                    "peak,interval,median individual max,variance ratio,participation,trace",
                    np.round(summary[-1][6:], 6),
                )
            if split == "test" and group == "both" and k == 0:
                print("C x 1000", np.round(1000 * p, 4))
                print("Modulus", np.round(abs(r), 4))
out = Path("findings")
for stem, cols, body in [
    ("coil_matrices", "split estimator contrast n i j real imag corr_real corr_imag corr_modulus", rows),
    ("coil_subjects", "split unit contrast estimator max_abs_rho v1 v2 v3 v4", units),
    (
        "coil_summary",
        "split estimator contrast n i j max_abs_rho lower upper median_unit_max diag_ratio eigen_participation trace",
        summary,
    ),
]:
    with (out / (stem + ".csv")).open("w", newline="") as f:
        t = csv.writer(f)
        t.writerow(cols.split())
        t.writerows(body)
