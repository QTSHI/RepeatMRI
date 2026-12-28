"""R8 loss layout. Run from the outer folder with only numpy installed."""

from pathlib import Path
from zipfile import ZipFile
import numpy as np
import csv, io, json, itertools, gzip

diag = [(101, 151), (211, 251), (307, 353)]
allpairs = diag + [(i, j) for i, _ in diag for _, j in diag if (i, j) not in diag]
out = Path("findings")
out.mkdir(exist_ok=True)
archs = np.array(["U-Net", "NAF", "MDTA"])
nets = ["UNet", "NAF", "MDTA"]
models = [
    f"{arm}_{arch}_{i}_{j}"
    for arm in "SCRP"
    for i, j in (allpairs if arm in "SC" else diag)
    for arch in nets
]


def logs(z, stage, key):
    return [
        json.loads(l[len(key) + 1 :])
        for l in z.read(stage + ".log").decode().splitlines()
        if l.startswith(key + " ")
    ]


def load(z, name):
    return np.load(io.BytesIO(z.read(name + ".npy")))


def save(name, cols, rows):
    stream = (
        gzip.open(out / (name + ".gz"), "wt", newline="")
        if name.endswith(".csv")
        else open(out / (name + ".csv"), "w", newline="")
    )
    with stream as f:
        w = csv.writer(f)
        w.writerow(cols.split())
        w.writerows(rows)


def intervals(d):
    n = len(d)
    b = np.random.default_rng(8231226).multinomial(n, np.full(n, 1 / n), 20000) / n
    return np.quantile(b @ d, [0.025, 0.975], axis=0)


def groups(arm):
    pairs = allpairs if arm in "SC" else diag
    pos = np.array([i for i, n in enumerate(models) if n.startswith(arm + "_")]).reshape(-1, 3)
    if len(pairs) == 9:
        yield "grid", pos
    yield "three", pos[:3]
    for k, (i, j) in enumerate(pairs):
        yield f"{i}-{j}", pos[k : k + 1]


def scenarios(z, again=False, challenge=True):
    scorelogs = logs(z, "rescore8" if again else "measure8", "Score")
    sets = ["digital", "native", "adjacent"]
    if challenge and not again and "risk8.npy" in z.namelist():
        sets.append("risk")
        scorelogs += logs(z, "risk8", "Score")
    for ds in sets:
        raw = load(z, ("again_" if again else "") + ds + "8")
        for level in range(2 if ds == "digital" else 1):
            ctx = [r for r in scorelogs if r["dataset"] == ds and r["level"] == level]
            known = np.array([r["ref"] for r in ctx]) ** 2
            est = (np.array([r["estimated"] for r in ctx]) ** 2).mean(1)
            for variant in range(known.shape[1]):
                tag = (
                    ("matched", "low")[level]
                    if ds == "digital"
                    else ("paired", "equal", "exchanged")[variant]
                    if ds == "native"
                    else ds
                )
                d = raw[:, level].mean(1) if ds == "digital" else raw[:, :, variant].mean(1)
                parts = {
                    n: d[:, i]
                    for i, n in enumerate(
                        ("truth", "RSS", "mean", "projection", "power", "known", "NCE")
                    )
                }
                parts["scaled_known"] = parts["known"] * (2e6 * known[:, variant, None])
                parts["scaled"] = parts["NCE"] * (2e6 * est[:, variant, None])
                if ds == "digital":
                    yield tag, "single", parts
                else:
                    for label, idx in [("T1", [0]), ("T2", [1]), ("both", [0, 1])]:
                        yield (
                            tag,
                            label,
                            {n: a.reshape(25, 2, -1)[:, idx].mean(1) for n, a in parts.items()},
                        )
