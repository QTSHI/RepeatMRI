"""Score axes shared by the revision tables. Use the two archives created by run.py."""

from pathlib import Path
from zipfile import ZipFile
from functools import cache
import csv, io, json
import numpy as np


def read(z, k):
    return np.load(io.BytesIO(z.read(k + ".npy")))


def records(z, job, tag):
    return [
        json.loads(row[len(tag) + 1 :])
        for row in z.read(job + ".log").decode().splitlines()
        if row.startswith(tag + " ")
    ]


def write(name, cols, data):
    with (Path("findings") / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols.split())
        w.writerows(data)


@cache
def resampling(n):
    return np.random.default_rng(8231226).multinomial(n, np.full(n, 1 / n), 20000) / n


def interval(x):
    return np.quantile(resampling(len(x)) @ x, [0.025, 0.975], axis=0)


nets = ("UNet", "NAF", "MDTA", "Narrow")
names = dict(zip(nets, ["U-Net", "NAF", "MDTA", "Narrow"]))
sets = ("matched", "low", "primary", "risk", "colored")
pairs = ("101_151", "211_251", "307_353")


def measured(z, job="measure10"):
    return [x["name"] for x in records(z, job, "Model")]


def index(group, arm, model, run="all"):
    prefix = arm + "_" + model + "_"
    return [
        i
        for i, name in enumerate(group)
        if name.startswith(prefix)
        and (
            run == "all" or name == prefix + run or (run == "diagonal" and name[len(prefix) :] in pairs)
        )
    ]


def conditions(z, old):
    # Average draws before applying the same contrast weighting used in the earlier study.
    for tag in sets:
        raw = tag in ("matched", "low", "colored")
        level = int(tag == "low")
        if tag == "colored":
            d = read(z, "colored10").mean(1)
            yield tag, dict(zip(("truth", "RSS", "known", "NCE"), d.transpose(1, 0, 2))), None
            continue
        kind = "digital" if raw else ("native" if tag == "primary" else "risk")
        v = read(z, kind + "10")[:, level].mean(1)
        w = read(old, "digital8")[:, level].mean(1) if raw else read(old, kind + "8")[:, :, 0].mean(1)
        scale = np.array(
            [
                r["estimated"]
                for r in records(z, "measure10", "Score")
                if r["dataset"] == kind and r["level"] == level
            ]
        )
        arms = []
        for a in (v, w):
            keys = ("truth", "RSS", "mean", "projection", "power", "known", "NCE")
            t = {k: a[:, i] for i, k in enumerate(keys)}
            if raw:
                t["motion"] = a[:, 7:15].reshape(20, 2, 4, -1)
                t["restored"] = a[:, 15:].reshape(20, 2, 4, -1)
            else:
                t["scaled"] = a[:, 6] * 2e6 * np.mean(scale**2, axis=1)[:, None]
                t = {k: v.reshape(25, 2, -1).mean(1) for k, v in t.items()}
            arms.append(t)
        yield tag, *arms
