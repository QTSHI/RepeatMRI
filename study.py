"""Assemble reproducible Python jobs. Only runtime logs supply the split and registration matrices."""

from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
DIAGONAL = [(101, 151), (211, 251), (307, 353)]
GRID = DIAGONAL + [(i, j) for i, _ in DIAGONAL for _, j in DIAGONAL if (i, j) not in DIAGONAL]
BASE = ("UNet", "NAF", "MDTA")
PREPARE = "checkloss10 setup digest8 phantoms source7 prepare8 risk_source8 coil10 audit_cov10 geometry external".split()
MAIN = "acquired8 paired8 cross8 again8 measure8 risk8 rescore8 tissue8 scans8 transfer8".split()
EXTEND = "thinrp10 thinsc10 practical10 measure10 scans10 transfer10 residual10".split()
JOBS = PREPARE + MAIN + EXTEND
ANALYSES = "analyse8 joint8 target8 repetition8 regions8 acquired_gaps8 heldout8 offsets8 roi10 covariance10 training10 choices10 components10".split()


def read(*names):
    return "\n".join((SRC / (n + ".py")).read_text() for n in names)


def compose(job):
    header = read("runtime") + "\nroot=Path('.')\n"
    split = """partitions=next(json.loads(s[6:]) for s in (root/'setup.log').read_text().splitlines() if s.startswith('Split '))
trainids,validids,testids=[partitions[k] for k in ('training','validation','test')]
"""
    if job == "setup":
        return header + read("data", "setup")
    if job in ("audit_cov10", "digest8"):
        return read(job)
    if job == "phantoms":
        return header + read(job)
    networks = read("naf", "unet", "models", "width10")
    if job == "checkloss10":
        return header + networks + read("nce", job)
    if job == "external":
        return header + read("masked", job)
    pre = header + split
    if job in ("source7", "prepare8", "risk_source8"):
        return pre + read("masked", job)
    if job in ("coil10", "geometry"):
        return pre + read(job)
    if job == "practical10":
        return pre + networks + read("nce", job)
    if job in ("acquired8", "paired8", "cross8", "again8", "thinrp10", "thinsc10"):
        controlled = job not in ("acquired8", "thinrp10")
        cells = GRID if job == "thinsc10" else GRID[3:] if job == "cross8" else DIAGONAL
        architectures = ("Narrow",) if job in ("thinrp10", "thinsc10") else BASE
        prefix = "again_" if job == "again8" else ""
        config = f"{controlled=}\npairs8={cells!r}\narchitectures={architectures!r}\nprefix={prefix!r}\n"
        return pre + networks + config + read("fit8")

    candidates = {k: BASE for k in "SCRP"}
    cells = GRID
    prefix = ""
    if job in ("measure10", "scans10", "transfer10"):
        candidates = {k: ("Narrow",) for k in "SCRP"}
        candidates.update({k: BASE + ("Narrow",) for k in "EL"})
    if job == "residual10":
        candidates = {k: BASE + ("Narrow",) for k in "EL"}
    if job == "rescore8":
        candidates = {k: BASE for k in "SC"}
        cells = DIAGONAL
        prefix = "again_"
    config = f"\npairs8={cells!r}\ncandidates={candidates!r}\nprefix={prefix!r}\n"
    header = pre + networks + read("masked", "shifts", "nce") + config + read("load8")
    if job in ("scans8", "scans10"):
        body = f"scan_key={job!r}\n" + read("scans")
    elif job in ("transfer8", "transfer10"):
        body = f"transfer_key={job!r}\n" + read("transfer8")
    elif job in ("tissue8", "residual10"):
        body = read(job)
    elif job == "measure10":
        body = read("stationary", job)
    else:
        datasets = ("risk",) if job == "risk8" else ("digital", "native", "adjacent")
        body = f"datasets={datasets!r}\n" + read("stationary", "measure8")
    return header + "\n" + body


def script(job):
    code = compose(job)
    compile(code, job + ".py", "exec")
    return code
