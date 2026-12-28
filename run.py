"""Run on a new Colab GPU runtime from VS Code. All downloads and results stay in --work."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from study import PREPARE, MAIN, EXTEND, JOBS, ANALYSES, script
import argparse, hashlib, json, subprocess, sys

repo = Path(__file__).resolve().parent
cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument(
    "mode", choices=["check", "list", "all", "prepare", "main", "extend", "archive", "analyse", "job"]
)
cli.add_argument("stage", nargs="?", choices=JOBS)
cli.add_argument("--work", type=Path, default=Path("/content/repeatmri-run"))
args = cli.parse_args()
work = args.work.resolve()
if args.mode == "list":
    for label, stages in [
        ("prepare", PREPARE),
        ("main", MAIN),
        ("extend", EXTEND),
        ("analyse", ANALYSES),
    ]:
        print(label, *stages)
    sys.exit()
if args.mode == "check":
    for stage in JOBS:
        script(stage)
    for f in (repo / "analysis").glob("*.py"):
        compile(f.read_text(), f.name, "exec")
    print(len(JOBS), "jobs and", len(ANALYSES), "analyses compiled. No data accessed.")
    sys.exit()
if args.mode == "job" and not args.stage:
    cli.error("job needs a stage name")
if work == repo or repo in work.parents:
    cli.error("keep --work outside the repository")
work.mkdir(exist_ok=True, parents=True)
groups = dict(all=JOBS, prepare=PREPARE, main=MAIN, extend=EXTEND, job=[args.stage])
for name in groups.get(args.mode, []):
    print(name, flush=True)
    path = work / (name + ".py")
    path.write_text(script(name))
    done = path.with_suffix(".done")
    done.unlink(missing_ok=True)
    log = path.with_suffix(".log")
    with log.open("w") as stream:
        subprocess.run([sys.executable, "-u", str(path)], cwd=work, stdout=stream, check=True)
    done.write_text(hashlib.sha256(log.read_bytes()).hexdigest())
if args.mode in ("archive", "all"):
    for label, jobs in [("run8", MAIN), ("run10", ["coil10", *EXTEND])]:
        with ZipFile(work / (label + ".zip"), "w", ZIP_DEFLATED, compresslevel=6) as z:
            for job in jobs:
                log = work / (job + ".log")
                assert (
                    hashlib.sha256(log.read_bytes()).hexdigest() == log.with_suffix(".done").read_text()
                )
                z.write(log, log.name)
                for line in log.read_text().splitlines():
                    if line.startswith("Output "):
                        meta = json.loads(line[7:])
                        p = work / meta["file"]
                        assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha"]
                        z.write(p, p.name)
if args.mode in ("analyse", "all"):
    for name in ANALYSES:
        print(name, flush=True)
        subprocess.run([sys.executable, str(repo / "analysis" / (name + ".py"))], cwd=work, check=True)
    print("Derived tables", work / "findings")
