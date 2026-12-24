"""The whole campaign: every sweep for every criterion against the oracle, one process each, then the triage.

Usage: python run_all.py OUT_DIR [workers]

structured.py runs with the four frames for the six fast criteria and with two (aligned, generic) for the slow ones,
whose histories are split among processes; ladder.py with two seeds; extremes.py; metamorphic.py. Every job writes
OUT_DIR/<job>.log (and its .pkl), ``status.txt`` gets a line per finished job, and ``triage.log`` the flagged cases
that remain after the rounding-aware re-run (triage.py). About 200 000 cases: two hours with 24 workers.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAST = ["FS", "SWT", "Findley", "CS", "LiuI", "LiuII"]
SLOW = {"GSE": 8, "MSWT": 6, "MKBM": 2}  # processes that share the histories of structured.py


def jobs(out):
    """(name, arguments) of every job, the longest first."""
    for kind, parts in SLOW.items():
        for k in range(parts):
            name = f"structured_{kind}_{k}"
            yield name, ["structured.py", kind, "aligned,generic", str(parts), str(out / f"{name}.pkl"), str(k)]
    for kind in FAST:
        yield f"structured_{kind}", ["structured.py", kind, "aligned,perm,rot45z,generic", "1", str(out / f"structured_{kind}.pkl")]
    for kind in [*SLOW, *FAST]:
        yield f"ladder_{kind}", ["ladder.py", kind, "2", str(out / f"ladder_{kind}.pkl")]
        yield f"extremes_{kind}", ["extremes.py", kind, str(out / f"extremes_{kind}.pkl")]
        yield f"metamorphic_{kind}", ["metamorphic.py", kind]


def main():
    """Run the jobs with a pool of processes and write the status and the triage."""
    out = Path(sys.argv[1]).resolve()
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else os.cpu_count() or 1
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.perf_counter()

    def run(job):
        name, args = job
        with open(out / f"{name}.log", "w") as log:
            rc = subprocess.call([sys.executable, str(HERE / args[0]), *args[1:]], cwd=HERE, env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
        with open(out / "status.txt", "a") as fh:
            fh.write(f"{name} rc={rc} {time.perf_counter() - t0:.0f}s\n")
        return rc

    with ThreadPoolExecutor(workers) as pool:
        failed = sum(rc != 0 for rc in pool.map(run, jobs(out)))
    with open(out / "triage.log", "w") as log:
        rc = subprocess.call([sys.executable, str(HERE / "triage.py"), *sorted(str(p) for p in out.glob("*.pkl"))],
                             cwd=out, env=dict(env, TOP="200"), stdout=log, stderr=subprocess.STDOUT)
    with open(out / "status.txt", "a") as fh:
        fh.write(f"DONE jobs failed={failed} triage rc={rc} {time.perf_counter() - t0:.0f}s\n")
    sys.exit(1 if failed or rc else 0)


if __name__ == "__main__":
    main()
