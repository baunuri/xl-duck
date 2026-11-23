"""Delete obsolete checkpoints under logs/rsl_rl (RUNS.md's retention rule).

    cd train && .venv/bin/python -m xl_duck_md.prune_ckpts            # dry run: lists what would go
    .venv/bin/python -m xl_duck_md.prune_ckpts --delete

Per run dir, kept: every 1000th model_N.pt, the last one, and for runs with a sweep.txt (yaw_sweep.py) the --best
lowest-score checkpoints plus anything not swept yet. Runs without a sweep.txt keep only the 1000s and the last.
Runs that wrote a checkpoint in the last hour are left alone (still training, not swept yet).
"""
import argparse
import glob
import os
import re
import time
from pathlib import Path


def keep_set(run, best):
    ckpts = {int(re.search(r"model_(\d+)\.pt", f).group(1)): f for f in glob.glob(f"{run}/model_*.pt")}
    if not ckpts or time.time() - max(os.path.getmtime(f) for f in ckpts.values()) < 3600:
        return ckpts, set(ckpts)
    keep = {n for n in ckpts if n % 1000 == 0} | {max(ckpts)}
    log = Path(run, "sweep.txt")
    if log.exists():
        rows = [ln.split() for ln in log.read_text().splitlines() if ln.split() and ln.split()[0].isdigit()]
        scores = {int(r[0]): float(r[-1]) for r in rows}
        keep |= set(sorted(scores, key=scores.get)[:best]) | (set(ckpts) - set(scores))
    return ckpts, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="logs/rsl_rl")
    ap.add_argument("--best", type=int, default=3)
    ap.add_argument("--delete", action="store_true")
    a = ap.parse_args()
    total = 0
    for run in sorted({os.path.dirname(f) for f in glob.glob(f"{a.root}/**/model_*.pt", recursive=True)}):
        ckpts, keep = keep_set(run, a.best)
        gone = [ckpts[n] for n in sorted(set(ckpts) - keep)]
        size = sum(os.path.getsize(f) for f in gone)
        total += size
        if gone:
            print(f"{run}: {len(gone)} of {len(ckpts)} ({size / 1e6:.0f} MB), keeping {sorted(keep)}")
        if a.delete:
            for f in gone:
                os.remove(f)
    print(f"{'deleted' if a.delete else 'would delete'} {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
