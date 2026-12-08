"""Single entry point: download data, explore it, train and evaluate every model.

    python run_all.py            # full run (about 10-15 minutes on a laptop)
    python run_all.py --quick    # reduced run (a few minutes)

All outputs go to results/.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def step(script, *args):
    print(f"\n=== {script} {' '.join(args)} ===", flush=True)
    subprocess.run([sys.executable, str(SRC / script), *args], check=True, cwd=ROOT)


def main():
    quick = "--quick" in sys.argv[1:]
    t0 = time.time()
    step("download_data.py")
    step("eda.py")
    step("train_evaluate.py", *(["--quick"] if quick else []))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes. Results are in results/.")


if __name__ == "__main__":
    main()
