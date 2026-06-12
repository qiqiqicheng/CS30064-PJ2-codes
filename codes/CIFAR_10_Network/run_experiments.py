import shlex
import subprocess
import sys
from pathlib import Path

DEVICE="cuda:3"
PATIENCE=100
VAL_RATIO=0

def main() -> None:
    script_dir = Path(__file__).resolve().parent
    experiment_dir = script_dir / "conf" / "experiment"
    experiment_paths = sorted(experiment_dir.glob("*.yaml"))

    if not experiment_paths:
        raise RuntimeError(f"No experiment configs found in {experiment_dir}")

    for experiment_path in experiment_paths:
        experiment_name = experiment_path.stem
        command = [
            sys.executable,
            str(script_dir / "train.py"),
            f"experiment={experiment_name}",
            f"hydra.job.name={experiment_name}",
            f"device={DEVICE}",
            f"early_stopping_patience={PATIENCE}",
            f"val_ratio={VAL_RATIO}",
            *sys.argv[1:],
        ]
        print(f"\n#### Running experiment: {experiment_name}")
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=script_dir, check=True)


if __name__ == "__main__":
    main()
