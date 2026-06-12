import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"



DEVICE_IDS = [1, 2, 3]
MAX_PROCESSES_PER_DEVICE = 3
MIN_FREE_MEMORY_MB = 5 * 1024
POLL_INTERVAL_SECONDS = 30
OUTPUT = False
LOG_DIR = "async_logs"

PATIENCE = 0
VAL_RATIO = 0
MAX_EPOCH = 250

SAVE_LAST = False


@dataclass
class RunningExperiment:
    name: str
    device_id: int
    command: list[str]
    process: subprocess.Popen
    log_path: Path | None


def validate_runtime(extra_args: list[str]) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for async experiments")

    device_count = torch.cuda.device_count()
    invalid_device_ids = [
        device_id
        for device_id in DEVICE_IDS
        if device_id < 0 or device_id >= device_count
    ]
    if invalid_device_ids:
        raise RuntimeError(
            f"Invalid DEVICE_IDS {invalid_device_ids}; available CUDA device count is {device_count}"
        )

    if MAX_PROCESSES_PER_DEVICE < 1:
        raise RuntimeError("MAX_PROCESSES_PER_DEVICE must be >= 1")

    device_overrides = [
        arg
        for arg in extra_args
        if arg.lstrip("+").startswith("device=") or arg.startswith("~device")
    ]
    if device_overrides:
        raise RuntimeError(
            f"Device is controlled by DEVICE_IDS, remove CLI overrides: {device_overrides}"
        )


def get_free_memory_mb(device_id: int) -> int:
    free_bytes, _ = torch.cuda.mem_get_info(torch.device(f"cuda:{device_id}"))
    return free_bytes // 1024 // 1024


def get_running_counts(running: list[RunningExperiment]) -> dict[int, int]:
    return {
        device_id: sum(job.device_id == device_id for job in running)
        for device_id in DEVICE_IDS
    }


def select_device(running: list[RunningExperiment]) -> int | None:
    running_counts = get_running_counts(running)
    candidates = []

    for device_id in DEVICE_IDS:
        if running_counts[device_id] >= MAX_PROCESSES_PER_DEVICE:
            continue

        free_memory_mb = get_free_memory_mb(device_id)
        if free_memory_mb >= MIN_FREE_MEMORY_MB:
            candidates.append((free_memory_mb, device_id))

    if not candidates:
        return None

    return max(candidates)[1]


def build_command(
    script_dir: Path,
    experiment_name: str,
    device_id: int,
    extra_args: list[str],
) -> list[str]:
    return [
        sys.executable,
        str(script_dir / "train.py"),
        f"experiment={experiment_name}",
        f"hydra.job.name={experiment_name}",
        f"early_stopping_patience={PATIENCE}",
        f"val_ratio={VAL_RATIO}",
        f"max_epoch={MAX_EPOCH}",
        f"checkpoint.save_last={str(SAVE_LAST).lower()}",
        *extra_args,
        f"device=cuda:{device_id}",
    ]


def stop_running(running: list[RunningExperiment]) -> None:
    for job in running:
        if job.process.poll() is None:
            job.process.terminate()

    for job in running:
        if job.process.poll() is not None:
            continue
        try:
            job.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            job.process.kill()
            job.process.wait()


def start_process(
    script_dir: Path,
    experiment_name: str,
    command: list[str],
) -> tuple[subprocess.Popen, Path | None]:
    if OUTPUT:
        return subprocess.Popen(command, cwd=script_dir), None

    log_dir = script_dir / LOG_DIR
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{experiment_name}.log"
    log_file = log_path.open("w")
    try:
        process = subprocess.Popen(
            command,
            cwd=script_dir,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    finally:
        log_file.close()

    return process, log_path


def check_finished(running: list[RunningExperiment]) -> list[RunningExperiment]:
    active = []

    for job in running:
        return_code = job.process.poll()
        if return_code is None:
            active.append(job)
            continue

        if return_code != 0:
            stop_running([other for other in running if other is not job])
            log_hint = f"; log: {job.log_path}" if job.log_path is not None else ""
            raise RuntimeError(
                f"Experiment {job.name} failed on cuda:{job.device_id} with "
                f"exit code {return_code}: {shlex.join(job.command)}{log_hint}"
            )

        log_hint = f" | log: {job.log_path}" if job.log_path is not None else ""
        print(
            f"#### Finished experiment: {job.name} on cuda:{job.device_id}{log_hint}",
            flush=True,
        )

    return active


def print_wait_status(pending_count: int, running: list[RunningExperiment]) -> None:
    running_counts = get_running_counts(running)
    device_status = [
        f"cuda:{device_id} free={get_free_memory_mb(device_id)}MB "
        f"running={running_counts[device_id]}/{MAX_PROCESSES_PER_DEVICE}"
        for device_id in DEVICE_IDS
    ]
    print(
        f"#### Waiting: pending={pending_count}, running={len(running)} | "
        + "; ".join(device_status),
        flush=True,
    )


def main() -> None:
    extra_args = sys.argv[1:]
    validate_runtime(extra_args)

    script_dir = Path(__file__).resolve().parent
    experiment_dir = script_dir / "conf" / "experiment"
    experiment_paths = sorted(experiment_dir.glob("*.yaml"))

    if not experiment_paths:
        raise RuntimeError(f"No experiment configs found in {experiment_dir}")

    pending = [experiment_path.stem for experiment_path in experiment_paths]
    running: list[RunningExperiment] = []

    try:
        while pending or running:
            running = check_finished(running)

            while pending:
                device_id = select_device(running)
                if device_id is None:
                    break

                experiment_name = pending.pop(0)
                command = build_command(script_dir, experiment_name, device_id, extra_args)
                print(f"\n#### Running experiment: {experiment_name} on cuda:{device_id}")
                print(shlex.join(command), flush=True)
                process, log_path = start_process(script_dir, experiment_name, command)
                if log_path is not None:
                    print(f"#### Log: {log_path}", flush=True)
                running.append(
                    RunningExperiment(experiment_name, device_id, command, process, log_path)
                )

            if pending or running:
                print_wait_status(len(pending), running)
                time.sleep(POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        stop_running(running)
        raise


if __name__ == "__main__":
    main()
