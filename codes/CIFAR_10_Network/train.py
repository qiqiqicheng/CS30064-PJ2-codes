import ast
import csv
import os
import time
from pathlib import Path
from typing import Any, Optional

import hydra
import torch
import torch.nn.functional as F
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
from datetime import timedelta

from utils import RankedLogger
from visualization import make_visualizations

log = RankedLogger(__name__, rank_zero_only=True)

OmegaConf.register_new_resolver("eval", ast.literal_eval, replace=True)
OmegaConf.register_new_resolver(
    "script_dir", lambda: str(Path(__file__).resolve().parent), replace=True
)
torch.multiprocessing.set_sharing_strategy("file_system")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def get_device(device_str: str) -> torch.device:
    if "cuda" in device_str and torch.cuda.is_available():
        return torch.device(device_str)
    else:
        return torch.device("cpu")


def plot():
    pass


def count_parameters(model: torch.nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def get_optimizer_lrs(optimizer: torch.optim.Optimizer) -> str:
    return "|".join(f"{group['lr']:.8g}" for group in optimizer.param_groups)


def unwrap_dataset(dataset: torch.utils.data.Dataset) -> torch.utils.data.Dataset:
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    return dataset


def get_class_names(
    dataloader: torch.utils.data.DataLoader, num_classes: int
) -> list[str]:
    dataset = unwrap_dataset(dataloader.dataset)
    classes = getattr(dataset, "classes", None)
    if classes is None:
        return [str(idx) for idx in range(num_classes)]
    return list(classes)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_loss(
    criterion: torch.nn.Module, outputs: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    if isinstance(criterion, torch.nn.SoftMarginLoss):
        targets = F.one_hot(labels, num_classes=outputs.size(1)).to(
            dtype=outputs.dtype
        )
        return criterion(outputs, targets * 2 - 1)
    if isinstance(
        criterion,
        (torch.nn.BCEWithLogitsLoss, torch.nn.MSELoss, torch.nn.HuberLoss),
    ):
        targets = F.one_hot(labels, num_classes=outputs.size(1)).to(
            dtype=outputs.dtype
        )
        return criterion(outputs, targets)
    return criterion(outputs, labels)


def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    num_classes: int | None = None,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    confusion = (
        torch.zeros((num_classes, num_classes), dtype=torch.int64)
        if num_classes
        else None
    )

    with torch.no_grad():
        # for inputs, labels in tqdm(dataloader, desc="Evaluating"):
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = compute_loss(criterion, outputs, labels)
            predicted = outputs.argmax(dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size
            correct += (predicted == labels).sum().item()

            if confusion is not None:
                for true_label, pred_label in zip(labels.cpu(), predicted.cpu()):
                    confusion[true_label.long(), pred_label.long()] += 1

    return {
        "loss": total_loss / total if total else 0.0,
        "accuracy": correct / total if total else 0.0,
        "error": 1.0 - (correct / total) if total else 0.0,
        "correct": correct,
        "total": total,
        "confusion": confusion,
    }


def build_class_metrics(
    confusion: torch.Tensor, class_names: list[str]
) -> list[dict[str, Any]]:
    rows = []
    for idx, class_name in enumerate(class_names):
        support = int(confusion[idx].sum().item())
        correct = int(confusion[idx, idx].item())
        rows.append(
            {
                "class": class_name,
                "support": support,
                "correct": correct,
                "accuracy": correct / support if support else None,
            }
        )
    return rows


def write_confusion_matrix(
    path: Path, confusion: torch.Tensor, class_names: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true_label/pred_label", *class_names])
        for idx, class_name in enumerate(class_names):
            writer.writerow(
                [class_name, *[int(value) for value in confusion[idx].tolist()]]
            )


def format_optional_metric(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def get_full_hydra_config_yaml(cfg: DictConfig) -> str:
    full_cfg = OmegaConf.create(
        {
            "task": OmegaConf.to_container(cfg, resolve=True),
        }
    )
    return OmegaConf.to_yaml(full_cfg, resolve=False)


def get_checkpoint_monitor(epoch_metrics: dict[str, Any]) -> tuple[str, float]:
    if epoch_metrics["val_loss"] is not None:
        return "val_loss", epoch_metrics["val_loss"]
    return "train_loss", epoch_metrics["train_loss"]


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: DictConfig,
    epoch_metrics: dict[str, Any],
    checkpoint_type: str,
    monitor_name: str,
    monitor_value: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "checkpoint_type": checkpoint_type,
            "epoch": epoch_metrics["epoch"],
            "monitor": monitor_name,
            "monitor_value": monitor_value,
            "metrics": epoch_metrics,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        path,
    )


def write_report(
    output_dir: Path,
    cfg: DictConfig,
    model: torch.nn.Module,
    train_metrics: list[dict[str, Any]],
    train_metrics_path: Path,
    train_step_metrics_path: Path,
    checkpoints: dict[str, Path],
    best_checkpoint_monitor: str | None,
    best_checkpoint_value: float | None,
    test_summary: dict[str, Any] | None,
    test_metrics_path: Path | None,
    class_metrics_path: Path | None,
    confusion_matrix_path: Path | None,
    visualization_paths: list[Path],
    early_stopped: bool,
    train_duration: float,
    test_duration: float | None,
) -> None:
    eval_name = "Validation" if cfg.get("val_ratio", 0) else "Evaluation"
    best_val = min(
        (row for row in train_metrics if row["val_loss"] is not None),
        key=lambda row: row["val_loss"],
        default=None,
    )
    best_train = max(train_metrics, key=lambda row: row["train_accuracy"], default=None)
    final_train = train_metrics[-1] if train_metrics else None

    lines = [
        "# CIFAR-10 Training Report",
        "",
        "## Run Summary",
        f"- Output directory: `{output_dir}`",
        f"- Model: `{model.__class__.__name__}`",
        f"- Trainable parameters: `{count_parameters(model):,}`",
        f"- Epochs completed: `{len(train_metrics)}`",
        f"- Early stopped: `{early_stopped}`",
        f"- Training metrics CSV: `{train_metrics_path.name}`",
        f"- Train loss log CSV: `{train_step_metrics_path.name}`",
        f"- Train duration: `{timedelta(seconds=int(train_duration))}`",
        f"- Epoch duration: `{timedelta(seconds=int(train_duration / len(train_metrics)))}`",
        f"- Test duration: `{timedelta(seconds=int(test_duration)) if test_duration is not None else 'null'}`",
        "",
        "## Training Summary",
    ]

    if final_train is not None:
        lines.extend(
            [
                f"- Final train loss: `{format_optional_metric(final_train['train_loss'])}`",
                f"- Final train accuracy: `{format_optional_metric(final_train['train_accuracy'])}`",
            ]
        )
    if best_train is not None:
        lines.append(
            f"- Best train accuracy: `{format_optional_metric(best_train['train_accuracy'])}` at epoch `{best_train['epoch']}`"
        )
    if best_val is not None:
        lines.extend(
            [
                f"- Best {eval_name.lower()} loss: `{format_optional_metric(best_val['val_loss'])}` at epoch `{best_val['epoch']}`",
                f"- Best {eval_name.lower()} accuracy at that epoch: `{format_optional_metric(best_val['val_accuracy'])}`",
            ]
        )
    else:
        lines.append(f"- {eval_name}: `not enabled`")

    lines.extend(
        [
            "",
            "## Checkpoints",
        ]
    )
    if checkpoints:
        lines.append("- Checkpoint directory: `checkpoints/`")
        if "best" in checkpoints:
            lines.append(
                f"- Best checkpoint: `{checkpoints['best'].relative_to(output_dir)}` "
                f"({best_checkpoint_monitor}={format_optional_metric(best_checkpoint_value)})"
            )
        if "last" in checkpoints:
            lines.append(
                f"- Last checkpoint: `{checkpoints['last'].relative_to(output_dir)}`"
            )
    else:
        lines.append("- No checkpoint saved because no epoch completed.")

    lines.extend(
        [
            "",
            "## Test Summary",
        ]
    )
    if test_summary is None:
        lines.append("- Test: `not run`")
    else:
        lines.extend(
            [
                f"- Test loss: `{format_optional_metric(test_summary['test_loss'])}`",
                f"- Test accuracy: `{format_optional_metric(test_summary['test_accuracy'])}`",
                f"- Test error: `{format_optional_metric(test_summary['test_error'])}`",
                f"- Correct / total: `{test_summary['correct']}` / `{test_summary['total']}`",
            ]
        )
        if test_metrics_path is not None:
            lines.append(f"- Test metrics CSV: `{test_metrics_path.name}`")
        if class_metrics_path is not None:
            lines.append(f"- Per-class metrics CSV: `{class_metrics_path.name}`")
        if confusion_matrix_path is not None:
            lines.append(f"- Confusion matrix CSV: `{confusion_matrix_path.name}`")

    lines.extend(
        [
            "",
            "## Model Structure",
            "```text",
            str(model),
            "```",
            "",
            "## Full Hydra Config",
            "```yaml",
            get_full_hydra_config_yaml(cfg).rstrip(),
            "```",
        ]
    )

    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def train(cfg: DictConfig):
    log.use_root_handlers_if_configured()
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    seed = cfg.seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = hydra.utils.instantiate(cfg.model)
    train_dataloader, val_dataloader, test_dataloader = hydra.utils.instantiate(
        cfg.data
    )
    _optimizer = hydra.utils.instantiate(cfg.optimizer)
    optimizer = _optimizer(model.parameters())

    if cfg.get("scheduler") is not None:
        scheduler = hydra.utils.instantiate(
            cfg.scheduler,
            optimizer=optimizer,
            batches_per_epoch=len(train_dataloader),
        )
    else:
        scheduler = None
    scheduler_step_interval = cfg.get("scheduler_step_interval", "batch")
    if scheduler_step_interval not in ("batch", "epoch"):
        raise ValueError(f"Unsupported scheduler_step_interval: {scheduler_step_interval}")
    # criterion = torch.nn.CrossEntropyLoss()
    if "criterion" in cfg:
        criterion = hydra.utils.instantiate(cfg.criterion)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    max_epoch = cfg.max_epoch
    device = get_device(cfg.device)
    model.to(device)
    criterion.to(device)

    do_val = val_dataloader is not None

    do_early_stopping = cfg.early_stopping_patience > 0
    patience = cfg.early_stopping_patience
    best_val_loss = float("inf")
    patience_counter = 0
    early_stopped = False
    train_metrics: list[dict[str, Any]] = []
    train_step_metrics: list[dict[str, Any]] = []
    global_step = 0
    global_samples_seen = 0
    log_step = int(cfg.log_step)
    checkpoint_dir = output_dir / "checkpoints"
    save_best_checkpoint = cfg.get("checkpoint", {}).get("save_best", True)
    save_last_checkpoint = cfg.get("checkpoint", {}).get("save_last", True)
    best_checkpoint_value = float("inf")
    best_checkpoint_monitor: str | None = None
    saved_checkpoints: dict[str, Path] = {}

    do_debug = cfg.debug

    log.info(f"Hydra Configuration:\n{get_full_hydra_config_yaml(cfg)}")
    log.info(f"output directory: {output_dir}")

    train_start_time = time.perf_counter()

    epoch_bar = tqdm(range(max_epoch), desc="Epochs", unit="epoch")
    for epoch in epoch_bar:
        epoch_start = time.perf_counter()
        should_stop = False
        # bar = tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{max_epoch}")
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        for batch_idx, (inputs, labels) in enumerate(train_dataloader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = compute_loss(criterion, outputs, labels)
            loss.backward()
            optimizer.step()
            if scheduler is not None and scheduler_step_interval == "batch":
                scheduler.step()

            predicted = outputs.argmax(dim=1)
            batch_size = labels.size(0)
            batch_correct = (predicted == labels).sum().item()
            train_loss_sum += loss.item() * batch_size
            train_total += batch_size
            train_correct += batch_correct
            global_step += 1
            global_samples_seen += batch_size
            if global_step % log_step == 0 or batch_idx == len(train_dataloader):
                train_step_metrics.append(
                    {
                        "epoch": epoch + 1,
                        "batch": batch_idx,
                        "global_step": global_step,
                        "samples_seen": global_samples_seen,
                        "train_loss": loss.item(),
                        "train_accuracy": batch_correct / batch_size,
                        "lr": get_optimizer_lrs(optimizer),
                    }
                )
            # bar.set_postfix({"batch_loss": f"{loss.item():.4f}"})

            if do_debug and batch_idx >= 10:
                log.info("Debug mode: stopping after 10 batches")
                break

        train_loss = train_loss_sum / train_total if train_total else 0.0
        train_acc = train_correct / train_total if train_total else 0.0
        val_loss = None
        val_acc = None
        val_correct = None
        val_total = None

        eval_dataloader = val_dataloader if do_val else test_dataloader
        eval_name = "Validation" if do_val else "Test"
        if eval_dataloader is not None:
            val_result = evaluate(model, eval_dataloader, criterion, device)
            val_loss = val_result["loss"]
            val_acc = val_result["accuracy"]
            val_correct = val_result["correct"]
            val_total = val_result["total"]
            # log.info(
            #     f"{eval_name} Loss: {val_loss:.4f}, {eval_name} Accuracy: {val_acc:.4f}"
            # )
            epoch_bar.set_postfix({f"{eval_name} Loss": f"{val_loss:.4f}", f"{eval_name} Accuracy": f"{val_acc:.4f}"})

            if do_early_stopping:
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        log.info(f"Early stopping triggered after {epoch + 1} epochs.")
                        early_stopped = True
                        should_stop = True

        epoch_metrics = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_correct": train_correct,
            "train_total": train_total,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_correct": val_correct,
            "val_total": val_total,
            "lr": get_optimizer_lrs(optimizer),
            "epoch_time_sec": time.perf_counter() - epoch_start,
        }
        train_metrics.append(epoch_metrics)

        if scheduler is not None and scheduler_step_interval == "epoch":
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss if val_loss is not None else train_loss)
            else:
                scheduler.step()

        monitor_name, monitor_value = get_checkpoint_monitor(epoch_metrics)
        if save_last_checkpoint:
            last_checkpoint_path = checkpoint_dir / "last.ckpt"
            save_checkpoint(
                last_checkpoint_path,
                model,
                optimizer,
                cfg,
                epoch_metrics,
                "last",
                monitor_name,
                monitor_value,
            )
            saved_checkpoints["last"] = last_checkpoint_path

        if save_best_checkpoint and monitor_value < best_checkpoint_value:
            best_checkpoint_value = monitor_value
            best_checkpoint_monitor = monitor_name
            best_checkpoint_path = checkpoint_dir / "best.ckpt"
            save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer,
                cfg,
                epoch_metrics,
                "best",
                monitor_name,
                monitor_value,
            )
            saved_checkpoints["best"] = best_checkpoint_path

        if should_stop:
            break

    train_end_time = time.perf_counter()
    train_duration = train_end_time - train_start_time
    train_metrics_path = output_dir / "train_metrics.csv"
    train_step_metrics_path = output_dir / "train_loss_steps.csv"
    write_csv(
        train_metrics_path,
        train_metrics,
        [
            "epoch",
            "global_step",
            "train_loss",
            "train_accuracy",
            "train_correct",
            "train_total",
            "val_loss",
            "val_accuracy",
            "val_correct",
            "val_total",
            "lr",
            "epoch_time_sec",
        ],
    )
    write_csv(
        train_step_metrics_path,
        train_step_metrics,
        [
            "epoch",
            "batch",
            "global_step",
            "samples_seen",
            "train_loss",
            "train_accuracy",
            "lr",
        ],
    )

    test_summary = None
    test_result = None
    test_duration = None
    test_metrics_path = None
    class_metrics_path = None
    confusion_matrix_path = None
    num_classes = getattr(model, "num_classes", 10)
    class_names = get_class_names(test_dataloader, num_classes)

    if cfg.get("test", True):
        log.info("Evaluating on test set...")
        test_start_time = time.perf_counter()
        test_result = evaluate(
            model, test_dataloader, criterion, device, num_classes=len(class_names)
        )
        test_end_time = time.perf_counter()
        test_duration = test_end_time - test_start_time
        test_summary = {
            "test_loss": test_result["loss"],
            "test_accuracy": test_result["accuracy"],
            "test_error": test_result["error"],
            "correct": test_result["correct"],
            "total": test_result["total"],
        }
        test_metrics_path = output_dir / "test_metrics.csv"
        write_csv(
            test_metrics_path,
            [test_summary],
            ["test_loss", "test_accuracy", "test_error", "correct", "total"],
        )

        confusion = test_result["confusion"]
        class_metrics_path = output_dir / "test_class_metrics.csv"
        write_csv(
            class_metrics_path,
            build_class_metrics(confusion, class_names),
            ["class", "support", "correct", "accuracy"],
        )
        confusion_matrix_path = output_dir / "test_confusion_matrix.csv"
        write_confusion_matrix(confusion_matrix_path, confusion, class_names)
        log.info(
            f"Test Loss: {test_summary['test_loss']:.4f}, Test Accuracy: {test_summary['test_accuracy']:.4f}"
        )

    visualization_paths = make_visualizations(
        output_dir=output_dir,
        model=model,
        train_metrics=train_metrics,
        train_step_metrics=train_step_metrics,
        test_result=test_result,
        class_names=class_names,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        device=device,
        data_cfg=cfg.data,
        seed=seed,
    )
    log.info(
        f"Saved {len(visualization_paths)} visualization PDFs to {output_dir / 'vis'}"
    )

    write_report(
        output_dir=output_dir,
        cfg=cfg,
        model=model,
        train_metrics=train_metrics,
        train_metrics_path=train_metrics_path,
        train_step_metrics_path=train_step_metrics_path,
        checkpoints=saved_checkpoints,
        best_checkpoint_monitor=best_checkpoint_monitor,
        best_checkpoint_value=best_checkpoint_value
        if best_checkpoint_monitor is not None
        else None,
        test_summary=test_summary,
        test_metrics_path=test_metrics_path,
        class_metrics_path=class_metrics_path,
        confusion_matrix_path=confusion_matrix_path,
        visualization_paths=visualization_paths,
        early_stopped=early_stopped,
        train_duration=train_duration,
        test_duration=test_duration,
    )


@hydra.main(version_base="1.3", config_path="./conf", config_name="train.yaml")
def main(cfg: DictConfig):
    train(cfg)


if __name__ == "__main__":
    main()
