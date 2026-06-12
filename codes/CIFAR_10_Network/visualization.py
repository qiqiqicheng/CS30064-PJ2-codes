from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CIFAR_10_MEAN = (0.4913997551666284, 0.48215855929893703, 0.4465309133731618)
CIFAR_10_STD = (0.24703225141799082, 0.24348516474564, 0.2615878392604963)


def _save_pdf(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _denormalize(image: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CIFAR_10_MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(CIFAR_10_STD, device=image.device).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1)


def _image_for_plot(image: torch.Tensor, normalized: bool = False) -> np.ndarray:
    image = image.detach().cpu()
    if normalized:
        image = _denormalize(image)
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def _normalize_map(feature_map: torch.Tensor) -> np.ndarray:
    feature_map = feature_map.detach().cpu().float()
    min_value = feature_map.min()
    max_value = feature_map.max()
    return ((feature_map - min_value) / (max_value - min_value + 1e-8)).numpy()


def _get_random_batch(
    dataloader: torch.utils.data.DataLoader,
    sample_count: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dataset = dataloader.dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:sample_count].tolist()
    samples = [dataset[index] for index in indices]
    images = torch.stack([sample[0] for sample in samples])
    labels = torch.tensor([int(sample[1]) for sample in samples], dtype=torch.long)
    return images, labels


def _find_first_conv(model: torch.nn.Module) -> torch.nn.Conv2d:
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            return module
    raise ValueError("No Conv2d layer found in model.")


def _find_last_conv(model: torch.nn.Module) -> torch.nn.Conv2d:
    conv_layers = [module for module in model.modules() if isinstance(module, torch.nn.Conv2d)]
    if not conv_layers:
        raise ValueError("No Conv2d layer found in model.")
    return conv_layers[-1]


def _resolve_base_index(dataset: torch.utils.data.Dataset, index: int) -> tuple[torch.utils.data.Dataset, int]:
    while isinstance(dataset, torch.utils.data.Subset):
        index = int(dataset.indices[index])
        dataset = dataset.dataset
    return dataset, index


def _augmentation_enabled(data_cfg: Any) -> bool:
    return any(
        bool(data_cfg.get(key, False))
        for key in ("use_crop", "use_flip", "use_autoaugment", "use_cutout")
    )


def plot_loss_curves(
    train_metrics: list[dict[str, Any]],
    train_step_metrics: list[dict[str, Any]],
    vis_dir: Path,
    eval_name: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))

    steps = [row["global_step"] for row in train_step_metrics]
    train_losses = [row["train_loss"] for row in train_step_metrics]
    ax.plot(steps, train_losses, label="train loss", linewidth=1.2, alpha=0.85)

    val_rows = [row for row in train_metrics if row["val_loss"] is not None]
    if val_rows:
        val_steps = [row["global_step"] for row in val_rows]
        val_losses = [row["val_loss"] for row in val_rows]
        ax.plot(val_steps, val_losses, marker="o", label=f"{eval_name.lower()} loss", linewidth=1.8)

    ax.set_title(f"Train and {eval_name} Loss")
    ax.set_xlabel("Global step")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend()
    return _save_pdf(fig, vis_dir / "loss_curves.pdf")


def plot_accuracy_curves(train_metrics: list[dict[str, Any]], vis_dir: Path, eval_name: str) -> Path:
    epochs = [row["epoch"] for row in train_metrics]
    train_acc = [row["train_accuracy"] * 100 for row in train_metrics]
    val_rows = [row for row in train_metrics if row["val_accuracy"] is not None]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_acc, marker="o", label="train accuracy", linewidth=1.8)

    best_train_idx = int(np.argmax(train_acc))
    ax.scatter(epochs[best_train_idx], train_acc[best_train_idx], color="tab:blue", s=60, zorder=3)
    ax.annotate(
        f"best train {train_acc[best_train_idx]:.2f}%",
        (epochs[best_train_idx], train_acc[best_train_idx]),
        xytext=(8, 8),
        textcoords="offset points",
    )

    if val_rows:
        val_epochs = [row["epoch"] for row in val_rows]
        val_acc = [row["val_accuracy"] * 100 for row in val_rows]
        ax.plot(val_epochs, val_acc, marker="s", label=f"{eval_name.lower()} accuracy", linewidth=1.8)
        best_val_idx = int(np.argmax(val_acc))
        ax.scatter(val_epochs[best_val_idx], val_acc[best_val_idx], color="tab:orange", s=60, zorder=3)
        ax.annotate(
            f"best {eval_name.lower()} {val_acc[best_val_idx]:.2f}%",
            (val_epochs[best_val_idx], val_acc[best_val_idx]),
            xytext=(8, -18),
            textcoords="offset points",
        )

    ax.set_title(f"Train and {eval_name} Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend()
    return _save_pdf(fig, vis_dir / "accuracy_curves.pdf")


def plot_confusion_matrix(confusion: torch.Tensor, class_names: list[str], vis_dir: Path) -> Path:
    counts = confusion.detach().cpu().numpy()
    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized accuracy")

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    for row_idx in range(counts.shape[0]):
        for col_idx in range(counts.shape[1]):
            color = "white" if normalized[row_idx, col_idx] > 0.5 else "black"
            ax.text(col_idx, row_idx, str(counts[row_idx, col_idx]), ha="center", va="center", color=color, fontsize=8)

    return _save_pdf(fig, vis_dir / "confusion_matrix.pdf")


def plot_first_layer_kernels(model: torch.nn.Module, vis_dir: Path) -> Path:
    conv = _find_first_conv(model)
    weights = conv.weight.detach().cpu()
    filters = weights[: min(weights.size(0), 64)]
    cols = min(8, filters.size(0))
    rows = math.ceil(filters.size(0) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.4))
    axes = np.atleast_1d(axes).reshape(rows, cols)

    for idx, axis in enumerate(axes.flat):
        axis.axis("off")
        if idx >= filters.size(0):
            continue
        kernel = filters[idx]
        if kernel.size(0) == 3:
            kernel = kernel.permute(1, 2, 0)
            kernel = (kernel - kernel.min()) / (kernel.max() - kernel.min() + 1e-8)
            axis.imshow(kernel.numpy())
        else:
            axis.imshow(_normalize_map(kernel.mean(dim=0)), cmap="gray")
        axis.set_title(str(idx), fontsize=8)

    fig.suptitle("First Convolution Kernels")
    return _save_pdf(fig, vis_dir / "first_layer_kernels.pdf")


def plot_wrn_feature_maps(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: list[str],
    device: torch.device,
    vis_dir: Path,
    normalized: bool,
    max_channels: int = 8,
) -> list[Path]:
    if model.__class__.__name__ != "WideResNet":
        return []

    targets = [("conv_1", model.conv_1), ("stage_3", model.stage_3)]
    activations: dict[str, torch.Tensor] = {}
    handles = [
        module.register_forward_hook(lambda _module, _inputs, output, name=name: activations.__setitem__(name, output.detach().cpu()))
        for name, module in targets
    ]

    model.eval()
    with torch.no_grad():
        model(images.to(device))

    for handle in handles:
        handle.remove()

    paths = []
    for layer_name, _module in targets:
        feature_maps = activations[layer_name]
        channels = min(max_channels, feature_maps.size(1))
        fig, axes = plt.subplots(images.size(0), channels + 1, figsize=((channels + 1) * 1.35, images.size(0) * 1.6))
        axes = np.atleast_2d(axes)

        for sample_idx in range(images.size(0)):
            axes[sample_idx, 0].imshow(_image_for_plot(images[sample_idx], normalized))
            axes[sample_idx, 0].set_title(class_names[int(labels[sample_idx])], fontsize=8)
            axes[sample_idx, 0].axis("off")
            for channel_idx in range(channels):
                axes[sample_idx, channel_idx + 1].imshow(_normalize_map(feature_maps[sample_idx, channel_idx]), cmap="viridis")
                axes[sample_idx, channel_idx + 1].set_title(f"ch {channel_idx}", fontsize=8)
                axes[sample_idx, channel_idx + 1].axis("off")

        fig.suptitle(f"WideResNet Feature Maps: {layer_name}")
        paths.append(_save_pdf(fig, vis_dir / f"feature_maps_{layer_name}.pdf"))

    return paths


def plot_grad_cam(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: list[str],
    device: torch.device,
    vis_dir: Path,
    normalized: bool,
) -> Path:
    target_layer = _find_last_conv(model)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def forward_hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        activations.clear()
        gradients.clear()
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(forward_hook)
    model.eval()

    rows = images.size(0)
    fig, axes = plt.subplots(rows, 3, figsize=(8, rows * 2.4))
    axes = np.atleast_2d(axes)

    for sample_idx in range(rows):
        image = images[sample_idx : sample_idx + 1].to(device)
        model.zero_grad(set_to_none=True)
        output = model(image)
        predicted = int(output.argmax(dim=1).item())
        output[0, predicted].backward()

        activation = activations[0].detach()
        gradient = gradients[0].detach()
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_np = cam.detach().cpu().numpy()
        base_np = _image_for_plot(images[sample_idx], normalized)

        axes[sample_idx, 0].imshow(base_np)
        axes[sample_idx, 0].set_title(f"true: {class_names[int(labels[sample_idx])]}", fontsize=9)
        axes[sample_idx, 1].imshow(cam_np, cmap="jet")
        axes[sample_idx, 1].set_title("Grad-CAM", fontsize=9)
        axes[sample_idx, 2].imshow(base_np)
        axes[sample_idx, 2].imshow(cam_np, cmap="jet", alpha=0.45)
        axes[sample_idx, 2].set_title(f"pred: {class_names[predicted]}", fontsize=9)
        for axis in axes[sample_idx]:
            axis.axis("off")

    handle.remove()
    fig.suptitle("Grad-CAM for Predicted Classes")
    return _save_pdf(fig, vis_dir / "grad_cam.pdf")


def plot_augmentation_examples(
    train_dataloader: torch.utils.data.DataLoader,
    class_names: list[str],
    seed: int,
    vis_dir: Path,
    normalized: bool,
    sample_count: int = 2,
) -> Path:
    dataset = train_dataloader.dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:sample_count].tolist()

    fig, axes = plt.subplots(sample_count, 2, figsize=(5, sample_count * 2.4))
    axes = np.atleast_2d(axes)

    for row_idx, outer_index in enumerate(indices):
        base_dataset, base_index = _resolve_base_index(dataset, outer_index)
        original = Image.fromarray(base_dataset.data[base_index])
        augmented, label = dataset[outer_index]

        axes[row_idx, 0].imshow(original)
        axes[row_idx, 0].set_title(f"original: {class_names[int(label)]}", fontsize=9)
        axes[row_idx, 1].imshow(_image_for_plot(augmented, normalized))
        axes[row_idx, 1].set_title("augmented", fontsize=9)
        axes[row_idx, 0].axis("off")
        axes[row_idx, 1].axis("off")

    fig.suptitle("Data Augmentation Examples")
    return _save_pdf(fig, vis_dir / "augmentation_examples.pdf")


def make_visualizations(
    output_dir: Path,
    model: torch.nn.Module,
    train_metrics: list[dict[str, Any]],
    train_step_metrics: list[dict[str, Any]],
    test_result: dict[str, Any] | None,
    class_names: list[str],
    train_dataloader: torch.utils.data.DataLoader,
    test_dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    data_cfg: Any,
    seed: int,
) -> list[Path]:
    vis_dir = output_dir / "vis"
    normalized = bool(data_cfg.get("normalize", False))
    eval_name = "Validation" if data_cfg.get("val_ratio", 0) else "Evaluation"
    paths = [
        plot_loss_curves(train_metrics, train_step_metrics, vis_dir, eval_name),
        plot_accuracy_curves(train_metrics, vis_dir, eval_name),
    ]

    if test_result is not None and test_result["confusion"] is not None:
        paths.append(plot_confusion_matrix(test_result["confusion"], class_names, vis_dir))

    paths.append(plot_first_layer_kernels(model, vis_dir))

    images, labels = _get_random_batch(test_dataloader, sample_count=2, seed=seed + 1)
    paths.extend(plot_wrn_feature_maps(model, images, labels, class_names, device, vis_dir, normalized))
    paths.append(plot_grad_cam(model, images, labels, class_names, device, vis_dir, normalized))

    if _augmentation_enabled(data_cfg):
        paths.append(plot_augmentation_examples(train_dataloader, class_names, seed + 2, vis_dir, normalized))

    return paths
