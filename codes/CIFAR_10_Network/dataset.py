import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from autoaugment import CIFAR10Policy, CutoutAfterToTensor

# from https://discuss.pytorch.org/t/how-to-calculate-the-mean-and-the-std-of-cifar10-data/115222
CIFAR_10_MEAN = [0.4913997551666284, 0.48215855929893703, 0.4465309133731618]
CIFAR_10_STD = [0.24703225141799082, 0.24348516474564, 0.2615878392604963]


def get_dataloaders(
    data_dir: str,
    batch_size: int,
    num_worker: int,
    pin_memory: bool,
    val_ratio: float,
    # augmentation parameters
    use_crop: bool = False,
    use_flip: bool = False,
    use_autoaugment: bool = False,
    use_cutout: bool = False,
    cutout_prob: float = 0.5,
    cutout_size: int = 16,
    normalize: bool = False,
) -> tuple[DataLoader, DataLoader | None, DataLoader]:
    """
    Args:
        data_dir (str): _description_
        batch_size (int): _description_
        num_worker (int): _description_
        pin_memory (bool): _description_
        use_crop (bool, optional): padding 4 than random crop
        use_flip (bool, optional): random horizontal flip
        use_autoaugment (bool, optional): CIFAR-10 AutoAugment policy
        use_cutout (bool, optional): randomly cut out a square patch from the image with a given probability
        cutout_prob (float, optional): _description_. Defaults to 0.5.
        cutout_size (int, optional): _description_. Defaults to 16.
    """
    data_mean = torch.tensor(CIFAR_10_MEAN, dtype=torch.float32)
    data_mean_int = tuple(int(255 * value) for value in CIFAR_10_MEAN)

    train_transforms = []
    if use_crop:
        train_transforms.append(
            transforms.RandomCrop(32, padding=4, fill=data_mean_int)
        )

    if use_flip:
        train_transforms.append(transforms.RandomHorizontalFlip(p=0.5))

    if use_autoaugment:
        train_transforms.append(CIFAR10Policy(fillcolor=data_mean_int))

    train_transforms.append(transforms.ToTensor())

    if use_cutout:
        cutout = CutoutAfterToTensor(n_holes=1, length=cutout_size, fill_color=data_mean)
        if cutout_prob >= 1.0:
            train_transforms.append(cutout)
        else:
            train_transforms.append(transforms.RandomApply([cutout], p=cutout_prob))

    if normalize:
        train_transforms.append(
            transforms.Normalize(mean=CIFAR_10_MEAN, std=CIFAR_10_STD)
        )

    train_transform = transforms.Compose(train_transforms)
    test_transforms = [transforms.ToTensor()]
    if normalize:
        test_transforms.append(transforms.Normalize(mean=CIFAR_10_MEAN, std=CIFAR_10_STD))
    test_transform = transforms.Compose(test_transforms)

    full_trainset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=None
    )
    total_samples = len(full_trainset)
    val_samples = int(total_samples * val_ratio)
    train_samples = total_samples - val_samples

    indices = torch.randperm(total_samples).tolist()
    train_indices = indices[:train_samples]
    val_indices = indices[train_samples:]

    trainset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    trainset = torch.utils.data.Subset(trainset, train_indices)
    trainloader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_worker,
        pin_memory=pin_memory,
    )

    if val_samples > 0:
        valset = datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=test_transform
        )
        valset = torch.utils.data.Subset(valset, val_indices)
        valloader = DataLoader(
            valset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_worker,
            pin_memory=pin_memory,
        )
    else:
        valloader = None

    testset = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )
    testloader = DataLoader(
        testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_worker,
        pin_memory=pin_memory,
    )

    return trainloader, valloader, testloader
