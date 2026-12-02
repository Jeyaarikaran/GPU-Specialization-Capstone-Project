"""Data, logging, reproducibility, and hardware utilities."""
import json
import logging
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog',
           'frog', 'horse', 'ship', 'truck']
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Reproducible splits and seeds; GPU operations can still be nondeterministic.
    torch.backends.cudnn.benchmark = False


def make_loaders(data_dir, batch_size, workers, seed, device, smoke=False):
    training_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    evaluation_transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    if smoke:
        train_aug = datasets.FakeData(size=64, image_size=(3, 32, 32),
                                      num_classes=10, transform=training_transform)
        train_eval = datasets.FakeData(size=64, image_size=(3, 32, 32),
                                       num_classes=10, transform=evaluation_transform)
        test = datasets.FakeData(size=32, image_size=(3, 32, 32), num_classes=10,
                                 transform=evaluation_transform, random_offset=1000)
        val_size = 16
    else:
        train_aug = datasets.CIFAR10(data_dir, train=True, download=True,
                                     transform=training_transform)
        train_eval = datasets.CIFAR10(data_dir, train=True, download=False,
                                      transform=evaluation_transform)
        test = datasets.CIFAR10(data_dir, train=False, download=True,
                                transform=evaluation_transform)
        val_size = 5000
    indices = torch.randperm(len(train_aug), generator=torch.Generator().manual_seed(seed)).tolist()
    val = Subset(train_eval, indices[:val_size])
    train = Subset(train_aug, indices[val_size:])
    options = dict(batch_size=batch_size, num_workers=workers,
                   pin_memory=(device.type == 'cuda'), persistent_workers=(workers > 0))
    return (DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed), **options),
            DataLoader(val, shuffle=False, **options),
            DataLoader(test, shuffle=False, **options))


def setup_logging(path):
    logger = logging.getLogger('capstone')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, mode='w', encoding='utf-8')):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def hardware_information(device):
    info = {
        'python': platform.python_version(), 'platform': platform.platform(),
        'cpu': platform.processor() or platform.machine(),
        'logical_cpu_count': os.cpu_count(), 'cpu_threads': torch.get_num_threads(),
        'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
        'cuda_build_version': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
        'device_used': str(device), 'gpu_count': torch.cuda.device_count(),
    }
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        info.update(gpu_name=properties.name, gpu_memory_bytes=properties.total_memory,
                    compute_capability=list(torch.cuda.get_device_capability(device)),
                    cudnn_version=torch.backends.cudnn.version())
    try:
        output = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=15)
        info['nvidia_smi'] = output.stdout if output.returncode == 0 else output.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        info['nvidia_smi'] = f'Unavailable: {exc}'
    return info


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
