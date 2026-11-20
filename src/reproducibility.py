from __future__ import annotations

import random

import numpy as np
import torch


def set_reproducibility(seed: int) -> None:
    """Seed the relevant random number generators."""
    random.seed(seed)                      # Python
    np.random.seed(seed)                   # NumPy
    torch.manual_seed(seed)                # PyTorch CPU (also seeds CUDA lazily)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)   # PyTorch CUDA, all GPUs
    # cuDNN: deterministic kernels, no autotuner (which can pick different
    # algorithms from run to run)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Seed a DataLoader worker from PyTorch's worker seed."""
    # PyTorch gives each worker a different base seed derived from the
    # DataLoader's generator. NumPy needs a seed in [0, 2**32 - 1].
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Return a seeded torch.Generator used for deterministic shuffling."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator