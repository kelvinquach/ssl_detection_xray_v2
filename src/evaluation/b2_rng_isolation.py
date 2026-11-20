"""Isolate PyTorch RNG for B2 offline evaluation.

The caller supplies the seed and controls the scope of this context.
This module does not authorize or define an evaluation RNG protocol.
"""

from contextlib import contextmanager

import torch


@contextmanager
def isolated_b2_torch_rng(*, seed: int, cuda_devices):
    """Temporarily seed PyTorch RNG without changing caller RNG state."""

    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("B2_RNG_INVALID_SEED")

    if not isinstance(cuda_devices, (tuple, list)):
        raise TypeError("B2_RNG_DEVICES_MUST_BE_SEQUENCE")

    if any(type(device) is not int for device in cuda_devices):
        raise ValueError("B2_RNG_INVALID_DEVICE_INDEX")

    if len(set(cuda_devices)) != len(cuda_devices):
        raise ValueError("B2_RNG_DUPLICATE_DEVICE_INDEX")

    available_devices = torch.cuda.device_count()

    if any(
        device < 0 or device >= available_devices
        for device in cuda_devices
    ):
        raise ValueError("B2_RNG_DEVICE_OUT_OF_RANGE")

    with torch.random.fork_rng(
        devices=list(cuda_devices),
        enabled=True,
    ):
        torch.manual_seed(seed)
        yield
