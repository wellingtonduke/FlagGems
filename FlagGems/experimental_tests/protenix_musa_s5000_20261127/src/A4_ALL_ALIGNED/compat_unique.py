"""Correct uniform int64 metadata without the failing MUSA radix sweep.

Reuse registered FlagGems min/max, zero and full operations. No new GPU kernel,
no native unique retry, and no change for heterogeneous inputs.
"""
import functools
import torch

def repair(fn):
    @functools.wraps(fn)
    def unique(in0, sorted=True, return_inverse=False, return_counts=False):
        n = in0.numel()
        if (in0.device.type == 'musa' and in0.dtype == torch.int64
                and in0.is_contiguous() and 1024 < n <= 8192):
            low, high = in0.min(), in0.max()
            if low.item() == high.item():
                values = low.reshape(1)
                inverse = torch.zeros_like(in0, dtype=torch.int64) if return_inverse else None
                counts = torch.full((1,), n, dtype=torch.int64, device=in0.device) if return_counts else None
                return values, inverse, counts
        return fn(in0, sorted=sorted, return_inverse=return_inverse, return_counts=return_counts)
    return unique
