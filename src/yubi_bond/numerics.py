"""Order-fixed summation primitives.

``np.sum`` / ``np.add.reduce`` may re-associate (pairwise) depending on array
length and memory layout, so the same bond could differ in the last bit when
priced alone vs inside a batch.  ``np.cumsum`` is defined as a strictly
sequential running sum, so ``seqsum(x)[j]`` depends only on column ``j`` of ``x``.
"""

from __future__ import annotations

import numpy as np


def seqsum(a: np.ndarray) -> np.ndarray:
    """Sum over axis 0 in strict row order (0, 1, 2, ...)."""
    if a.shape[0] == 0:
        return np.zeros(a.shape[1:], dtype=a.dtype)
    return np.cumsum(a, axis=0)[-1]
