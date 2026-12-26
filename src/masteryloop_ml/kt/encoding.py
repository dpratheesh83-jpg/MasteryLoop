"""Torch-free, causal SAKT sequence encoding.

The encoding contract is tested independently of torch: interactions[t] must
contain only observations before next_items[t], and PAD must never collide with
an item/interaction symbol. Item indices are zero-based; next-item embeddings
are shifted by one to reserve zero for padding.
"""

from __future__ import annotations

import numpy as np

PAD = 0
IGNORE_INDEX = -100


def encode_interaction(item_index: int, correct: bool, n_items: int) -> int:
    """Encode a zero-based item/response as a nonzero interaction symbol."""
    if item_index < 0 or item_index >= n_items:
        raise ValueError("item index outside the zero-based vocabulary")
    return int(item_index) + 1 + (n_items if correct else 0)


def encode_sequence(items, corrects, n_items: int, max_len: int = 200):
    """Return left-padded ``(interactions, next_items, targets)`` arrays.

    ``interactions[0]`` is PAD because no answer has been observed yet. Each
    subsequent interaction is constructed from the preceding item/response.
    """
    if len(items) != len(corrects):
        raise ValueError("items and corrects must have equal length")
    items = [int(i) for i in items][-max_len:]
    corrects = [bool(c) for c in corrects][-len(items) :]
    if any(i < 0 or i >= n_items for i in items):
        raise ValueError("item index outside the zero-based vocabulary")
    interactions = [PAD] + [
        encode_interaction(item, correct, n_items)
        for item, correct in zip(items[:-1], corrects[:-1], strict=True)
    ]
    next_items = [item + 1 for item in items]
    targets = [int(correct) for correct in corrects]
    padding = max_len - len(next_items)
    return (
        np.array([PAD] * padding + interactions, dtype=np.int64),
        np.array([PAD] * padding + next_items, dtype=np.int64),
        np.array([IGNORE_INDEX] * padding + targets, dtype=np.int64),
    )
