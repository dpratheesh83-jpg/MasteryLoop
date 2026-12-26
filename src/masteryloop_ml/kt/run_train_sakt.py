"""Train the optional SAKT challenger on encoded learner sequences.

This entry point intentionally requires the ``kt`` extra. The default serving
path remains the dependency-free BKT model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.sequences import build_sequences, encode_item_vocabulary
from .encoding import IGNORE_INDEX, encode_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/kt_interactions.parquet")
    parser.add_argument("--output", default="artifacts/sakt.pt")
    args = parser.parse_args()
    try:
        import torch
        from torch import nn

        from .sakt import Sakt
    except ImportError as exc:
        raise SystemExit(f"SAKT training requires the kt extra: {exc}") from exc
    frame = pd.read_parquet(args.input)
    sequences = build_sequences(frame)
    vocabulary = encode_item_vocabulary(sequences)
    # Map external item IDs to contiguous zero-based indices.
    encoded_sequences = [
        {
            "items": [vocabulary[str(item)] for item in sequence["items"]],
            "corrects": sequence["corrects"],
        }
        for sequence in sequences
    ]
    encoded = [
        encode_sequence(s["items"], s["corrects"], len(vocabulary)) for s in encoded_sequences
    ]
    interactions = torch.tensor(np.stack([row[0] for row in encoded]), dtype=torch.long)
    next_items = torch.tensor(np.stack([row[1] for row in encoded]), dtype=torch.long)
    targets = torch.tensor(np.stack([row[2] for row in encoded]), dtype=torch.long)
    model = Sakt(len(vocabulary))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(5):
        optimizer.zero_grad()
        logits = model(interactions, next_items)
        mask = targets != IGNORE_INDEX
        loss = loss_fn(logits[mask], targets[mask].float())
        loss.backward()
        optimizer.step()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocabulary": vocabulary}, output)
    print(f"saved SAKT model to {output}")


if __name__ == "__main__":
    main()
