"""Optional PyTorch SAKT challenger.

Importing this module is safe without torch; constructing/training the model
raises a clear error telling the user to install the ``kt`` extra.
"""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised only in minimal environments
    torch = None
    nn = None


if nn is not None:

    class Sakt(nn.Module):
        """Causal transformer over (previous interaction, next item) pairs."""

        def __init__(
            self,
            n_items: int,
            d_model: int = 64,
            nhead: int = 4,
            num_layers: int = 2,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.n_items = n_items
            self.interaction_embedding = nn.Embedding(2 * n_items + 1, d_model, padding_idx=0)
            self.item_embedding = nn.Embedding(n_items + 1, d_model, padding_idx=0)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.output = nn.Linear(d_model, 1)

        def forward(self, interactions, next_items):
            sequence_length = interactions.shape[1]
            # Strictly upper triangular: position t cannot attend to itself or
            # any future position. The input at t already excludes target t.
            mask = torch.triu(
                torch.ones(
                    sequence_length, sequence_length, dtype=torch.bool, device=interactions.device
                ),
                diagonal=1,
            )
            hidden = self.interaction_embedding(interactions) + self.item_embedding(next_items)
            hidden = self.encoder(hidden, mask=mask)
            return self.output(hidden).squeeze(-1)

else:

    class Sakt:  # pragma: no cover - simple dependency error path
        def __init__(self, *args, **kwargs):
            raise ImportError("SAKT requires PyTorch; install MasteryLoop with the 'kt' extra")
