"""
rnn_model.py
------------
GRU-based denoising model inspired by RNNoise.

Architecture
~~~~~~~~~~~~
Input  : (batch, seq_len, INPUT_DIM=23)  — 22 Bark-band log-energies + 1 pitch
Hidden : Three stacked GRU layers (configurable hidden size)
Output : (batch, seq_len, OUTPUT_DIM=22) — per-band gain ∈ (0, 1) via Sigmoid

Design decisions
~~~~~~~~~~~~~~~~
* Three GRU layers give the model enough temporal depth to distinguish
  stationary hums (noise) from the amplitude-modulated pattern of speech.
* Sigmoid final activation constrains gains to (0, 1) as required by the
  Ideal Ratio Mask formulation.
* The model is intentionally lightweight: with hidden_size=64 it has ~80 k
  parameters, comfortably executable in <0.5 ms on a modern CPU.
"""

import torch
import torch.nn as nn


INPUT_DIM  = 23   # 22 Bark-band log-energies + 1 normalised pitch
OUTPUT_DIM = 22   # 22 ideal-ratio-mask gains


class DenoisingRNN(nn.Module):
    """
    Lightweight GRU-based denoiser.

    Parameters
    ----------
    hidden_size : int
        Width of each GRU layer.  Default 64 keeps inference under 1 ms.
    num_layers  : int
        Number of stacked GRU layers.  Default 3.
    dropout     : float
        Dropout applied between GRU layers (ignored when num_layers == 1).
    """

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int  = 3,
        dropout: float   = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # Input projection: lifts 23-dim input to hidden_size
        self.input_proj = nn.Linear(INPUT_DIM, hidden_size)
        self.input_act  = nn.Tanh()

        # Stacked GRUs — batch_first=True means (batch, seq, features)
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output head: hidden_size → 22 gains ∈ (0, 1)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, OUTPUT_DIM),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (batch, seq_len, INPUT_DIM)
        h : (num_layers, batch, hidden_size)  — GRU hidden state (optional)

        Returns
        -------
        gains  : (batch, seq_len, OUTPUT_DIM)  — per-band gains ∈ (0, 1)
        h_next : (num_layers, batch, hidden_size) — updated hidden state
        """
        # Project input
        projected = self.input_act(self.input_proj(x))   # (B, T, H)

        # GRU
        gru_out, h_next = self.gru(projected, h)          # (B, T, H)

        # Output head applied to every timestep
        gains = self.output_proj(gru_out)                  # (B, T, 22)
        return gains, h_next

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return a zeroed initial hidden state."""
        return torch.zeros(
            self.num_layers, batch_size, self.hidden_size, device=device
        )

    # ------------------------------------------------------------------
    # Convenience: single-frame streaming inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def infer_frame(
        self,
        features: torch.Tensor,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Single-frame inference for the real-time C++ bridge.

        Parameters
        ----------
        features : (1, 1, INPUT_DIM)  — one frame
        h        : hidden state (or None for zero init)

        Returns
        -------
        gains  : (22,) numpy-compatible tensor
        h_next : updated hidden state
        """
        if h is None:
            h = self.init_hidden(1, features.device)
        gains, h_next = self.forward(features, h)
        return gains.squeeze(0).squeeze(0), h_next


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = DenoisingRNN()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"DenoisingRNN  |  hidden=64, layers=3  |  params: {total_params:,}")

    dummy = torch.randn(4, 64, INPUT_DIM)
    gains, h = model(dummy)
    print(f"Input  shape : {dummy.shape}")
    print(f"Output shape : {gains.shape}")      # (4, 64, 22)
    print(f"Hidden shape : {h.shape}")          # (3, 4, 64)
    print(f"Gain range   : [{gains.min():.4f}, {gains.max():.4f}]")  # should be (0,1)
