"""
GRU — Gated Recurrent Unit (2014)

Reference: "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation"
arXiv: 1406.1078
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import Config, get_config


class GRUCell(nn.Module):
    """
    GRU Cell - simplified gated unit.

    Paper section mapping:
    - Section 2: GRU -> Reset gate, Update gate, New gate
    - Equations:
        r_t = σ(W_r · [h_{t-1}, x_t] + b_r)  (reset gate)
        z_t = σ(W_z · [h_{t-1}, x_t] + b_z)  (update gate)
        \tilde{h}_t = tanh(W · [r_t ⊙ h_{t-1}, x_t] + b)  (candidate hidden)
        h_t = (1 - z_t) ⊙ h_{t-1} + z_t ⊙ \tilde{h}_t
    """

    def __init__(self, input_size: int, hidden_size: int, bias: bool = True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias

        # Combined linear for reset and update gates
        self.gates = nn.Linear(input_size + hidden_size, 2 * hidden_size, bias=bias)
        # Linear for candidate hidden state
        self.candidate = nn.Linear(input_size + hidden_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([x, h_prev], dim=1)

        # Reset and update gates
        gates = self.gates(combined)
        r_gate = torch.sigmoid(gates[:, :self.hidden_size])  # reset gate
        z_gate = torch.sigmoid(gates[:, self.hidden_size:])  # update gate

        # Candidate hidden state
        combined_reset = torch.cat([x, r_gate * h_prev], dim=1)
        h_tilde = torch.tanh(self.candidate(combined_reset))

        # New hidden state
        h_next = (1 - z_gate) * h_prev + z_gate * h_tilde

        return h_next


class GRU(nn.Module):
    """
    Multi-layer GRU.

    Paper section mapping:
    - Section 2: GRU Architecture -> GRUCell
    - Section 3: Encoder-Decoder -> Stack GRU layers
    - Deep GRU: Stack multiple layers
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        input_size = config.model_kwargs.get("input_size", 10)
        hidden_size = config.model_kwargs.get("hidden_size", 128)
        num_layers = config.model_kwargs.get("num_layers", 2)
        dropout = config.model_kwargs.get("dropout", 0.0)
        bidirectional = config.model_kwargs.get("bidirectional", False)
        batch_first = config.model_kwargs.get("batch_first", True)

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            layer_input_size = input_size if layer == 0 else hidden_size * (2 if bidirectional else 1)
            self.cells.append(GRUCell(layer_input_size, hidden_size))
            if bidirectional:
                self.cells.append(GRUCell(layer_input_size, hidden_size))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor, hidden: torch.Tensor = None) -> tuple:
        if not self.batch_first:
            x = x.transpose(0, 1)

        batch_size, seq_len, _ = x.shape
        num_directions = 2 if self.bidirectional else 1

        if hidden is None:
            h_0 = x.new_zeros(self.num_layers * num_directions, batch_size, self.hidden_size)
        else:
            h_0 = hidden

        layer_outputs = x
        h_n = []

        for layer_idx in range(self.num_layers):
            if self.bidirectional:
                cell_fwd = self.cells[layer_idx * 2]
                cell_bwd = self.cells[layer_idx * 2 + 1]

                h_fwd = h_0[layer_idx * 2]
                h_bwd = h_0[layer_idx * 2 + 1]

                outputs_fwd = []
                outputs_bwd = []

                for t in range(seq_len):
                    h_fwd = cell_fwd(layer_outputs[:, t, :], h_fwd)
                    outputs_fwd.append(h_fwd)

                    h_bwd = cell_bwd(layer_outputs[:, seq_len - 1 - t, :], h_bwd)
                    outputs_bwd.append(h_bwd)

                outputs_fwd = torch.stack(outputs_fwd, dim=1)
                outputs_bwd = torch.stack(list(reversed(outputs_bwd)), dim=1)
                layer_outputs = torch.cat([outputs_fwd, outputs_bwd], dim=2)

                h_n.append(h_fwd)
                h_n.append(h_bwd)
            else:
                cell = self.cells[layer_idx]
                h = h_0[layer_idx]

                outputs = []
                for t in range(seq_len):
                    h = cell(layer_outputs[:, t, :], h)
                    outputs.append(h)

                layer_outputs = torch.stack(outputs, dim=1)
                h_n.append(h)

            if layer_idx < self.num_layers - 1 and self.dropout is not None:
                layer_outputs = self.dropout(layer_outputs)

        h_n = torch.stack(h_n, dim=0)

        if not self.batch_first:
            layer_outputs = layer_outputs.transpose(0, 1)

        return layer_outputs, h_n

    def get_num_params(self, non_embedding: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "GRU":
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


def GRU_Standard(config: Config = None, **kwargs) -> GRU:
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"num_layers": 2, "bidirectional": False, **kwargs})
    return GRU(config)


def GRU_Bidirectional(config: Config = None, **kwargs) -> GRU:
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"num_layers": 2, "bidirectional": True, **kwargs})
    return GRU(config)


def GRU_Deep(config: Config = None, **kwargs) -> GRU:
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"num_layers": 4, "bidirectional": False, **kwargs})
    return GRU(config)


def build_model(config: Config = None) -> GRU:
    if config is None:
        config = get_config("smoke")
    return GRU(config)


if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: GRU")
    print(f"Params: {model.get_num_params():,}")

    x = torch.randn(cfg.batch_size, 10, cfg.model_kwargs.get("input_size", 10))
    output, h_n = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Hidden shape: {h_n.shape}")
    print("✅ Smoke forward pass OK")