"""
Long Short-Term Memory — 1997

Reference: "Long Short-Term Memory" (Hochreiter & Schmidhuber, 1997)
DOI: 10.1162/neco.1997.9.8.1735
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import Config, get_config


class LSTMCell(nn.Module):
    """
    LSTM Cell - the core building block.

    Paper section mapping:
    - Section 2: Constant Error Carousel -> Cell state with forget gate
    - Section 3: Gated Architecture -> Input, forget, output gates
    - Equations:
        f_t = σ(W_f · [h_{t-1}, x_t] + b_f)  (forget gate)
        i_t = σ(W_i · [h_{t-1}, x_t] + b_i)  (input gate)
        \tilde{C}_t = tanh(W_C · [h_{t-1}, x_t] + b_C)  (candidate cell state)
        C_t = f_t * C_{t-1} + i_t * \tilde{C}_t  (cell state update)
        o_t = σ(W_o · [h_{t-1}, x_t] + b_o)  (output gate)
        h_t = o_t * tanh(C_t)  (hidden state)
    """

    def __init__(self, input_size: int, hidden_size: int, bias: bool = True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bias = bias

        # Combined linear layer for all gates (more efficient)
        self.linear = nn.Linear(input_size + hidden_size, 4 * hidden_size, bias=bias)

    def forward(self, x: torch.Tensor, hidden: tuple) -> tuple:
        """
        Args:
            x: (batch, input_size)
            hidden: tuple of (h_prev, c_prev) each (batch, hidden_size)

        Returns:
            (h_next, c_next): each (batch, hidden_size)
        """
        h_prev, c_prev = hidden

        # Concatenate input and previous hidden state
        combined = torch.cat([x, h_prev], dim=1)

        # Compute all gates at once
        gates = self.linear(combined)

        # Split into 4 gates
        chunk_size = self.hidden_size
        f_gate = torch.sigmoid(gates[:, :chunk_size])           # forget gate
        i_gate = torch.sigmoid(gates[:, chunk_size:2*chunk_size])  # input gate
        c_gate = torch.tanh(gates[:, 2*chunk_size:3*chunk_size])   # candidate cell
        o_gate = torch.sigmoid(gates[:, 3*chunk_size:])           # output gate

        # Update cell state
        c_next = f_gate * c_prev + i_gate * c_gate

        # Compute hidden state
        h_next = o_gate * torch.tanh(c_next)

        return h_next, c_next


class LSTM(nn.Module):
    """
    Multi-layer LSTM.

    Paper section mapping:
    - Section 3.1: LSTM Architecture -> LSTMCell class
    - Section 4: Experiments -> Sequence prediction tasks
    - Deep LSTM: Stack multiple LSTM layers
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

        # Create LSTM cells for each layer
        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            layer_input_size = input_size if layer == 0 else hidden_size * (2 if bidirectional else 1)
            self.cells.append(LSTMCell(layer_input_size, hidden_size))

            if bidirectional:
                self.cells.append(LSTMCell(layer_input_size, hidden_size))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor, hidden: tuple = None) -> tuple:
        """
        Args:
            x: (batch, seq_len, input_size) if batch_first else (seq_len, batch, input_size)
            hidden: optional tuple of (h_0, c_0)
                h_0: (num_layers * num_directions, batch, hidden_size)
                c_0: (num_layers * num_directions, batch, hidden_size)

        Returns:
            output: (batch, seq_len, hidden_size * num_directions) if batch_first
            hidden: tuple of (h_n, c_n)
        """
        if not self.batch_first:
            x = x.transpose(0, 1)  # (seq_len, batch, input_size)

        batch_size, seq_len, _ = x.shape
        num_directions = 2 if self.bidirectional else 1

        # Initialize hidden states if not provided
        if hidden is None:
            h_0 = x.new_zeros(self.num_layers * num_directions, batch_size, self.hidden_size)
            c_0 = x.new_zeros(self.num_layers * num_directions, batch_size, self.hidden_size)
        else:
            h_0, c_0 = hidden

        # Process each layer
        layer_outputs = x
        h_n = []
        c_n = []

        for layer_idx in range(self.num_layers):
            if self.bidirectional:
                # Forward direction
                cell_fwd = self.cells[layer_idx * 2]
                # Backward direction
                cell_bwd = self.cells[layer_idx * 2 + 1]

                h_fwd = h_0[layer_idx * 2]
                c_fwd = c_0[layer_idx * 2]
                h_bwd = h_0[layer_idx * 2 + 1]
                c_bwd = c_0[layer_idx * 2 + 1]

                outputs_fwd = []
                outputs_bwd = []

                for t in range(seq_len):
                    # Forward pass
                    h_fwd, c_fwd = cell_fwd(layer_outputs[:, t, :], (h_fwd, c_fwd))
                    outputs_fwd.append(h_fwd)

                    # Backward pass (reverse sequence)
                    h_bwd, c_bwd = cell_bwd(layer_outputs[:, seq_len - 1 - t, :], (h_bwd, c_bwd))
                    outputs_bwd.append(h_bwd)

                # Combine forward and backward
                outputs_fwd = torch.stack(outputs_fwd, dim=1)
                outputs_bwd = torch.stack(list(reversed(outputs_bwd)), dim=1)
                layer_outputs = torch.cat([outputs_fwd, outputs_bwd], dim=2)

                h_n.append(h_fwd)
                h_n.append(h_bwd)
                c_n.append(c_fwd)
                c_n.append(c_bwd)
            else:
                # Unidirectional
                cell = self.cells[layer_idx]
                h = h_0[layer_idx]
                c = c_0[layer_idx]

                outputs = []
                for t in range(seq_len):
                    h, c = cell(layer_outputs[:, t, :], (h, c))
                    outputs.append(h)

                layer_outputs = torch.stack(outputs, dim=1)

                h_n.append(h)
                c_n.append(c)

            # Apply dropout between layers (except last)
            if layer_idx < self.num_layers - 1 and self.dropout is not None:
                layer_outputs = self.dropout(layer_outputs)

        # Stack final hidden states
        h_n = torch.stack(h_n, dim=0)
        c_n = torch.stack(c_n, dim=0)

        if not self.batch_first:
            layer_outputs = layer_outputs.transpose(0, 1)

        return layer_outputs, (h_n, c_n)

    def get_num_params(self, non_embedding: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "LSTM":
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# Convenience factory functions
def LSTM_Standard(config: Config = None, **kwargs) -> LSTM:
    """Standard LSTM"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"num_layers": 2, "bidirectional": False, **kwargs})
    return LSTM(config)


def LSTM_Bidirectional(config: Config = None, **kwargs) -> LSTM:
    """Bidirectional LSTM"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"num_layers": 2, "bidirectional": True, **kwargs})
    return LSTM(config)


def LSTM_Deep(config: Config = None, **kwargs) -> LSTM:
    """Deep LSTM (4 layers)"""
    if config is None:
        config = get_config("smoke")
    config.model_kwargs.update({"num_layers": 4, "bidirectional": False, **kwargs})
    return LSTM(config)


def build_model(config: Config = None) -> LSTM:
    """Factory function."""
    if config is None:
        config = get_config("smoke")
    return LSTM(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: LSTM")
    print(f"Params: {model.get_num_params():,}")

    # Test with sequence
    x = torch.randn(cfg.batch_size, 10, cfg.model_kwargs.get("input_size", 10))
    output, (h_n, c_n) = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Hidden shape: {h_n.shape}")
    print("✅ Smoke forward pass OK")