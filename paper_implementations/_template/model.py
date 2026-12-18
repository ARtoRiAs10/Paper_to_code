"""
{{TITLE}} — {{YEAR}}

Reference: {{ARXIV}}
"""

from __future__ import annotations
import torch
import torch.nn as nn
from config import Config, get_config


class {{MODEL_CLASS}}(nn.Module):
    """
    {{DESCRIPTION}}

    Paper section mapping:
    - Section X: {{COMPONENT_1}}
    - Section Y: {{COMPONENT_2}}
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

        # ---- Model hyperparameters from config ----
        # self.dim = config.model_kwargs.get("dim", 512)
        # self.num_layers = config.model_kwargs.get("num_layers", 6)
        # ...

        # ---- Define layers ----
        # self.embedding = nn.Embedding(...)
        # self.layers = nn.ModuleList([...])
        # self.head = nn.Linear(...)

        # Example placeholder (replace with actual architecture):
        self.example_layer = nn.Linear(10, 10)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Weight initialization — match paper if specified."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, ...)

        Returns:
            Output tensor
        """
        # x = self.embedding(x)
        # for layer in self.layers:
        #     x = layer(x)
        # return self.head(x)
        return self.example_layer(x)  # REPLACE

    def get_num_params(self, non_embedding: bool = True) -> int:
        """Return number of parameters."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and hasattr(self, "embedding"):
            n_params -= self.embedding.weight.numel()
        return n_params

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, config: Config = None, strict: bool = True) -> "{{MODEL_CLASS}}":
        """Load model from checkpoint."""
        if config is None:
            config = get_config("smoke")
        model = cls(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=strict)
        return model


# ============================================================
# Helper functions / building blocks (if any)
# ============================================================

def build_model(config: Config = None) -> {{MODEL_CLASS}}:
    """Factory function."""
    if config is None:
        config = get_config("smoke")
    return {{MODEL_CLASS}}(config)


# ============================================================
# Example usage / smoke test
# ============================================================

if __name__ == "__main__":
    cfg = get_config("smoke")
    model = build_model(cfg)
    print(f"Model: {{MODEL_CLASS}}")
    print(f"Params: {model.get_num_params():,}")

    # Forward pass
    x = torch.randn(cfg.batch_size, 10)
    with torch.no_grad():
        y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("✅ Smoke forward pass OK")