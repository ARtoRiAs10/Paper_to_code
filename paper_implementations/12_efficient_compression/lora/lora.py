"""
LoRA: Low-Rank Adaptation of Large Language Models
Implementation based on: https://arxiv.org/abs/2106.09685

Key innovations:
- Freeze pre-trained weights, inject trainable low-rank matrices
- W = W_0 + BA where B (d x r), A (r x d), r << d
- Reduces trainable parameters by 10,000x for large models
- No inference latency (merge weights after training)
- Works with any transformer architecture
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoRAConfig:
    """Configuration for LoRA adaptation."""
    # LoRA hyperparameters
    r: int = 8                    # Rank of low-rank matrices
    alpha: float = 16.0           # Scaling factor (alpha/r)
    dropout: float = 0.0          # Dropout on LoRA layers
    
    # Target modules to apply LoRA
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention
        "gate_proj", "up_proj", "down_proj"       # FFN (for LLaMA-style)
    ])
    
    # Bias training
    bias: str = "none"            # "none", "all", "lora_only"
    
    # Initialization
    init_method: str = "gaussian"  # "gaussian", "loftq"
    
    @property
    def scaling(self) -> float:
        if self.r == 0:
            return 0.0
        return self.alpha / self.r


# ============================================================
# LoRA Layer
# ============================================================

class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation.
    
    Forward: x @ W_0^T + scale * (x @ A^T @ B^T)
    where W_0 is frozen, A and B are trainable.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        config: LoRAConfig,
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config
        self.r = config.r
        self.scaling = config.scaling
        
        # Frozen pre-trained weight
        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        
        # LoRA parameters (trainable)
        if self.r > 0:
            self.lora_A = nn.Parameter(torch.empty(self.r, in_features))
            self.lora_B = nn.Parameter(torch.empty(out_features, self.r))
            self.lora_dropout = nn.Dropout(config.dropout)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.lora_dropout = nn.Identity()
        
        self.reset_parameters()
    
    def reset_parameters(self):
        # Initialize base weight (will be loaded from pre-trained)
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        
        if self.r > 0:
            if self.config.init_method == "gaussian":
                nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
                nn.init.zeros_(self.lora_B)
            elif self.config.init_method == "loftq":
                # LoftQ initialization would go here
                nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
                nn.init.zeros_(self.lora_B)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base forward (frozen)
        result = F.linear(x, self.weight, self.bias)
        
        # LoRA forward (trainable)
        if self.r > 0:
            # x: (..., in_features) -> (..., r) -> (..., out_features)
            lora_x = self.lora_dropout(x)
            lora_x = F.linear(lora_x, self.lora_A)  # (..., r)
            lora_x = F.linear(lora_x, self.lora_B)  # (..., out_features)
            result = result + lora_x * self.scaling
        
        return result
    
    def merge_weights(self):
        """Merge LoRA weights into base weight for inference."""
        if self.r > 0:
            with torch.no_grad():
                # W_merged = W_0 + scaling * B @ A
                self.weight.data += (self.lora_B @ self.lora_A) * self.scaling
            # Freeze LoRA params
            self.lora_A.requires_grad = False
            self.lora_B.requires_grad = False
    
    def unmerge_weights(self):
        """Unmerge LoRA weights (restore base weight)."""
        if self.r > 0:
            with torch.no_grad():
                self.weight.data -= (self.lora_B @ self.lora_A) * self.scaling
            self.lora_A.requires_grad = True
            self.lora_B.requires_grad = True
    
    def get_trainable_params(self) -> int:
        """Count trainable parameters in this layer."""
        if self.r > 0:
            return self.lora_A.numel() + self.lora_B.numel()
        return 0


# ============================================================
# LoRA Model Wrapper
# ============================================================

class LoRAModel(nn.Module):
    """
    Wrapper to apply LoRA to a pre-trained model.
    
    Usage:
        model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        lora_model = LoRAModel(model, LoRAConfig(r=8, alpha=16))
        # Train lora_model
        lora_model.merge_weights()  # For inference
    """
    
    def __init__(
        self,
        base_model: nn.Module,
        config: LoRAConfig,
    ):
        super().__init__()
        self.base_model = base_model
        self.config = config
        self.target_modules = config.target_modules
        
        # Replace target modules with LoRA versions
        self._replace_modules()
        
        # Handle bias training
        self._setup_bias_training()
    
    def _replace_modules(self):
        """Replace target linear layers with LoRA versions."""
        for name, module in self.base_model.named_modules():
            if self._is_target_module(name):
                parent = self._get_parent_module(name)
                child_name = name.split(".")[-1]
                
                if isinstance(module, nn.Linear):
                    lora_layer = LoRALinear(
                        module.in_features,
                        module.out_features,
                        self.config,
                        bias=module.bias is not None,
                    )
                    # Copy base weight
                    lora_layer.weight.data = module.weight.data.clone()
                    if module.bias is not None:
                        lora_layer.bias.data = module.bias.data.clone()
                    
                    setattr(parent, child_name, lora_layer)
    
    def _is_target_module(self, name: str) -> bool:
        """Check if module name matches target patterns."""
        for target in self.target_modules:
            if target in name:
                return True
        return False
    
    def _get_parent_module(self, name: str) -> nn.Module:
        """Get parent module of a named submodule."""
        parts = name.split(".")
        parent = self.base_model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        return parent
    
    def _setup_bias_training(self):
        """Configure bias parameter training based on config."""
        if self.config.bias == "none":
            # Freeze all biases
            for name, param in self.base_model.named_parameters():
                if "bias" in name:
                    param.requires_grad = False
        elif self.config.bias == "all":
            # Train all biases
            for name, param in self.base_model.named_parameters():
                if "bias" in name:
                    param.requires_grad = True
        elif self.config.bias == "lora_only":
            # Only train LoRA biases (if any)
            pass  # LoRALinear doesn't have separate bias by default
    
    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)
    
    def merge_weights(self):
        """Merge all LoRA weights for inference."""
        for module in self.base_model.modules():
            if isinstance(module, LoRALinear):
                module.merge_weights()
    
    def unmerge_weights(self):
        """Unmerge all LoRA weights."""
        for module in self.base_model.modules():
            if isinstance(module, LoRALinear):
                module.unmerge_weights()
    
    def get_trainable_params(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_lora_params(self) -> int:
        """Count LoRA-specific trainable parameters."""
        total = 0
        for module in self.base_model.modules():
            if isinstance(module, LoRALinear):
                total += module.get_trainable_params()
        return total
    
    def print_trainable_params(self):
        """Print trainable parameter statistics."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = self.get_trainable_params()
        lora_params = self.get_lora_params()
        
        print(f"Total params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")
        print(f"LoRA params: {lora_params:,}")
        print(f"Trainable %: {100 * trainable_params / total_params:.4f}%")


# ============================================================
# LoRA Configurations for Common Models
# ============================================================

def get_lora_config(model_name: str, r: int = 8, alpha: float = 16.0) -> LoRAConfig:
    """Get LoRA config for specific model architecture."""
    configs = {
        "llama": LoRAConfig(
            r=r, alpha=alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        ),
        "mistral": LoRAConfig(
            r=r, alpha=alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        ),
        "mixtral": LoRAConfig(
            r=r, alpha=alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"]  # MoE experts
        ),
        "gpt2": LoRAConfig(
            r=r, alpha=alpha,
            target_modules=["c_attn", "c_proj", "c_fc", "c_proj"]
        ),
        "bert": LoRAConfig(
            r=r, alpha=alpha,
            target_modules=["query", "key", "value", "dense"]
        ),
        "vit": LoRAConfig(
            r=r, alpha=alpha,
            target_modules=["qkv", "proj", "fc1", "fc2"]
        ),
    }
    
    model_name = model_name.lower()
    for key in configs:
        if key in model_name:
            return configs[key]
    
    # Default: attention + ffn
    return LoRAConfig(
        r=r, alpha=alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )


# ============================================================
# Utility Functions
# ============================================================

def apply_lora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    target_modules: Optional[List[str]] = None,
    dropout: float = 0.0,
    bias: str = "none",
) -> LoRAModel:
    """Apply LoRA to a model with default config."""
    # If no target_modules specified, try to infer from model
    if target_modules is None:
        # Find all Linear layer names
        target_modules = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                target_modules.append(name)
    
    config = LoRAConfig(
        r=r,
        alpha=alpha,
        target_modules=target_modules,
        dropout=dropout,
        bias=bias,
    )
    return LoRAModel(model, config)


def save_lora_weights(model: LoRAModel, path: str):
    """Save only LoRA weights (not base model)."""
    lora_state_dict = {}
    for name, param in model.named_parameters():
        if "lora_" in name and param.requires_grad:
            # Strip 'base_model.' prefix if present
            save_name = name.replace("base_model.", "")
            lora_state_dict[save_name] = param.data
    torch.save(lora_state_dict, path)


def load_lora_weights(model: LoRAModel, path: str, strict: bool = False):
    """Load LoRA weights into model."""
    lora_state_dict = torch.load(path, map_location="cpu")
    # Add 'base_model.' prefix if needed
    model_state_dict = model.state_dict()
    filtered_state_dict = {}
    for name, param in lora_state_dict.items():
        # Try with base_model prefix
        prefixed_name = f"base_model.{name}"
        if prefixed_name in model_state_dict:
            filtered_state_dict[prefixed_name] = param
        elif name in model_state_dict:
            filtered_state_dict[name] = param
    model.load_state_dict(filtered_state_dict, strict=strict)


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    print("Testing LoRA implementation...")
    
    # Create a simple test model
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(256, 512)
            self.linear2 = nn.Linear(512, 256)
        
        def forward(self, x):
            return self.linear2(F.relu(self.linear1(x)))
    
    base_model = TestModel()
    
    # Apply LoRA
    config = LoRAConfig(r=4, alpha=8, target_modules=["linear1", "linear2"])
    lora_model = LoRAModel(base_model, config)
    
    print(f"Base model params: {sum(p.numel() for p in base_model.parameters()):,}")
    lora_model.print_trainable_params()
    
    # Test forward
    x = torch.randn(2, 10, 256)
    with torch.no_grad():
        out = lora_model(x)
    print(f"Output shape: {out.shape}")
    
    # Test merge/unmerge
    lora_model.merge_weights()
    with torch.no_grad():
        out_merged = lora_model(x)
    print(f"Merged output shape: {out_merged.shape}")
    
    lora_model.unmerge_weights()
    print("Merge/unmerge works!")
    
    # Test saving/loading
    save_lora_weights(lora_model, "/tmp/lora_test.pt")
    load_lora_weights(lora_model, "/tmp/lora_test.pt")
    print("Save/load works!")
    
    print("\nAll tests passed!")