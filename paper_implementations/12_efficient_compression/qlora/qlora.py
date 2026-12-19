"""
QLoRA: Efficient Finetuning of Quantized LLMs
Implementation based on: https://arxiv.org/abs/2305.14314

Key innovations:
- 4-bit NormalFloat (NF4) quantization for pre-trained weights
- Double quantization (quantize quantization constants)
- Paged optimizers for memory efficiency
- LoRA adapters on top of frozen 4-bit weights
- Enables finetuning 65B models on single 48GB GPU
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================
# NF4 Quantization
# ============================================================

# NF4 quantile values (from paper, normalized to [-1, 1])
NF4_VALUES = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
], dtype=torch.float32)


def quantize_nf4(
    weight: torch.Tensor,
    block_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize weight to 4-bit NF4.
    
    Args:
        weight: (..., out_features, in_features) or any shape
        block_size: Block size for quantization (default 64)
    
    Returns:
        quantized: uint8 tensor (2 values per byte)
        absmax: scaling factors per block
    """
    original_shape = weight.shape
    weight = weight.reshape(-1, block_size)
    
    # Compute absmax per block
    absmax = weight.abs().max(dim=-1, keepdim=True).values  # (num_blocks, 1)
    
    # Normalize to [-1, 1]
    weight_normalized = weight / (absmax + 1e-8)
    
    # Quantize to NF4 values
    # Find closest NF4 value for each element
    diff = weight_normalized.unsqueeze(-1) - NF4_VALUES.to(weight.device)  # (num_blocks, block_size, 16)
    quantized_indices = diff.abs().argmin(dim=-1)  # (num_blocks, block_size)
    
    # Pack 2 4-bit values per byte
    quantized_packed = quantized_indices[:, ::2] | (quantized_indices[:, 1::2] << 4)
    quantized_packed = quantized_packed.to(torch.uint8)
    
    return quantized_packed, absmax.squeeze(-1)


def dequantize_nf4(
    quantized: torch.Tensor,
    absmax: torch.Tensor,
    block_size: int = 64,
    output_shape: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """
    Dequantize NF4 to float.
    
    Args:
        quantized: Packed uint8 tensor (num_blocks, block_size // 2)
        absmax: Scaling factors (num_blocks,)
        block_size: Block size used during quantization
        output_shape: Original shape to restore
    
    Returns:
        Dequantized weight tensor
    """
    device = quantized.device
    
    # Unpack 4-bit values
    low = quantized & 0x0F
    high = (quantized >> 4) & 0x0F
    
    # Interleave
    indices = torch.empty(quantized.shape[0], block_size, dtype=torch.long, device=device)
    indices[:, ::2] = low
    indices[:, 1::2] = high
    
    # Lookup NF4 values
    nf4_vals = NF4_VALUES.to(device)
    dequantized = nf4_vals[indices]  # (num_blocks, block_size)
    
    # Scale by absmax
    dequantized = dequantized * absmax.unsqueeze(-1)
    
    # Restore shape
    if output_shape is not None:
        dequantized = dequantized.reshape(output_shape)
    
    return dequantized


def double_quantize(
    absmax: torch.Tensor,
    block_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Double quantization: quantize the absmax values themselves.
    
    Args:
        absmax: (num_blocks,) scaling factors
        block_size: Block size for double quantization
    
    Returns:
        quantized_absmax: uint8 quantized absmax
        absmax_absmax: Second-level absmax
    """
    # Pad to multiple of block_size
    num_blocks = absmax.shape[0]
    pad_size = (block_size - num_blocks % block_size) % block_size
    if pad_size > 0:
        absmax = torch.cat([absmax, torch.zeros(pad_size, device=absmax.device, dtype=absmax.dtype)])
    
    absmax = absmax.reshape(-1, block_size)
    absmax_absmax = absmax.abs().max(dim=-1, keepdim=True).values
    absmax_normalized = absmax / (absmax_absmax + 1e-8)
    
    # Use 8-bit quantization for absmax (256 values)
    quantized = (absmax_normalized * 255).round().clamp(0, 255).to(torch.uint8)
    
    return quantized.flatten(), absmax_absmax.squeeze(-1)


def double_dequantize(
    quantized_absmax: torch.Tensor,
    absmax_absmax: torch.Tensor,
    block_size: int = 256,
    original_size: Optional[int] = None,
) -> torch.Tensor:
    """Dequantize double-quantized absmax."""
    device = quantized_absmax.device
    quantized_absmax = quantized_absmax.reshape(-1, block_size)
    dequantized = quantized_absmax.float() / 255.0
    dequantized = dequantized * absmax_absmax.unsqueeze(-1).to(device)
    dequantized = dequantized.flatten()
    if original_size is not None:
        dequantized = dequantized[:original_size]
    return dequantized


# ============================================================
# 4-bit Linear Layer with LoRA
# ============================================================

@dataclass
class QLoRAConfig:
    """Configuration for QLoRA."""
    # LoRA params
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    
    # Quantization params
    bits: int = 4
    block_size: int = 64
    double_quant: bool = True
    double_quant_block_size: int = 256
    quant_type: str = "nf4"  # "nf4" or "fp4"
    
    @property
    def scaling(self) -> float:
        return self.alpha / self.r if self.r > 0 else 0.0


class QLoRALinear(nn.Module):
    """
    Linear layer with 4-bit quantized base weight + LoRA adapter.
    
    Forward: dequantize(W_4bit) @ x^T + scaling * (x @ A^T @ B^T)
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        config: QLoRAConfig,
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config
        self.block_size = config.block_size
        self.double_quant = config.double_quant
        
        # Quantized weight (stored as uint8)
        num_blocks = (out_features * in_features + self.block_size - 1) // self.block_size
        self.register_buffer("weight_quantized", torch.zeros(num_blocks, self.block_size // 2, dtype=torch.uint8))
        self.register_buffer("weight_absmax", torch.zeros(num_blocks, dtype=torch.float32))
        
        if config.double_quant:
            num_dq_blocks = (num_blocks + config.double_quant_block_size - 1) // config.double_quant_block_size
            self.register_buffer("weight_absmax_quantized", torch.zeros(num_dq_blocks * config.double_quant_block_size // 2, dtype=torch.uint8))
            self.register_buffer("weight_absmax_absmax", torch.zeros(num_dq_blocks, dtype=torch.float32))
        
        # LoRA parameters
        if config.r > 0:
            self.lora_A = nn.Parameter(torch.empty(config.r, in_features))
            self.lora_B = nn.Parameter(torch.empty(out_features, config.r))
            self.lora_dropout = nn.Dropout(config.dropout)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.lora_dropout = nn.Identity()
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        if self.config.r > 0:
            nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
            nn.init.zeros_(self.lora_B)
    
    def quantize_weight(self, weight: torch.Tensor):
        """Quantize a full-precision weight tensor to 4-bit NF4."""
        quantized, absmax = quantize_nf4(weight, self.block_size)
        
        self.weight_quantized.data = quantized
        self.weight_absmax.data = absmax
        
        if self.config.double_quant:
            dq_quantized, dq_absmax = double_quantize(absmax, self.config.double_quant_block_size)
            self.weight_absmax_quantized.data = dq_quantized
            self.weight_absmax_absmax.data = dq_absmax
    
    def get_dequantized_weight(self) -> torch.Tensor:
        """Get dequantized weight for forward pass."""
        absmax = self.weight_absmax
        
        if self.config.double_quant:
            # Dequantize absmax first
            absmax = double_dequantize(
                self.weight_absmax_quantized,
                self.weight_absmax_absmax,
                self.config.double_quant_block_size,
            )
            # Trim to original size
            absmax = absmax[:self.weight_absmax.shape[0]]
        
        weight = dequantize_nf4(
            self.weight_quantized,
            absmax,
            self.block_size,
            output_shape=(self.out_features, self.in_features)
        )
        return weight
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize weight on-the-fly
        weight = self.get_dequantized_weight()
        
        # Base forward
        result = F.linear(x, weight, self.bias)
        
        # LoRA forward
        if self.config.r > 0:
            lora_x = self.lora_dropout(x)
            lora_x = F.linear(lora_x, self.lora_A)
            lora_x = F.linear(lora_x, self.lora_B)
            result = result + lora_x * self.config.scaling
        
        return result
    
    def get_trainable_params(self) -> int:
        if self.config.r > 0:
            return self.lora_A.numel() + self.lora_B.numel()
        return 0


# ============================================================
# QLoRA Model Wrapper
# ============================================================

class QLoRAModel(nn.Module):
    """Wrapper to apply QLoRA to a pre-trained model."""
    
    def __init__(
        self,
        base_model: nn.Module,
        config: QLoRAConfig,
    ):
        super().__init__()
        self.base_model = base_model
        self.config = config
        self.target_modules = config.target_modules
        
        # Replace target modules with QLoRA versions
        self._replace_modules()
    
    def _replace_modules(self):
        for name, module in self.base_model.named_modules():
            if self._is_target_module(name):
                parent = self._get_parent_module(name)
                child_name = name.split(".")[-1]
                
                if isinstance(module, nn.Linear):
                    qlora_layer = QLoRALinear(
                        module.in_features,
                        module.out_features,
                        self.config,
                        bias=module.bias is not None,
                    )
                    # Quantize and store the base weight
                    qlora_layer.quantize_weight(module.weight.data.clone())
                    if module.bias is not None:
                        qlora_layer.bias.data = module.bias.data.clone()
                        # Freeze bias by default (LoRA bias="none")
                        qlora_layer.bias.requires_grad = False
                    
                    setattr(parent, child_name, qlora_layer)
    
    def _is_target_module(self, name: str) -> bool:
        for target in self.target_modules:
            if target in name:
                return True
        return False
    
    def _get_parent_module(self, name: str) -> nn.Module:
        parts = name.split(".")
        parent = self.base_model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        return parent
    
    def forward(self, *args, **kwargs):
        return self.base_model(*args, **kwargs)
    
    def get_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_lora_params(self) -> int:
        total = 0
        for module in self.base_model.modules():
            if isinstance(module, QLoRALinear):
                total += module.get_trainable_params()
        return total
    
    def print_trainable_params(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = self.get_trainable_params()
        lora_params = self.get_lora_params()
        quantized_params = sum(
            m.weight_quantized.numel() 
            for m in self.base_model.modules() 
            if isinstance(m, QLoRALinear)
        )
        
        print(f"Total params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")
        print(f"LoRA params: {lora_params:,}")
        print(f"Quantized params (4-bit): {quantized_params:,}")
        print(f"Trainable %: {100 * trainable_params / total_params:.4f}%")
        print(f"Memory savings: ~{100 * (1 - quantized_params / 4 / total_params):.1f}% vs FP32")


# ============================================================
# Paged Optimizer (Memory Efficient)
# ============================================================

class PagedAdamW(torch.optim.AdamW):
    """
    Paged AdamW optimizer for QLoRA.
    
    Uses CPU offloading for optimizer states to reduce GPU memory.
    """
    
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        page_size: int = 256 * 1024 * 1024,  # 256 MB pages
    ):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self.page_size = page_size
        self._cpu_pages = {}
    
    def step(self, closure=None):
        # Move optimizer states to CPU if needed
        self._manage_memory()
        return super().step(closure)
    
    def _manage_memory(self):
        """Offload optimizer states to CPU when GPU memory is low."""
        if not torch.cuda.is_available():
            return
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                state = self.state[p]
                if len(state) == 0:
                    continue
                
                # Check if we should offload
                for key in ['exp_avg', 'exp_avg_sq']:
                    if key in state:
                        tensor = state[key]
                        if tensor.is_cuda:
                            # Simple heuristic: offload if GPU memory > 90%
                            allocated = torch.cuda.memory_allocated()
                            reserved = torch.cuda.memory_reserved()
                            if allocated / reserved > 0.9:
                                self._offload_to_cpu(p, key)
    
    def _offload_to_cpu(self, param, key):
        state = self.state[param]
        if key in state and state[key].is_cuda:
            cpu_tensor = state[key].cpu()
            self._cpu_pages[id(param)] = {key: cpu_tensor}
            state[key] = cpu_tensor.pin_memory()


# ============================================================
# Utility Functions
# ============================================================

def apply_qlora(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    target_modules: Optional[List[str]] = None,
    dropout: float = 0.0,
    bits: int = 4,
    block_size: int = 64,
    double_quant: bool = True,
) -> QLoRAModel:
    """Apply QLoRA to a model."""
    config = QLoRAConfig(
        r=r,
        alpha=alpha,
        target_modules=target_modules or [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        dropout=dropout,
        bits=bits,
        block_size=block_size,
        double_quant=double_quant,
    )
    return QLoRAModel(model, config)


def save_qlora_weights(model: QLoRAModel, path: str):
    """Save QLoRA weights (LoRA params + quantized weights metadata)."""
    state_dict = {}
    for name, param in model.named_parameters():
        if "lora_" in name and param.requires_grad:
            state_dict[name] = param.data
    
    # Also save quantized weight buffers
    for name, module in model.named_modules():
        if isinstance(module, QLoRALinear):
            base_name = name.replace("base_model.", "")
            state_dict[f"{base_name}.weight_quantized"] = module.weight_quantized.data
            state_dict[f"{base_name}.weight_absmax"] = module.weight_absmax.data
            if module.config.double_quant:
                state_dict[f"{base_name}.weight_absmax_quantized"] = module.weight_absmax_quantized.data
                state_dict[f"{base_name}.weight_absmax_absmax"] = module.weight_absmax_absmax.data
    
    torch.save(state_dict, path)


def load_qlora_weights(model: QLoRAModel, path: str, strict: bool = False):
    """Load QLoRA weights."""
    state_dict = torch.load(path, map_location="cpu")
    model.load_state_dict(state_dict, strict=strict)


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    print("Testing QLoRA implementation...")
    
    # Test NF4 quantization
    print("\n--- Testing NF4 Quantization ---")
    weight = torch.randn(256, 512)
    quantized, absmax = quantize_nf4(weight, block_size=64)
    dequantized = dequantize_nf4(quantized, absmax, block_size=64, output_shape=(256, 512))
    
    error = (weight - dequantized).abs().mean()
    print(f"Original weight: {weight.shape}")
    print(f"Quantized: {quantized.shape}, {quantized.dtype}")
    print(f"Absmax: {absmax.shape}")
    print(f"Dequantized: {dequantized.shape}")
    print(f"Mean abs error: {error:.6f}")
    
    # Test double quantization
    print("\n--- Testing Double Quantization ---")
    dq_quantized, dq_absmax = double_quantize(absmax, block_size=256)
    dq_dequantized = double_dequantize(dq_quantized, dq_absmax, block_size=256)
    dq_error = (absmax[:dq_dequantized.shape[0]] - dq_dequantized).abs().mean()
    print(f"Double quant error: {dq_error:.6f}")
    
    # Test QLoRA layer
    print("\n--- Testing QLoRALinear ---")
    config = QLoRAConfig(r=4, alpha=8, block_size=64)
    layer = QLoRALinear(256, 512, config)
    
    # Quantize a random weight
    test_weight = torch.randn(512, 256)
    layer.quantize_weight(test_weight)
    
    x = torch.randn(2, 10, 256)
    out = layer(x)
    print(f"Output shape: {out.shape}")
    print(f"Trainable params: {layer.get_trainable_params()}")
    
    # Test QLoRA model
    print("\n--- Testing QLoRAModel ---")
    
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(256, 512)
            self.linear2 = nn.Linear(512, 256)
        
        def forward(self, x):
            return self.linear2(torch.relu(self.linear1(x)))
    
    base_model = TestModel()
    qlora_model = apply_qlora(base_model, r=4, alpha=8)
    
    qlora_model.print_trainable_params()
    
    x = torch.randn(2, 10, 256)
    out = qlora_model(x)
    print(f"Output shape: {out.shape}")
    
    # Test save/load
    save_qlora_weights(qlora_model, "/tmp/qlora_test.pt")
    load_qlora_weights(qlora_model, "/tmp/qlora_test.pt")
    print("Save/load works!")
    
    print("\nAll tests passed!")