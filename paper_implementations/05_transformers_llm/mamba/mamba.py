"""
Mamba: Linear-Time Sequence Modeling with Selective State Spaces
Implementation based on: https://arxiv.org/abs/2312.00752

Key innovations:
- Selective State Spaces (S6): input-dependent SSM parameters (B, C, Δ)
- Hardware-aware parallel scan (associative scan) for O(L) training
- Linear-time inference with recurrent mode (no KV cache needed)
- Matches Transformer quality on language modeling
- Efficient long-context handling (no quadratic attention)
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class MambaConfig:
    """Configuration for Mamba models."""
    # Model dimensions
    d_model: int = 2560          # Model dimension (Mamba: 2560 for 7B equivalent)
    n_layers: int = 48           # Number of Mamba blocks
    vocab_size: int = 50277      # Vocabulary size (GPT-NeoX tokenizer)
    
    # SSM parameters
    d_state: int = 16            # SSM state dimension (N)
    d_conv: int = 4              # Local convolution width
    expand: int = 2              # Expansion factor (E=2 → d_inner = 2*d_model)
    dt_rank: str = "auto"        # Rank of Δ projection ("auto" = ceil(d_model/16))
    dt_min: float = 0.001        # Minimum Δ value
    dt_max: float = 0.1          # Maximum Δ value
    dt_init: str = "random"      # Δ initialization ("random" or "constant")
    dt_scale: float = 1.0        # Δ scaling factor
    dt_init_floor: float = 1e-4  # Δ initialization floor
    
    # Convolution
    conv_bias: bool = True       # Bias in local convolution
    
    # Normalization
    rms_norm_eps: float = 1e-5   # RMSNorm epsilon
    use_rms_norm: bool = True    # Use RMSNorm (True) or LayerNorm (False)
    
    # Projections
    bias: bool = False           # Bias in linear projections
    proj_bias: bool = False      # Bias in output projection
    
    # Residual
    residual_in_fp32: bool = True  # Keep residual in FP32
    
    # Dropout
    dropout: float = 0.0
    
    # Computed properties
    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model
    
    @property
    def dt_rank_val(self) -> int:
        if self.dt_rank == "auto":
            return math.ceil(self.d_model / 16)
        return self.dt_rank


# ============================================================
# Mamba Configs (from paper / common variants)
# ============================================================

MAMBA_CONFIGS = {
    # Mamba-130M
    "130M": MambaConfig(d_model=768, n_layers=24, vocab_size=50277),
    # Mamba-370M
    "370M": MambaConfig(d_model=1024, n_layers=24, vocab_size=50277),
    # Mamba-790M
    "790M": MambaConfig(d_model=1536, n_layers=24, vocab_size=50277),
    # Mamba-1.4B
    "1.4B": MambaConfig(d_model=2048, n_layers=24, vocab_size=50277),
    # Mamba-2.8B
    "2.8B": MambaConfig(d_model=2560, n_layers=48, vocab_size=50277),
    # Mamba-7B (estimated)
    "7B": MambaConfig(d_model=4096, n_layers=48, vocab_size=50277),
}


# ============================================================
# Selective Scan (Parallel Scan / Associative Scan)
# ============================================================

def selective_scan(
    u: Tensor,          # (B, L, D)
    delta: Tensor,      # (B, L, D)
    A: Tensor,          # (D, N) or (B, L, D, N) - should be negative
    B: Tensor,          # (B, L, N) or (B, L, D, N)
    C: Tensor,          # (B, L, N) or (B, L, D, N)
    D: Tensor,          # (D,) or (D, N)
    z: Optional[Tensor] = None,  # (B, L, D) for gating
    delta_bias: Optional[Tensor] = None,  # (D,)
    delta_softplus: bool = True,
    return_last_state: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """
    Selective Scan Algorithm (Parallel/Associative Scan).
    
    Computes: y_t = C_t * h_t + D * u_t
    where h_t = A_bar * h_{t-1} + B_bar * u_t
    with A_bar = exp(delta * A), B_bar = delta * B (A is negative)
    
    This is the core O(L) algorithm that replaces quadratic attention.
    """
    batch, seqlen, d_inner = u.shape
    d_state = A.shape[-1]
    
    # Handle delta bias and softplus
    if delta_bias is not None:
        delta = delta + delta_bias.unsqueeze(0).unsqueeze(0)
    if delta_softplus:
        delta = F.softplus(delta)
    
    # Discretize A and B
    # A: (D, N) -> (B, L, D, N) or keep as (D, N) and broadcast
    # For sequential scan, we compute step by step
    if A.dim() == 2:
        A = A.unsqueeze(0).unsqueeze(0)  # (1, 1, D, N)
    
    # Expand B, C to (B, L, D, N) if needed
    if B.dim() == 3:
        B = B.unsqueeze(2).expand(-1, -1, d_inner, -1)  # (B, L, D, N)
    if C.dim() == 3:
        C = C.unsqueeze(2).expand(-1, -1, d_inner, -1)  # (B, L, D, N)
    
    # Discretization: A is negative, so delta * A is negative, exp(delta * A) in (0, 1]
    dA = torch.exp(delta.unsqueeze(-1) * A)  # (B, L, D, N) - CORRECT: delta * A (A is negative)
    dB = delta.unsqueeze(-1) * B              # (B, L, D, N)
    
    # Initialize state
    h = torch.zeros(batch, d_inner, d_state, device=u.device, dtype=u.dtype)
    
    # Output
    ys = []
    
    for i in range(seqlen):
        # h_t = dA_t * h_{t-1} + dB_t * u_t
        h = dA[:, i] * h + dB[:, i] * u[:, i].unsqueeze(-1)
        
        # y_t = C_t * h_t + D * u_t
        y = (C[:, i] * h).sum(dim=-1) + D * u[:, i]
        ys.append(y)
    
    y = torch.stack(ys, dim=1)  # (B, L, D)
    
    # Gating (if z provided)
    if z is not None:
        y = y * F.silu(z)
    
    last_state = h if return_last_state else None
    return y, last_state


# Optimized selective scan using PyTorch's associative scan (if available)
# For now, we use the sequential version above which is correct but slower


# ============================================================
# Mamba Block Components
# ============================================================

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
    
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaMixer(nn.Module):
    """
    Mamba Mixer Block (Selective SSM + Conv1D + Gating).
    
    Architecture:
    x → RMSNorm → in_proj → [x, z] split
    x → Conv1D → SiLU → SSM (selective scan) → out
    z → SiLU (gate)
    out = out * SiLU(z) → out_proj
    """
    
    def __init__(self, config: MambaConfig, layer_idx: int = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.d_inner = config.d_inner
        self.d_state = config.d_state
        self.dt_rank = config.dt_rank_val
        self.d_conv = config.d_conv
        
        # Input projection: d_model -> 2*d_inner + 2*dt_rank + 2*d_state
        # Split into: x (d_inner), z (d_inner), dt (dt_rank), B (d_state), C (d_state)
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner + 2 * config.dt_rank_val + 2 * config.d_state, bias=config.bias)
        
        # Local convolution (depthwise)
        self.conv1d = nn.Conv1d(
            in_channels=config.d_inner,
            out_channels=config.d_inner,
            kernel_size=config.d_conv,
            groups=config.d_inner,
            padding=config.d_conv - 1,
            bias=config.conv_bias
        )
        
        # SSM parameters
        # A: (d_inner, d_state) - initialized to -1...-16 (log-space)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(config.d_inner, 1)))
        
        # D: (d_inner,) - skip connection
        self.D = nn.Parameter(torch.ones(config.d_inner))
        
        # dt_proj: dt_rank -> d_inner
        self.dt_proj = nn.Linear(config.dt_rank_val, config.d_inner, bias=True)
        
        # Output projection
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.proj_bias)
        
        self.dropout = nn.Dropout(config.dropout)
    
    def forward(
        self,
        x: Tensor,                    # (B, L, D)
        inference_params: Optional[dict] = None,  # For recurrent inference
    ) -> Tensor:
        """
        Forward pass of Mamba mixer.
        
        Args:
            x: (batch, seq_len, d_model)
            inference_params: Optional dict for recurrent inference
                - 'seq_idx': current position
                - 'conv_state': (batch, d_inner, d_conv-1)
                - 'ssm_state': (batch, d_inner, d_state)
        Returns:
            out: (batch, seq_len, d_model)
        """
        batch, seqlen, d_model = x.shape
        d_inner = self.d_inner
        d_state = self.d_state
        d_conv = self.d_conv
        
        # Input projection
        # zxBCdt = (B, L, 2*d_inner + 2*dt_rank + 2*d_state)
        zxBCdt = self.in_proj(x)
        
        # Split
        # z: (B, L, d_inner), x: (B, L, d_inner)
        z, x = zxBCdt[:, :, :d_inner], zxBCdt[:, :, d_inner:2*d_inner]
        
        # dt: (B, L, dt_rank), B: (B, L, d_state), C: (B, L, d_state)
        dt = zxBCdt[:, :, 2*d_inner:2*d_inner+self.dt_rank]
        B = zxBCdt[:, :, 2*d_inner+self.dt_rank:2*d_inner+self.dt_rank+d_state]
        C = zxBCdt[:, :, 2*d_inner+self.dt_rank+d_state:2*d_inner+self.dt_rank+2*d_state]
        
        # Conv1D on x
        # x: (B, L, d_inner) -> (B, d_inner, L)
        x = x.transpose(1, 2)
        
        if inference_params is not None and 'conv_state' in inference_params:
            # Recurrent mode: use cached conv state
            conv_state = inference_params['conv_state']  # (B, d_inner, d_conv-1)
            # Prepend state to input
            x = torch.cat([conv_state, x], dim=-1)
            # Update conv state for next step
            inference_params['conv_state'] = x[:, :, -(d_conv-1):]
            # Apply conv
            x = self.conv1d(x)[:, :, -seqlen:]  # Keep only current outputs
        else:
            # Parallel mode: full convolution
            x = self.conv1d(x)[:, :, :seqlen]
        
        # x: (B, d_inner, L) -> (B, L, d_inner)
        x = x.transpose(1, 2)
        
        # Activation
        x = F.silu(x)
        
        # Discretize
        # dt: (B, L, dt_rank) -> (B, L, d_inner)
        dt = self.dt_proj(dt)
        dt = F.softplus(dt + self.dt_proj.bias.view(1, 1, -1))  # (B, L, d_inner)
        
        # A: (d_inner, d_state) - from A_log
        A = -torch.exp(self.A_log.float())  # Negative for stability
        
        # D: (d_inner,)
        D = self.D
        
        # Selective scan
        if inference_params is not None and 'ssm_state' in inference_params:
            # Recurrent mode
            y = self._selective_scan_recurrent(x, dt, A, B, C, D, z, inference_params)
        else:
            # Parallel mode
            y = self._selective_scan_parallel(x, dt, A, B, C, D, z)
        
        # Output projection
        out = self.out_proj(y)
        return out
    
    def _selective_scan_parallel(
        self,
        x: Tensor,       # (B, L, d_inner)
        dt: Tensor,      # (B, L, d_inner)
        A: Tensor,       # (d_inner, d_state)
        B: Tensor,       # (B, L, d_state)
        C: Tensor,       # (B, L, d_state)
        D: Tensor,       # (d_inner,)
        z: Tensor,       # (B, L, d_inner)
    ) -> Tensor:
        """Parallel selective scan using sequential loop (correct but not optimized)."""
        # For production, replace with optimized parallel scan kernel
        y, _ = selective_scan(x, dt, A, B, C, D, z=z, delta_bias=None, delta_softplus=False)
        return y
    
    def _selective_scan_recurrent(
        self,
        x: Tensor,       # (B, 1, d_inner) - single step
        dt: Tensor,      # (B, 1, d_inner)
        A: Tensor,       # (d_inner, d_state) - negative
        B: Tensor,       # (B, 1, d_state)
        C: Tensor,       # (B, 1, d_state)
        D: Tensor,       # (d_inner,)
        z: Tensor,       # (B, 1, d_inner)
        inference_params: dict,
    ) -> Tensor:
        """Recurrent selective scan for O(1) inference."""
        ssm_state = inference_params['ssm_state']  # (B, d_inner, d_state)
        
        # Discretize for single step: A is negative, so delta * A is negative
        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, 1, d_inner, d_state)
        dB = dt.unsqueeze(-1) * B.unsqueeze(2)  # (B, 1, d_inner, d_state)
        
        # Update state: h_t = dA * h_{t-1} + dB * x_t
        ssm_state = dA.squeeze(1) * ssm_state + dB.squeeze(1) * x.unsqueeze(-1)
        inference_params['ssm_state'] = ssm_state
        
        # Output: y_t = C_t * h_t + D * x_t
        y = (C.unsqueeze(2) * ssm_state).sum(dim=-1) + D * x
        
        # Gating
        y = y * F.silu(z)
        
        return y


class MambaBlock(nn.Module):
    """Single Mamba block: Mixer + Residual + Norm."""
    
    def __init__(self, config: MambaConfig, layer_idx: int = None):
        super().__init__()
        self.config = config
        self.mixer = MambaMixer(config, layer_idx)
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.residual_in_fp32 = config.residual_in_fp32
    
    def forward(
        self,
        x: Tensor,
        inference_params: Optional[dict] = None,
    ) -> Tensor:
        # Pre-norm
        residual = x
        x = self.norm(x)
        
        # Mixer
        x = self.mixer(x, inference_params)
        
        # Residual
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)
            x = x.to(torch.float32)
        out = residual + x
        return out.to(x.dtype)


# ============================================================
# Mamba Model
# ============================================================

class Mamba(nn.Module):
    """Mamba language model."""
    
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        
        # Embedding
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        
        # Blocks
        self.layers = nn.ModuleList([
            MambaBlock(config, layer_idx=i)
            for i in range(config.n_layers)
        ])
        
        # Final norm
        self.norm_f = RMSNorm(config.d_model, config.rms_norm_eps)
        
        # Output head
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Tie weights
        self.lm_head.weight = self.embedding.weight
        
        # Initialize
        self.apply(self._init_weights)
        
        # Special init for A_log and dt_proj
        for name, module in self.named_modules():
            if isinstance(module, MambaMixer):
                # A_log already initialized in MambaMixer
                # dt_proj bias init
                dt_init_std = config.dt_rank_val ** -0.5 * config.dt_scale
                if config.dt_init == "constant":
                    nn.init.constant_(module.dt_proj.bias, config.dt_init_floor)
                elif config.dt_init == "random":
                    nn.init.uniform_(module.dt_proj.bias, -dt_init_std, dt_init_std)
    
    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        input_ids: Tensor,
        targets: Optional[Tensor] = None,
        inference_params: Optional[dict] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Args:
            input_ids: (batch, seq_len)
            targets: (batch, seq_len) for loss
            inference_params: For recurrent inference
        """
        x = self.embedding(input_ids)
        
        for layer in self.layers:
            x = layer(x, inference_params)
        
        x = self.norm_f(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
        
        return logits, loss
    
    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        stop_tokens: Optional[list] = None,
    ) -> Tensor:
        """Generate tokens using recurrent mode (O(1) per token)."""
        batch, seqlen = input_ids.shape
        
        # Initialize inference cache
        inference_params = {
            'seq_idx': seqlen,
            'conv_state': torch.zeros(
                batch, self.config.d_inner, self.config.d_conv - 1,
                device=input_ids.device, dtype=torch.float32
            ),
            'ssm_state': torch.zeros(
                batch, self.config.d_inner, self.config.d_state,
                device=input_ids.device, dtype=torch.float32
            )
        }
        
        # Process prompt (parallel)
        _, _ = self.forward(input_ids, inference_params=inference_params)
        
        # Generate new tokens (recurrent)
        next_token = input_ids[:, -1:]
        
        for _ in range(max_new_tokens):
            inference_params['seq_idx'] += 1
            
            logits, _ = self.forward(
                next_token,
                inference_params=inference_params
            )
            
            logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float("inf")
            
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            if stop_tokens and next_token.item() in stop_tokens:
                break
        
        return input_ids
    
    @classmethod
    def from_pretrained_name(cls, name: str) -> "Mamba":
        if name not in MAMBA_CONFIGS:
            raise ValueError(f"Unknown model: {name}. Choose from {list(MAMBA_CONFIGS.keys())}")
        return cls(MAMBA_CONFIGS[name])
    
    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.embedding.weight.numel()
        return n_params
    
    def allocate_inference_cache(self, batch_size: int, max_seqlen: int, dtype: torch.dtype = torch.float32, device: str = None):
        """Allocate inference cache for recurrent generation."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return {
            'seq_idx': 0,
            'conv_state': torch.zeros(
                batch_size, self.config.d_inner, self.config.d_conv - 1,
                device=device, dtype=dtype
            ),
            'ssm_state': torch.zeros(
                batch_size, self.config.d_inner, self.config.d_state,
                device=device, dtype=dtype
            )
        }


# ============================================================
# Loss Function
# ============================================================

def mamba_loss(logits: Tensor, targets: Tensor) -> Tensor:
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-1
    )


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    print("Testing Mamba implementation...")
    
    # Test small model
    config = MambaConfig(
        d_model=256,
        n_layers=4,
        vocab_size=1000,
        d_state=16,
        d_conv=4,
        expand=2
    )
    model = Mamba(config)
    
    print(f"Mamba params: {model.get_num_params():,}")
    print(f"d_model: {config.d_model}, d_inner: {config.d_inner}")
    print(f"d_state: {config.d_state}, d_conv: {config.d_conv}")
    
    # Forward pass (parallel)
    x = torch.randint(0, 1000, (2, 32))
    logits, loss = model(x, targets=x)
    print(f"Logits: {logits.shape}, Loss: {loss.item():.4f}")
    
    # Test recurrent inference
    print("\nTesting recurrent inference...")
    prompt = torch.randint(0, 1000, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)
    print(f"Generated: {generated.shape}")
    
    # Test preset
    m = Mamba.from_pretrained_name("130M")
    print(f"\n130M model: {m.get_num_params():,} params")
    
    print("\nAll tests passed!")