import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.quant_kernels import w8a16_usable, w8a16_matmul
from utils import metal_int4

class Int8Linear(nn.Module):
    """Weight-only int8 linear layer with one scale per output channel.

    Decoding is memory-bandwidth bound, so reading 1 byte per weight instead of 2 nearly
    halves the time of each matmul. Activations stay in the model dtype.
    """
    QUANTIZE_CHUNK_ROWS = 16384

    def __init__(self, weight, scale, bias=None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(cls, linear):
        source = linear.weight.detach()
        weight = torch.empty(source.shape, dtype=torch.int8, device=source.device)
        scale = torch.empty(source.shape[0], dtype=source.dtype, device=source.device)
        for start in range(0, source.shape[0], cls.QUANTIZE_CHUNK_ROWS):
            rows = source[start:start + cls.QUANTIZE_CHUNK_ROWS].float()
            row_scale = (rows.abs().amax(dim=1) / 127).clamp_min(torch.finfo(torch.float32).tiny)
            weight[start:start + rows.shape[0]] = (rows / row_scale[:, None]).round().clamp_(-127, 127).to(torch.int8)
            scale[start:start + rows.shape[0]] = row_scale.to(source.dtype)
        bias = None if linear.bias is None else linear.bias.detach()
        return cls(weight, scale, bias)

    # MPS's int8 kernel is a matrix-vector kernel whose cost climbs steeply from 8 rows; padding 8-10 rows to 16
    # lands on its tiled kernel, which is faster. Below 8 rows the natural size wins, and from 11 rows the extra
    # pad and slice kernels cost more than they save.
    PAD_ROWS_FROM = 8
    PAD_ROWS_BELOW = 11
    PAD_ROWS_TO = 16

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.in_features).contiguous()
        # MPS's tiled int8 kernel (used from 16 rows) needs both dimensions to be multiples of 32.
        kernel_supported = flat.device.type == "cpu" or (flat.device.type == "mps" and self.in_features % 32 == 0 and self.out_features % 32 == 0)
        if kernel_supported and flat.dtype in (torch.float16, torch.float32) and self.scale.dtype == flat.dtype:
            rows = flat.shape[0]
            if flat.device.type == "mps" and self.PAD_ROWS_FROM <= rows < self.PAD_ROWS_BELOW:
                output = torch._weight_int8pack_mm(F.pad(flat, (0, 0, 0, self.PAD_ROWS_TO - rows)), self.weight, self.scale)[:rows]
            else:
                output = torch._weight_int8pack_mm(flat, self.weight, self.scale)
        elif w8a16_usable(flat, self.weight) and self.scale.dtype == flat.dtype:
            output = w8a16_matmul(flat, self.weight, self.scale)  # CUDA decode: reads int8 bytes, no 16-bit copy of the weight
        else:
            output = F.linear(flat, self.weight.to(flat.dtype) * self.scale.to(flat.dtype)[:, None])
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*hidden_states.shape[:-1], self.out_features)

class Int4Linear(Int8Linear):
    """Group-wise int4 weights for 1-2 row inputs, with an int8 copy for everything else.

    MPS's int4 kernel is a matrix-vector kernel: it beats int8 at one or two rows (single-stream decode)
    but is several times slower for larger batches and prefill, so those rows use the int8 weights.
    """
    MAX_INT4_ROWS = 2
    GROUP_SIZE = 32
    USE_METAL = True  # the Metal kernel (utils/metal_int4.py) instead of Apple's _weight_int4pack_mm where it is available
    metal = False

    def __init__(self, weight, scale, packed, scale_zero, group_size, bias=None):
        super().__init__(weight, scale, bias)
        self.group_size = group_size
        self.register_buffer("packed", packed)
        self.register_buffer("scale_zero", scale_zero)

    @staticmethod
    def supports(linear, group_size):
        weight = linear.weight
        return weight.device.type == "mps" and weight.dtype in (torch.float16, torch.bfloat16) and weight.shape[1] % group_size == 0 and weight.shape[1] % 32 == 0 and weight.shape[0] % 8 == 0

    @classmethod
    def from_linear(cls, linear, group_size=None, keep_int8=True):
        """keep_int8=False drops the int8 copy (about half the weight memory); inputs of more than MAX_INT4_ROWS rows then run through the int4 kernel two rows at a time."""
        group_size = group_size or cls.GROUP_SIZE
        base = Int8Linear.from_linear(linear)
        if not cls.supports(linear, group_size):
            return base
        source = linear.weight.detach()
        out_features, in_features = source.shape
        use_metal = cls.USE_METAL and group_size == metal_int4.GROUP_SIZE and source.dtype == torch.float16 and metal_int4.available()
        packed_rows = []
        if use_metal:
            scale_zero = torch.empty(out_features, in_features // group_size, 2, dtype=source.dtype, device=source.device)
        else:
            scale_zero = torch.empty(in_features // group_size, out_features, 2, dtype=source.dtype, device=source.device)
        for start in range(0, out_features, cls.QUANTIZE_CHUNK_ROWS):
            rows = source[start:start + cls.QUANTIZE_CHUNK_ROWS].float().reshape(-1, in_features // group_size, group_size)
            minimum = rows.amin(dim=-1)
            step = ((rows.amax(dim=-1) - minimum) / 15).clamp_min(1e-6)
            levels = ((rows - minimum[..., None]) / step[..., None]).round().clamp_(0, 15).to(torch.uint8).reshape(-1, in_features)
            if use_metal:
                packed, chunk_scale_zero = metal_int4.pack(levels, step, minimum)
                packed_rows.append(packed)
                scale_zero[start:start + rows.shape[0]] = chunk_scale_zero.to(source.dtype)
            else:
                packed_rows.append(torch._convert_weight_to_int4pack((levels[:, 0::2] << 4) | levels[:, 1::2], 2))
                scale_zero[:, start:start + rows.shape[0], 0] = step.t().to(source.dtype)
                scale_zero[:, start:start + rows.shape[0], 1] = (minimum + 8 * step).t().to(source.dtype)
        layer = cls(base.weight, base.scale, torch.cat(packed_rows, dim=0), scale_zero, group_size, base.bias)
        layer.metal = use_metal
        if not keep_int8:
            layer.weight = None
            layer.scale = None
        return layer

    def int4_product(self, flat):
        """flat [rows, K] in the weight dtype; any row count (the kernels read the weights once per call of at most MAX_INT4_ROWS rows)."""
        step = min(self.MAX_INT4_ROWS, metal_int4.MAX_ROWS) if self.metal else self.MAX_INT4_ROWS
        if flat.shape[0] <= step:
            return metal_int4.matvec(flat, self.packed, self.scale_zero) if self.metal else torch._weight_int4pack_mm(flat, self.packed, self.group_size, self.scale_zero)
        return torch.cat([self.int4_product(flat[start:start + step]) for start in range(0, flat.shape[0], step)], dim=0)

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.in_features).contiguous()
        if self.weight is None:  # lean layer: only the int4 weights exist
            dtype = flat.dtype
            flat = flat.to(self.scale_zero.dtype)
            output = self.int4_product(flat)  # a matrix-vector kernel: cost grows linearly with rows, so prefill is slower than with an int8 copy
            if self.bias is not None:
                output = output + self.bias
            return output.to(dtype).reshape(*hidden_states.shape[:-1], self.out_features)
        if flat.shape[0] > self.MAX_INT4_ROWS or flat.dtype != self.scale_zero.dtype:
            return super().forward(hidden_states)
        output = self.int4_product(flat)
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*hidden_states.shape[:-1], self.out_features)

def quantize_linear_layers(module, mode="int8"):
    """Recursively replace every nn.Linear under module with a weight-only quantized layer.

    "int4" uses group-wise int4 for decoder layers; the vocabulary projection stays int8 because
    its errors go straight into the logits. "int4lite" is the same without the int8 copy of the decoder
    layers (about half the memory, slower prefill).
    """
    if mode not in ("int8", "int4", "int4lite"):
        raise ValueError(f"Unknown quantization mode: {mode}")
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            use_int4 = mode in ("int4", "int4lite") and name != "lm_head"
            setattr(module, name, Int4Linear.from_linear(child, keep_int8=mode != "int4lite") if use_int4 else Int8Linear.from_linear(child))
        else:
            quantize_linear_layers(child, mode)

class RMSNorm(nn.Module):
    def __init__(self, normalization_size, eps=1e-6, use_native=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalization_size))
        self.eps = eps
        self.use_native = use_native
    
    def forward(self, hidden_states):
        if self.use_native:
            return F.rms_norm(hidden_states, (self.weight.shape[0],), self.weight, self.eps)
        original_dtype = hidden_states.dtype
        hidden_states_fp32 = hidden_states.to(torch.float32)
        variance = hidden_states_fp32.pow(2).mean(dim=-1, keepdim=True)
        normalized_states = hidden_states_fp32 * torch.rsqrt(variance + self.eps)
        normalized_states = normalized_states.to(original_dtype)
        return self.weight * normalized_states

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, rope_theta):
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        dim_indices = torch.arange(0, head_dim, 2, dtype=torch.long)
        self.register_buffer("dim_indices", dim_indices, persistent=False)
        self._inverse_frequencies = None
        self.attention_factor = 1.0

    def set_inverse_frequencies(self, inverse_frequencies, attention_factor=1.0):
        """Use precomputed frequencies (Llama-3 / linear / YaRN scaling) instead of the plain theta ** (-2i/d) schedule."""
        self._inverse_frequencies = inverse_frequencies.detach().to(torch.float32)
        self.attention_factor = float(attention_factor)

    def forward(self, hidden_states, pos_ids):
        if self._inverse_frequencies is None or self._inverse_frequencies.device != pos_ids.device:
            if self._inverse_frequencies is None:
                self._inverse_frequencies = 1.0 / (self.rope_theta ** (self.dim_indices.to(device=pos_ids.device, dtype=torch.float32) / self.head_dim))
            self._inverse_frequencies = self._inverse_frequencies.to(pos_ids.device)
        frequencies = pos_ids.to(torch.float32).unsqueeze(-1) * self._inverse_frequencies.view(1, 1, -1)
        angles = torch.cat([frequencies, frequencies], dim=-1)
        cosine = torch.cos(angles) * self.attention_factor
        sine = torch.sin(angles) * self.attention_factor
        return cosine.to(device=hidden_states.device, dtype=hidden_states.dtype), sine.to(device=hidden_states.device, dtype=hidden_states.dtype)

def rotate_half(hidden_states):
    half_size = hidden_states.shape[-1] // 2
    first_half = hidden_states[...,:half_size]
    second_half = hidden_states[...,half_size:]
    return torch.cat([-second_half, first_half], dim=-1)

def apply_rotary_embedding(query, key, cosine, sine):
    cosine = cosine.unsqueeze(1)
    sine = sine.unsqueeze(1)
    rotated_query = query * cosine + rotate_half(query) * sine
    rotated_key = key * cosine + rotate_half(key) * sine
    return rotated_query, rotated_key

ACTIVATIONS = {"silu": nn.SiLU, "swish": nn.SiLU, "gelu": nn.GELU, "gelu_pytorch_tanh": lambda: nn.GELU(approximate="tanh"), "gelu_new": lambda: nn.GELU(approximate="tanh"), "relu": nn.ReLU}


class MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, bias, hidden_act="silu"):
        super().__init__()
        if hidden_act not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation {hidden_act!r}; supported: {sorted(ACTIVATIONS)}")
        self.hidden_act = hidden_act
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.gate_up_proj = None
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self.act_fn = ACTIVATIONS[hidden_act]()

    def fuse_projections(self):
        if self.gate_up_proj is not None:
            return
        fused = nn.Linear(self.gate_proj.in_features, self.gate_proj.out_features + self.up_proj.out_features, bias=self.gate_proj.bias is not None, device="meta")
        fused.weight = nn.Parameter(torch.cat((self.gate_proj.weight, self.up_proj.weight), dim=0))
        if self.gate_proj.bias is not None:
            fused.bias = nn.Parameter(torch.cat((self.gate_proj.bias, self.up_proj.bias), dim=0))
        self.gate_up_proj = fused
        self.gate_proj = None
        self.up_proj = None
    
    def forward_fused(self, hidden_states):
        """Decode-path MLP with a single SiLU*up kernel (needs fused projections and a SiLU activation)."""
        from utils.fused_ops import silu_mul
        return self.down_proj(silu_mul(self.gate_up_proj(hidden_states)))

    def forward(self, hidden_states):
        if self.gate_up_proj is None:
            gate = self.gate_proj(hidden_states)
            up = self.up_proj(hidden_states)
        else:
            gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
        intermediate = self.act_fn(gate) * up
        output = self.down_proj(intermediate)
        return output
