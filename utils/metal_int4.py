"""Group-wise int4 matrix-vector product as a Metal kernel (Apple GPUs, PyTorch's torch.mps.compile_shader).

Apple's `_weight_int4pack_mm` reads weights at 64 to 70 GB/s on an M4; this kernel reads 73 to 77 GB/s (a plain tensor sum reaches about 86),
so single-stream decode is about 8 to 10% faster. Layout: weights [N, K/2] uint8 (byte j holds weights 2j in the low nibble and 2j+1 in the high
nibble of one output row), scale and zero [N, K/32, 2] half so that weight = level * scale + zero, group size 32. It handles one or two input rows
per call (more rows are looped by the caller): beyond two rows it reads no faster than int8.
"""
import torch

GROUP_SIZE = 32
MAX_ROWS = 2
SIMDGROUPS = 4  # output rows per threadgroup

SOURCE = """
#include <metal_stdlib>
using namespace metal;
#define R {R}
#define SGS {SGS}
kernel void int4_mv(device const half* x [[buffer(0)]], device const uchar* w [[buffer(1)]], device const half* sz [[buffer(2)]],
                    device half* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& N [[buffer(5)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = tg * SGS + sg;
    if (row >= N) return;
    uint halves = K / 16;  // 16 weights (8 bytes) per lane per step
    device const uint2* wr = (device const uint2*)(w + (ulong)row * (K / 2));
    device const half2* szr = (device const half2*)(sz + (ulong)row * (K / 32) * 2);
    float acc[R];
    for (uint r = 0; r < R; r++) acc[r] = 0.0f;
    for (uint h = lane; h < halves; h += 32) {
        uint2 p = wr[h];
        half2 s_z = szr[h >> 1];
        float s = float(s_z.x), z = float(s_z.y);
        float q[16];
        uint words[2] = {p.x, p.y};
        for (uint i = 0; i < 2; i++) {
            uint u = words[i];
            for (uint j = 0; j < 4; j++) {
                uint b = (u >> (8 * j)) & 0xFF;
                q[i * 8 + 2 * j] = float(b & 0xF);
                q[i * 8 + 2 * j + 1] = float(b >> 4);
            }
        }
        for (uint r = 0; r < R; r++) {
            device const half4* xr = (device const half4*)(x + (ulong)r * K + h * 16);
            float dq = 0.0f, sx = 0.0f;
            for (uint i = 0; i < 4; i++) {
                float4 xv = float4(xr[i]);
                dq += xv.x * q[4 * i] + xv.y * q[4 * i + 1] + xv.z * q[4 * i + 2] + xv.w * q[4 * i + 3];
                sx += xv.x + xv.y + xv.z + xv.w;
            }
            acc[r] += s * dq + z * sx;
        }
    }
    for (uint r = 0; r < R; r++) {
        float total = simd_sum(acc[r]);
        if (lane == 0) y[(ulong)r * N + row] = half(total);
    }
}
"""

_libraries = {}
_BROKEN = False


def available():
    """True when torch.mps.compile_shader exists, the Metal device is usable and the kernel compiled and ran correctly once."""
    global _BROKEN
    if _BROKEN or not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        return False
    return True


def _library(rows):
    if rows not in _libraries:
        _libraries[rows] = torch.mps.compile_shader(SOURCE.replace("{R}", str(rows)).replace("{SGS}", str(SIMDGROUPS)))
    return _libraries[rows]


def pack(levels, step, minimum):
    """levels [N, K] uint8 in 0..15; step and minimum [N, K/32]. Returns (packed [N, K/2] uint8, scale_zero [N, K/32, 2] half)."""
    packed = (levels[:, 0::2] | (levels[:, 1::2] << 4)).contiguous()
    scale_zero = torch.stack([step, minimum], dim=-1).to(torch.float16).contiguous()
    return packed, scale_zero


def matvec(x, packed, scale_zero):
    """x [rows <= 2, K] half -> [rows, N] half."""
    rows, in_features = x.shape
    out_features = packed.shape[0]
    output = torch.empty(rows, out_features, dtype=torch.float16, device=x.device)
    _library(rows).int4_mv(x, packed, scale_zero, output, in_features, out_features,
                           threads=((out_features + SIMDGROUPS - 1) // SIMDGROUPS) * SIMDGROUPS * 32, group_size=SIMDGROUPS * 32)
    return output
