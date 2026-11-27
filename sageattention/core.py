"""
Copyright (c) 2024 by SageAttention team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import torch
import torch.nn.functional as F

from .triton.quant_per_block import per_block_int8 as per_block_int8_triton
from .triton.quant_per_block_varlen import per_block_int8 as per_block_int8_varlen_triton
from .triton.attn_qk_int8_per_block import forward as attn_false
from .triton.attn_qk_int8_per_block_causal import forward as attn_true
from .triton.attn_qk_int8_block_varlen import forward as attn_false_varlen
from .triton.attn_qk_int8_per_block_causal_varlen import forward as attn_true_varlen

from .triton.quant_per_thread import per_thread_int8 as per_thread_int8_triton

try:
    from . import sm80_compile
    SM80_ENABLED = True
except:
    SM80_ENABLED = False

try:
    from . import sm89_compile
    SM89_ENABLED = True
except:
    SM89_ENABLED = False

try:
    from . import sm90_compile
    SM90_ENABLED = True
except:
    SM90_ENABLED = False

from .quant import per_block_int8 as per_block_int8_cuda
from .quant import per_warp_int8 as per_warp_int8_cuda
from .quant import sub_mean
from .quant import per_channel_fp8

from typing import Any, Callable, List, Literal, Optional, Tuple, Union
import functools
import warnings

import math
import subprocess
import re

# kernels return lse in base 2; ln(2) converts it back to natural log
LN2 = math.log(2.0)

MB = 1024 * 1024

# Target size, in MiB, of the temporaries one call keeps alive at once: the quantized Q/K/V and the workspace
# used to build them. Calls whose temporaries would exceed it run a few KV heads at a time. Every quantization
# scale is per (batch, head), so the output is the same for any value; only peak memory and launch count change.
# Per call, `temp_budget_mb` overrides it. `float("inf")` never splits.
DEFAULT_TEMP_BUDGET_MB = 128.0

# Measured on torch 2.15: a half-precision mean runs through a workspace four times its input, reducing at
# most 2**24 elements (128 MiB of workspace) per block. Reducing k in two halves halves that workspace for
# a second launch (~30 us), so it is done only where it pays: when the workspace would be the largest
# allocation of the call, for k big enough to matter and not already at the cap, where halving saves nothing
# and changes the last bit of a few means.
_KEY_MEAN_WORKSPACE_FACTOR = 4
_KEY_MEAN_HALVE_MIN_BYTES = 8 * MB
_KEY_MEAN_HALVE_MAX_BYTES = 32 * MB

# The kernels reach an element as pointer + batch * stride_b + head * stride_h + token * stride_n, each product
# computed in 32 bits (signed in the Triton kernels) before it is added to the 64-bit pointer. So every single
# product must fit, not their sum: past this the Triton quantizer faults with an illegal memory access.
_MAX_KERNEL_OFFSET = 2**31 - 1


def _layout_axes(tensor_layout: str) -> Tuple[int, int]:
    """Return ``(head_axis, seq_axis)`` of a 4D tensor in the given layout."""
    if tensor_layout == "HND":
        return 1, 2
    if tensor_layout == "NHD":
        return 2, 1
    raise ValueError(f"Unknown tensor layout: {tensor_layout}")


def _kernel_head_dim(head_dim: int) -> int:
    """Head dim the kernels run at: they are compiled for 64 and 128 only, smaller ones are zero-padded."""
    if head_dim <= 64:
        return 64
    if head_dim <= 128:
        return 128
    raise ValueError(f"Unsupported head_dim: {head_dim}")


def _pad_head_dim(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Zero-pad the last dim up to ``head_dim``; returns ``x`` itself when it already matches."""
    if x.size(-1) == head_dim:
        return x
    return F.pad(x, (0, head_dim - x.size(-1)))


def _slice_heads(x: torch.Tensor, head_axis: int, b0: int, b1: int, h0: int, h1: int) -> torch.Tensor:
    """View of batches ``[b0, b1)`` and heads ``[h0, h1)``; ``x`` itself when that is all of it."""
    shape = x.shape
    if b0 == 0 and b1 == shape[0] and h0 == 0 and h1 == shape[head_axis]:
        # the common unsplit call: building views of everything costs more than it looks on a short call
        return x
    if head_axis == 1:
        return x[b0:b1, h0:h1]
    return x[b0:b1, :, h0:h1]


def _plan_chunks(batch: int, heads: int, pairs_per_chunk: int) -> List[Tuple[int, int, int, int]]:
    """
    Split ``batch x heads`` into ``(b0, b1, h0, h1)`` rectangles of at most ``pairs_per_chunk`` (batch, head)
    pairs each, evenly sized so no chunk is left much smaller than the others.
    """
    if pairs_per_chunk >= heads:
        num_chunks = math.ceil(batch / (pairs_per_chunk // heads))
        batch_step = math.ceil(batch / num_chunks)
        return [(b0, min(b0 + batch_step, batch), 0, heads) for b0 in range(0, batch, batch_step)]
    num_chunks = math.ceil(heads / pairs_per_chunk)
    head_step = math.ceil(heads / num_chunks)
    return [(b, b + 1, h0, min(h0 + head_step, heads)) for b in range(batch) for h0 in range(0, heads, head_step)]


def _pairs_per_chunk(temp_budget_mb: Optional[float], pair_bytes: int, total_pairs: int) -> int:
    """Number of (batch, KV head) pairs whose temporaries fit in the budget; never fewer than one."""
    budget_mb = DEFAULT_TEMP_BUDGET_MB if temp_budget_mb is None else temp_budget_mb
    if not budget_mb > 0:
        raise ValueError(f"temp_budget_mb must be positive, got {budget_mb}")
    if math.isinf(budget_mb):
        return total_pairs
    return max(1, min(total_pairs, int(budget_mb * MB // max(pair_bytes, 1))))


def _pair_temp_bytes(
    head_dim: int,
    padded: bool,
    groups: int,
    qo_len: int,
    kv_len: int,
    key_smoothed_copy: bool,
    value_kept_bytes: int,
    value_workspace_bytes: int,
) -> int:
    """
    Estimated temporaries of one (batch, KV head) pair, taken at the fullest of a chunk's three stages:
    building V, quantizing Q/K, and running the kernel. Used only to size the chunks.
    """
    q_elems = groups * qo_len * head_dim
    k_elems = kv_len * head_dim
    qk_int8 = q_elems + k_elems
    value_stage = value_workspace_bytes + (2 * k_elems if padded else 0)
    quant_stage = value_kept_bytes + qk_int8 + (2 * (q_elems + k_elems) if padded else 0) + (2 * k_elems if key_smoothed_copy else 0)
    # a padded head dim also needs a scratch output the kernel can write all its columns to
    kernel_stage = value_kept_bytes + qk_int8 + (2 * q_elems if padded else 0)
    return max(value_stage, quant_stage, kernel_stage)


def _largest_kernel_offset(x: torch.Tensor, head_dim: int) -> int:
    """
    Largest single offset product a kernel computes to index ``x``, either as given or as its contiguous copy
    padded to the kernel head dim.
    """
    in_place = max((size - 1) * stride for size, stride in zip(x.shape, x.stride()))
    padded = 0
    stride = 1
    for size in reversed((*x.shape[:-1], head_dim)):
        padded = max(padded, (size - 1) * stride)
        stride *= size
    return max(in_place, padded)


def _may_exceed_kernel_offset(x: torch.Tensor, head_dim: int) -> bool:
    """
    Cheap upper bound on ``_largest_kernel_offset`` for ``x`` and every view of it: no offset can exceed the
    number of elements in the storage, or in the padded copy. Run on every call, where walking shapes and
    strides would cost more than it saves.
    """
    storage_elems = x.untyped_storage().nbytes() // x.element_size()
    padded_numel = x.numel() // x.size(-1) * head_dim
    return max(storage_elems, padded_numel) > _MAX_KERNEL_OFFSET


def _check_addressable(x: torch.Tensor, name: str, head_dim: int) -> None:
    """Raise if indexing ``x`` would overflow a kernel's 32-bit offset arithmetic."""
    offset = _largest_kernel_offset(x, head_dim)
    if offset > _MAX_KERNEL_OFFSET:
        raise ValueError(
            f"{name} needs an element offset of {offset} within one kernel launch, more than the kernels' "
            f"32-bit indexing can hold ({_MAX_KERNEL_OFFSET}). Use the HND layout with a smaller "
            f"temp_budget_mb, or split the batch."
        )


def _key_mean(k: torch.Tensor, head_axis: int, seq_axis: int, other_peak_bytes: int) -> torch.Tensor:
    """
    Mean of ``k`` over the sequence dim (kept), as subtracted by smooth_k.

    ``other_peak_bytes`` is everything else the call holds at once. When torch's reduction workspace would
    exceed it, ``k`` is reduced in two halves of its heads, which halves that workspace. Each half, like the
    whole, fits one reduction block, which on torch 2.15 makes the result bit-identical to reducing ``k``
    whole. Any value of the mean gives the same attention, so a torch that rounds differently costs nothing.
    """
    batch, heads = k.size(0), k.size(head_axis)
    k_bytes = k.numel() * k.element_size()
    halving_helps = (
        _KEY_MEAN_HALVE_MIN_BYTES <= k_bytes < _KEY_MEAN_HALVE_MAX_BYTES
        and _KEY_MEAN_WORKSPACE_FACTOR * k_bytes > other_peak_bytes
        and batch * heads > 1
    )
    if not halving_helps:
        return k.mean(dim=seq_axis, keepdim=True)

    km_shape = list(k.shape)
    km_shape[seq_axis] = 1
    km = torch.empty(km_shape, dtype=k.dtype, device=k.device)
    for b0, b1, h0, h1 in _plan_chunks(batch, heads, math.ceil(batch * heads / 2)):
        k_half = _slice_heads(k, head_axis, b0, b1, h0, h1)
        # copy_, not mean(out=...): out= is rejected whenever k requires grad
        _slice_heads(km, head_axis, b0, b1, h0, h1).copy_(k_half.mean(dim=seq_axis, keepdim=True))
    return km


def _smooth_k_lse_shift(q: torch.Tensor, km: torch.Tensor, tensor_layout: str, sm_scale: float) -> torch.Tensor:
    """
    Logit offset removed by smooth_k, to be added back to the natural-log lse.

    softmax is invariant to subtracting ``km`` from every key, but the logsumexp shifts by
    ``sm_scale * q . km``. That term is kept in fp32: rounded to bf16/fp16 it would put ~1e-2 error
    into the lse.

    Shapes: HND ``q [b, h_qo, n, d]``, ``km [b, h_kv, 1, d]``; NHD ``q [b, n, h_qo, d]``, ``km [b, 1, h_kv, d]``.
    Returns ``[b, h_qo, n]`` in fp32.
    """
    if tensor_layout == "NHD":
        q, km = q.transpose(1, 2), km.transpose(1, 2)
    b, h_qo, n, d = q.shape
    # one GEMV per q head (q head h reads kv head h // g): q stays a view wherever its layout allows,
    # and only the tiny km is repeated
    q_rows = q.reshape(b * h_qo, n, d)
    km_col = km.repeat_interleave(h_qo // km.size(1), dim=1).reshape(b * h_qo, d, 1)
    # autocast would run the fp32 fallback GEMM in 16 bits
    with torch.autocast(device_type=q.device.type, enabled=False):
        try:
            # fp16/bf16 GEMM with an fp32 output, so the result is never rounded to 16 bits
            correction = torch.bmm(q_rows, km_col, out_dtype=torch.float32)
        except torch.cuda.OutOfMemoryError:
            # the fp32 fallback needs more memory, so retrying would only fail harder
            raise
        except (TypeError, RuntimeError):
            # torch < 2.8 has no out_dtype, and fp16 under allow_fp16_accumulation rejects an fp32 output;
            # fp16/bf16 values are exact in tf32, so the upcast GEMM loses nothing
            correction = torch.bmm(q_rows.float(), km_col.float())
    return correction.reshape(b, h_qo, n) * sm_scale


def _attend_in_chunks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    smooth_k: bool,
    tensor_layout: str,
    sm_scale: float,
    return_lse: bool,
    temp_budget_mb: Optional[float],
    pair_bytes: int,
    quantize: Callable[..., Tuple],
    launch: Callable[..., Optional[torch.Tensor]],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Run one attention backend over batch x KV-head chunks, collecting every chunk into one output tensor.

    ``quantize(q_c, k_c, v_c, km_c)`` builds a chunk's kernel inputs from views of the caller's tensors, padding
    the head dim itself so each padded copy lives only as long as it is needed; ``km_c`` is the chunk's key
    mean, or None without ``smooth_k``. ``launch(kernel_inputs, o_c, q_rect)`` runs the kernel into ``o_c`` and
    returns its base-2 lse; ``q_rect`` is the chunk's ``(b0, b1, h0, h1)`` in query heads.

    Returns ``(o, lse)`` with ``o`` shaped like ``q`` and ``lse`` in natural log (None unless ``return_lse``).
    """
    head_axis, seq_axis = _layout_axes(tensor_layout)
    head_dim_og = q.size(-1)
    head_dim = _kernel_head_dim(head_dim_og)
    batch = q.size(0)
    h_qo, h_kv = q.size(head_axis), k.size(head_axis)
    qo_len = q.size(seq_axis)
    groups = h_qo // h_kv

    pairs_per_chunk = _pairs_per_chunk(temp_budget_mb, pair_bytes, batch * h_kv)
    chunks = _plan_chunks(batch, h_kv, pairs_per_chunk)

    km = None
    if smooth_k:
        # everything else this call holds at once: the output and one chunk's temporaries
        other_peak_bytes = q.numel() * q.element_size() + pairs_per_chunk * pair_bytes
        km = _key_mean(k, head_axis, seq_axis, other_peak_bytes)

    # only inputs backed by storage too large for the kernels' indexing need their chunks checked one by one.
    # The output has q's shape, so q's check covers it.
    check_each_chunk = (
        _may_exceed_kernel_offset(q, head_dim)
        or _may_exceed_kernel_offset(k, head_dim)
        or _may_exceed_kernel_offset(v, head_dim)
    )

    # allocated at the first kernel launch, once that chunk's quantization workspace has been released
    o = None
    lse = None
    lse_shift = None
    if return_lse:
        lse = torch.empty((batch, h_qo, qo_len), dtype=torch.float32, device=q.device)
        if km is not None:
            # one GEMM over all heads, not one per chunk: its last bits depend on how many heads it is given,
            # and the lse must not depend on the chunking
            lse_shift = _smooth_k_lse_shift(_pad_head_dim(q, head_dim), _pad_head_dim(km, head_dim), tensor_layout, sm_scale)

    for b0, b1, h0, h1 in chunks:
        q_rect = (b0, b1, h0 * groups, h1 * groups)
        q_c = _slice_heads(q, head_axis, *q_rect)
        k_c = _slice_heads(k, head_axis, b0, b1, h0, h1)
        v_c = _slice_heads(v, head_axis, b0, b1, h0, h1)
        if check_each_chunk:
            _check_addressable(q_c, "q", head_dim)
            _check_addressable(k_c, "k", head_dim)
            _check_addressable(v_c, "v", head_dim)

        km_c = None
        if km is not None:
            # the quantizers require a contiguous mean, and a head slice of km is not always one
            km_c = _pad_head_dim(_slice_heads(km, head_axis, b0, b1, h0, h1), head_dim).contiguous()

        kernel_inputs = quantize(q_c, k_c, v_c, km_c)

        if head_dim == head_dim_og:
            if o is None:
                o = torch.empty(q.shape, dtype=q.dtype, device=q.device)
            o_c = _slice_heads(o, head_axis, *q_rect)
            lse_c = launch(kernel_inputs, o_c, q_rect)
            del kernel_inputs
        else:
            # the kernel writes every padded column, so it gets a scratch tensor and only the real columns are kept
            o_scratch = torch.empty((*q_c.shape[:-1], head_dim), dtype=q.dtype, device=q.device)
            lse_c = launch(kernel_inputs, o_scratch, q_rect)
            del kernel_inputs
            if o is None:
                o = torch.empty(q.shape, dtype=q.dtype, device=q.device)
            _slice_heads(o, head_axis, *q_rect).copy_(o_scratch[..., :head_dim_og])
            del o_scratch

        if return_lse:
            lse_c = lse_c * LN2
            if lse_shift is not None:
                lse_c = lse_c + lse_shift[b0:b1, h0 * groups:h1 * groups]
            lse[b0:b1, h0 * groups:h1 * groups] = lse_c

    return o, lse


def get_cuda_version():
    try:
        output = subprocess.check_output(['nvcc', '--version']).decode()
        match = re.search(r'release (\d+)\.(\d+)', output)
        if match:
            major, minor = int(match.group(1)), int(match.group(2))
            return major, minor
    except Exception as e:
        print("Failed to get CUDA version:", e)
    return None, None


def get_cuda_arch_versions():
    cuda_archs = []
    for i in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(i)
        cuda_archs.append(f"sm{major}{minor}")
    return cuda_archs


@functools.lru_cache(maxsize=None)
def _device_arch(device_index: int) -> str:
    """Compute capability of one device as ``sm<major><minor>``; cached, since it is asked on every call."""
    major, minor = torch.cuda.get_device_capability(device_index)
    return f"sm{major}{minor}"


def sageattn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
    attn_mask: Optional[torch.Tensor] = None,
    temp_budget_mb: Optional[float] = None,
    **kwargs: Any,
):
    """
    Automatically selects the appropriate implementation of the SageAttention kernel based on the GPU compute capability.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    tensor_layout : str
        The tensor layout, either "HND" or "NHD".
        Default: "HND".

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len.
        Default: False.

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    return_lse : bool
        Whether to return the log sum of the exponentiated attention weights. Used for cases like Ring Attention.
        Default: False.

    attn_mask : Optional[torch.Tensor]
        The attention mask tensor, of dtype bool or the dtype of `q`, broadcastable to the shape of qk^T.
        Only the Triton kernel implements masking, so a call with a mask runs on it whatever the GPU.
        Default: None.

    temp_budget_mb : Optional[float]
        Target size in MiB of the temporaries alive at once; larger calls run a few KV heads at a time.
        The output is the same for any value. ``None`` uses ``sageattention.core.DEFAULT_TEMP_BUDGET_MB``,
        ``float("inf")`` never splits.
        Default: None.

    Returns
    -------
    torch.Tensor
        The output tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    torch.Tensor
        The logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax normalization factor).
        Shape: ``[batch_size, num_qo_heads, qo_len]``.
        Only returned if `return_lse` is True.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16`` or ``torch.bfloat16``
    - All tensors must be on the same cuda device.
    """

    assert q.is_cuda, "Input tensors must be on cuda."

    if attn_mask is not None:
        # the CUDA kernels have no mask input: running them here would silently attend to masked keys
        if attn_mask.is_floating_point() and attn_mask.dtype != q.dtype:
            # the kernel reads an additive mask in q's dtype; a caller's fp32 mask would otherwise be rejected
            attn_mask = attn_mask.to(q.dtype)
        return sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, attn_mask=attn_mask, sm_scale=sm_scale, return_lse=return_lse, temp_budget_mb=temp_budget_mb)

    arch = _device_arch(q.device.index)
    if arch == "sm80":
        return sageattn_qk_int8_pv_fp16_cuda(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, sm_scale=sm_scale, return_lse=return_lse, pv_accum_dtype="fp32", temp_budget_mb=temp_budget_mb)
    elif arch == "sm86":
        return sageattn_qk_int8_pv_fp16_triton(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, sm_scale=sm_scale, return_lse=return_lse, temp_budget_mb=temp_budget_mb)
    elif arch == "sm89":
        return sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, sm_scale=sm_scale, return_lse=return_lse, pv_accum_dtype="fp32+fp16", temp_budget_mb=temp_budget_mb)
    elif arch == "sm90":
        return sageattn_qk_int8_pv_fp8_cuda_sm90(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, sm_scale=sm_scale, return_lse=return_lse, pv_accum_dtype="fp32+fp32", temp_budget_mb=temp_budget_mb)
    elif arch == "sm120":
        return sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, qk_quant_gran="per_warp", sm_scale=sm_scale, return_lse=return_lse, pv_accum_dtype="fp32+fp16", temp_budget_mb=temp_budget_mb) # sm120 has accurate fp32 accumulator for fp8 mma
    elif arch == "sm121":
        return sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal, qk_quant_gran="per_warp", sm_scale=sm_scale, return_lse=return_lse, pv_accum_dtype="fp32+fp16", temp_budget_mb=temp_budget_mb) # sm121 has accurate fp32 accumulator for fp8 mma
    else:
        raise ValueError(f"Unsupported CUDA architecture: {arch}")


def sageattn_qk_int8_pv_fp16_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    quantization_backend: str = "triton",
    is_causal: bool =False,
    attn_mask: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    return_lse: bool = False,
    temp_budget_mb: Optional[float] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """
    SageAttention with per-block INT8 quantization for Q and K, FP16 PV with FP16 accumulation, implemented using Triton.
    The FP16 accumulator is added to a FP32 buffer immediately after each iteration.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    tensor_layout : str
        The tensor layout, either "HND" or "NHD".
        Default: "HND".

    quantization_backend : str
        The quantization backend, either "triton" or "cuda".
        "cuda" backend offers better performance due to kernel fusion.

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len.
        Default: False.

    attn_mask : Optional[torch.Tensor]
        The attention mask tensor, of dtype bool or the dtype of `q`.
        Should be able to broadcast to the shape of the matrix qk^T.
        Default: None.

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    smooth_k : bool
        Whether to smooth the key tensor by subtracting the mean along the sequence dimension.
        Default: True.

    return_lse : bool
        Whether to return the log sum of the exponentiated attention weights. Used for cases like Ring Attention.
        Default: False.

    temp_budget_mb : Optional[float]
        Target size in MiB of the temporaries alive at once; larger calls run a few KV heads at a time.
        The output is the same for any value. ``None`` uses ``sageattention.core.DEFAULT_TEMP_BUDGET_MB``,
        ``float("inf")`` never splits.
        Default: None.

    Returns
    -------
    torch.Tensor
        The output tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    torch.Tensor
        The logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax normalization factor).
        Shape: ``[batch_size, num_qo_heads, qo_len]``.
        Only returned if `return_lse` is True.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16`` or ``torch.bfloat16``.
    - All tensors must be on the same cuda device.
    - `smooth_k` will introduce slight overhead but will improve the accuracy under most circumstances.
    """

    dtype = q.dtype
    assert q.is_cuda, "Input tensors must be on cuda."
    assert dtype in [torch.float16, torch.bfloat16], "Input tensors must be in dtype of torch.float16 or torch.bfloat16"
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    if quantization_backend not in ("triton", "cuda"):
        raise ValueError(f"Unsupported quantization backend: {quantization_backend}")

    if attn_mask is not None:
        assert attn_mask.dtype == torch.bool or attn_mask.dtype == q.dtype, "attn_mask must be of dtype bool or the same dtype as q."
        assert attn_mask.device == q.device, "All tensors must be on the same device."
        assert not is_causal, "Mask should be None for causal attention."

    # FIXME(DefTruth): make sage attention work compatible with distributed
    # env, for example, xDiT which launch by torchrun. Without this workaround,
    # sage attention will run into illegal memory access error after first
    # inference step in distributed env for multi gpus inference. This small
    # workaround also make sage attention work compatible with torch.compile
    # through non-fullgraph compile mode.
    torch.cuda.set_device(v.device)

    head_axis, seq_axis = _layout_axes(tensor_layout)
    head_dim_og = q.size(-1)
    head_dim = _kernel_head_dim(head_dim_og)

    # assert last dim is contiguous
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1, "Last dim of qkv must be contiguous."

    h_qo, h_kv = q.size(head_axis), k.size(head_axis)
    qo_len, kv_len = q.size(seq_axis), k.size(seq_axis)
    if h_qo % h_kv != 0:
        raise ValueError(f"num_qo_heads ({h_qo}) must be divisible by num_kv_heads ({h_kv})")

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim_og ** 0.5)

    if attn_mask is not None:
        target_shape = (q.size(0), h_qo, qo_len, kv_len)
        try:
            attn_mask = attn_mask.expand(target_shape)
        except Exception:
            raise AssertionError(f"attn_mask shape {attn_mask.shape} cannot be broadcast to {target_shape}")

    # the PV product runs in fp16, so anything else (bf16, or a padded head dim) costs a converted copy of V
    value_copy_bytes = 2 * kv_len * head_dim if (dtype != torch.float16 or head_dim != head_dim_og) else 0
    pair_bytes = _pair_temp_bytes(
        head_dim, head_dim != head_dim_og, h_qo // h_kv, qo_len, kv_len,
        # the Triton quantizer subtracts the key mean into a copy of k; the CUDA one does it in the kernel
        key_smoothed_copy=(smooth_k and quantization_backend == "triton"),
        value_kept_bytes=value_copy_bytes,
        value_workspace_bytes=value_copy_bytes,
    )

    def quantize(q_c, k_c, v_c, km_c):
        v_f16 = _pad_head_dim(v_c, head_dim).to(torch.float16)
        q_p, k_p = _pad_head_dim(q_c, head_dim), _pad_head_dim(k_c, head_dim)
        if quantization_backend == "triton":
            q_int8, q_scale, k_int8, k_scale = per_block_int8_triton(q_p, k_p, km=km_c, sm_scale=sm_scale, tensor_layout=tensor_layout)
        else:
            q_int8, q_scale, k_int8, k_scale = per_block_int8_cuda(q_p, k_p, km=km_c, sm_scale=sm_scale, tensor_layout=tensor_layout)
        return q_int8, q_scale, k_int8, k_scale, v_f16

    def launch(kernel_inputs, o_c, q_rect):
        q_int8, q_scale, k_int8, k_scale, v_f16 = kernel_inputs
        if is_causal:
            _, lse_c = attn_true(q_int8, k_int8, v_f16, q_scale, k_scale, tensor_layout=tensor_layout, output_dtype=dtype, return_lse=return_lse, o=o_c)
            return lse_c
        mask_c = None
        if attn_mask is not None:
            b0, b1, h0, h1 = q_rect
            mask_c = attn_mask[b0:b1, h0:h1]
        _, lse_c = attn_false(q_int8, k_int8, v_f16, q_scale, k_scale, tensor_layout=tensor_layout, output_dtype=dtype, attn_mask=mask_c, return_lse=return_lse, o=o_c)
        return lse_c

    o, lse = _attend_in_chunks(q, k, v, smooth_k, tensor_layout, sm_scale, return_lse, temp_budget_mb, pair_bytes, quantize, launch)

    if return_lse:
        return o, lse
    else:
        return o


def sageattn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    **kwargs: Any,
) -> torch.Tensor:
    """

    Parameters
    ----------
    q : torch.Tensor
        The query tensor, shape: ``[cu_seqlens_q[-1], num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor, shape: ``[cu_seqlens_k[-1], num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor, shape: ``[cu_seqlens_k[-1], num_kv_heads, head_dim]``.

    cu_seqlens_q : torch.Tensor
        The cumulative sequence lengths for the query sequences in the batch, used to index into `q`.
        Shape: ``[batch_size + 1]``, where each entry represents the cumulative length of sequences up to that batch index.

    cu_seqlens_k : torch.Tensor
        The cumulative sequence lengths for the key and value sequences in the batch, used to index into `k` and `v`.
        Shape: ``[batch_size + 1]``, where each entry represents the cumulative length of sequences up to that batch index.

    max_seqlen_q : int
        The maximum sequence length for the query tensor in the batch.

    max_seqlen_k : int
        The maximum sequence length for the key and value tensors in the batch.

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len for each sequence.
        Default: False.

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    smooth_k : bool
        Whether to smooth the key tensor by subtracting the mean along the sequence dimension.
        Default: True.

    Returns
    -------
    torch.Tensor
        The output tensor, shape: ``[cu_seqlens_q[-1], num_qo_heads, head_dim]``.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16``, ``torch.bfloat16`` or ``torch.float32``.
    - The tensors `cu_seqlens_q` and `cu_seqlens_k` must have the dtype ``torch.int32`` or ``torch.int64``.
    - All tensors must be on the same cuda device.
    - `smooth_k` will introduce slight overhead but will improve the accuracy under most circumstances.
    """

    dtype = q.dtype
    assert q.is_cuda, "Input tensors must be on cuda."
    assert dtype in [torch.float16, torch.bfloat16], "Input tensors must be in dtype of torch.float16 or torch.bfloat16"
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    # FIXME(DefTruth): make sage attention work compatible with distributed
    # env, for example, xDiT which launch by torchrun. Without this workaround,
    # sage attention will run into illegal memory access error after first
    # inference step in distributed env for multi gpus inference. This small
    # workaround also make sage attention work compatible with torch.compile
    # through non-fullgraph compile mode.
    torch.cuda.set_device(v.device)

    head_dim_og = q.size(-1)

    if head_dim_og < 64:
        q = torch.nn.functional.pad(q, (0, 64 - head_dim_og))
        k = torch.nn.functional.pad(k, (0, 64 - head_dim_og))
        v = torch.nn.functional.pad(v, (0, 64 - head_dim_og))
    elif head_dim_og > 64 and head_dim_og < 128:
        q = torch.nn.functional.pad(q, (0, 128 - head_dim_og))
        k = torch.nn.functional.pad(k, (0, 128 - head_dim_og))
        v = torch.nn.functional.pad(v, (0, 128 - head_dim_og))
    elif head_dim_og > 128:
        raise ValueError(f"Unsupported head_dim: {head_dim_og}")

    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1, "Last dim of qkv must be contiguous."
    assert cu_seqlens_q.is_contiguous() and cu_seqlens_k.is_contiguous(), "cu_seqlens_q and cu_seqlens_k must be contiguous."

    if dtype == torch.bfloat16 or dtype == torch.float32:
        v = v.to(torch.float16)

    if smooth_k:
        km = k.mean(dim=0, keepdim=True) # ! km is calculated on the all the batches. Calculate over each individual sequence requires dedicated kernel.
        k = k - km

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim_og ** 0.5)

    q_int8, q_scale, k_int8, k_scale, cu_seqlens_q_scale, cu_seqlens_k_scale = per_block_int8_varlen_triton(q, k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, sm_scale=sm_scale)

    if is_causal:
        o = attn_true_varlen(q_int8, k_int8, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, q_scale, k_scale, cu_seqlens_q_scale, cu_seqlens_k_scale, output_dtype=dtype)
    else:
        o = attn_false_varlen(q_int8, k_int8, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, q_scale, k_scale, cu_seqlens_q_scale, cu_seqlens_k_scale, output_dtype=dtype)

    o = o[..., :head_dim_og]

    return o


def sageattn_qk_int8_pv_fp16_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: bool = False,
    temp_budget_mb: Optional[float] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """
    SageAttention with INT8 quantization for Q and K, FP16 PV with FP16/FP32 accumulation, implemented using CUDA.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    tensor_layout : str
        The tensor layout, either "HND" or "NHD".
        Default: "HND".

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len.
        Default: False.

    qk_quant_gran : str
        The granularity of quantization for Q and K, either "per_warp" or "per_thread".
        Default: "per_thread".

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    pv_accum_dtype : str
        The dtype of the accumulation of the product of the value tensor and the attention weights, either "fp16", "fp16+fp32" or "fp32".
        - "fp16": PV accumulation is done in fully in FP16. This is the fastest option but may lead to numerical instability. `smooth_v` option will increase the accuracy in cases when the value tensor has a large bias (like in CogVideoX-2b).
        - "fp32": PV accumulation is done in FP32. This is the most accurate option but may be slower than "fp16" due to CUDA core overhead.
        - "fp16+fp32": PV accumulation is done in FP16, but added to a FP32 buffer every few iterations. This offers a balance between speed and accuracy.
        Default: "fp32".

    smooth_k : bool
        Whether to smooth the key tensor by subtracting the mean along the sequence dimension.
        Default: True.

    smooth_v : bool
        Whether to smooth the value tensor by subtracting the mean along the sequence dimension.
        smooth_v will be ignored if pv_accum_dtype is "fp32" or "fp16+fp32".
        Default: False.

    return_lse : bool
        Whether to return the log sum of the exponentiated attention weights. Used for cases like Ring Attention.
        Default: False.

    temp_budget_mb : Optional[float]
        Target size in MiB of the temporaries alive at once; larger calls run a few KV heads at a time.
        The output is the same for any value. ``None`` uses ``sageattention.core.DEFAULT_TEMP_BUDGET_MB``,
        ``float("inf")`` never splits.
        Default: None.

    Returns
    -------
    torch.Tensor
        The output tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    torch.Tensor
        The logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax normalization factor).
        Shape: ``[batch_size, num_qo_heads, qo_len]``.
        Only returned if `return_lse` is True.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16`` or ``torch.bfloat16``
    - All tensors must be on the same cuda device.
    - `smooth_k` will introduce slight overhead but will improve the accuracy under most circumstances.
    """

    dtype = q.dtype
    assert SM80_ENABLED, "SM80 kernel is not available. make sure you GPUs with compute capability 8.0 or higher."
    assert q.is_cuda, "Input tensors must be on cuda."
    assert dtype in [torch.float16, torch.bfloat16], "Input tensors must be in dtype of torch.float16 or torch.bfloat16"
    assert qk_quant_gran in ["per_warp", "per_thread"], "qk_quant_gran must be either 'per_warp' or 'per_thread'."
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    if pv_accum_dtype not in ("fp32", "fp16", "fp16+fp32"):
        raise ValueError(f"Unsupported pv_accum_dtype: {pv_accum_dtype}")

    # FIXME(DefTruth): make sage attention work compatible with distributed
    # env, for example, xDiT which launch by torchrun. Without this workaround,
    # sage attention will run into illegal memory access error after first
    # inference step in distributed env for multi gpus inference. This small
    # workaround also make sage attention work compatible with torch.compile
    # through non-fullgraph compile mode.
    torch.cuda.set_device(v.device)

    head_axis, seq_axis = _layout_axes(tensor_layout)
    _tensor_layout = 0 if tensor_layout == "NHD" else 1
    _is_causal = 1 if is_causal else 0
    _qk_quant_gran = 3 if qk_quant_gran == "per_thread" else 2
    _return_lse = 1 if return_lse else 0

    head_dim_og = q.size(-1)
    head_dim = _kernel_head_dim(head_dim_og)

    # assert last dim is contiguous
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1, "Last dim of qkv must be contiguous."

    h_qo, h_kv = q.size(head_axis), k.size(head_axis)
    qo_len, kv_len = q.size(seq_axis), k.size(seq_axis)
    if h_qo % h_kv != 0:
        raise ValueError(f"num_qo_heads ({h_qo}) must be divisible by num_kv_heads ({h_kv})")

    if sm_scale is None:
        sm_scale = head_dim_og**-0.5

    if pv_accum_dtype in ["fp32", "fp16+fp32"] and smooth_v:
        warnings.warn(f"pv_accum_dtype is {pv_accum_dtype}, smooth_v will be ignored.")
        smooth_v = False

    warp_q = 16 if (head_dim == 128 and pv_accum_dtype == "fp16+fp32") else 32

    # the PV product runs in fp16, so anything else (bf16, a padded head dim, or smoothing) costs a copy of V
    value_copy_bytes = 2 * kv_len * head_dim if (dtype != torch.float16 or head_dim != head_dim_og or smooth_v) else 0
    pair_bytes = _pair_temp_bytes(
        head_dim, head_dim != head_dim_og, h_qo // h_kv, qo_len, kv_len,
        # the Triton quantizer subtracts the key mean into a copy of k; the CUDA one does it in the kernel
        key_smoothed_copy=(smooth_k and qk_quant_gran == "per_thread"),
        value_kept_bytes=value_copy_bytes,
        value_workspace_bytes=value_copy_bytes,
    )

    def quantize(q_c, k_c, v_c, km_c):
        vm = None
        if smooth_v:
            v_f16, vm = sub_mean(_pad_head_dim(v_c, head_dim), tensor_layout=tensor_layout)
        else:
            v_f16 = _pad_head_dim(v_c, head_dim).to(torch.float16)
        q_p, k_p = _pad_head_dim(q_c, head_dim), _pad_head_dim(k_c, head_dim)
        if qk_quant_gran == "per_warp":
            q_int8, q_scale, k_int8, k_scale = per_warp_int8_cuda(q_p, k_p, km_c, tensor_layout=tensor_layout, BLKQ=128, WARPQ=warp_q, BLKK=64)
        else:
            q_int8, q_scale, k_int8, k_scale = per_thread_int8_triton(q_p, k_p, km_c, tensor_layout=tensor_layout, BLKQ=128, WARPQ=warp_q, BLKK=64, WARPK=64)
        return q_int8, q_scale, k_int8, k_scale, v_f16, vm

    def launch(kernel_inputs, o_c, q_rect):
        q_int8, q_scale, k_int8, k_scale, v_f16, vm = kernel_inputs
        if pv_accum_dtype == "fp32":
            return sm80_compile.qk_int8_sv_f16_accum_f32_attn(q_int8, k_int8, v_f16, o_c, q_scale, k_scale, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)
        if pv_accum_dtype == "fp16+fp32":
            return sm80_compile.qk_int8_sv_f16_accum_f16_attn_inst_buf(q_int8, k_int8, v_f16, o_c, q_scale, k_scale, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)
        if smooth_v:
            return sm80_compile.qk_int8_sv_f16_accum_f16_fuse_v_mean_attn(q_int8, k_int8, v_f16, o_c, q_scale, k_scale, vm, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)
        return sm80_compile.qk_int8_sv_f16_accum_f16_attn(q_int8, k_int8, v_f16, o_c, q_scale, k_scale, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)

    o, lse = _attend_in_chunks(q, k, v, smooth_k, tensor_layout, sm_scale, return_lse, temp_budget_mb, pair_bytes, quantize, launch)

    if return_lse:
        return o, lse
    else:
        return o


def sageattn_qk_int8_pv_fp8_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp16",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: bool = False,
    temp_budget_mb: Optional[float] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """
    SageAttention with INT8 quantization for Q and K, FP8 PV with FP32 accumulation, implemented using CUDA.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    tensor_layout : str
        The tensor layout, either "HND" or "NHD".
        Default: "HND".

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len.
        Default: False.

    qk_quant_gran : str
        The granularity of quantization for Q and K, either "per_warp" or "per_thread".
        Default: "per_thread".

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    pv_accum_dtype : str
        The dtype of the accumulation of the product of the value tensor and the attention weights, either "fp32", "fp32+fp32" or "fp32+fp16".
        - "fp32": PV accumulation is done in fully in FP32. However, due to the hardware issue, there are only 22 valid bits in the FP32 accumulator.
        - "fp32+fp32": PV accumulation is done in FP32 (actually FP22), but added to a FP32 buffer every few iterations. This offers a balance between speed and accuracy.
        - "fp32+fp16": PV accumulation is done in FP16 with V scaled into a narrow range, and added to a FP32 buffer every few iterations.
        Default: "fp32+fp16".

    smooth_k : bool
        Whether to smooth the key tensor by subtracting the mean along the sequence dimension.
        Default: True.

    smooth_v : bool
        Whether to smooth the value tensor by subtracting the mean along the sequence dimension.
        smooth_v will be ignored unless pv_accum_dtype is "fp32".
        Default: False.

    return_lse : bool
        Whether to return the log sum of the exponentiated attention weights. Used for cases like Ring Attention.
        Default: False.

    temp_budget_mb : Optional[float]
        Target size in MiB of the temporaries alive at once; larger calls run a few KV heads at a time.
        The output is the same for any value. ``None`` uses ``sageattention.core.DEFAULT_TEMP_BUDGET_MB``,
        ``float("inf")`` never splits.
        Default: None.

    Returns
    -------
    torch.Tensor
        The output tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    torch.Tensor
        The logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax normalization factor).
        Shape: ``[batch_size, num_qo_heads, qo_len]``.
        Only returned if `return_lse` is True.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16`` or ``torch.bfloat16``
    - All tensors must be on the same cuda device.
    - `smooth_k` will introduce slight overhead but will improve the accuracy under most circumstances.
    """

    dtype = q.dtype
    assert SM89_ENABLED, "SM89 kernel is not available. Make sure you GPUs with compute capability 8.9."
    assert q.is_cuda, "Input tensors must be on cuda."
    assert dtype in [torch.float16, torch.bfloat16], "Input tensors must be in dtype of torch.float16 or torch.bfloat16"
    assert qk_quant_gran in ["per_warp", "per_thread"], "qk_quant_gran must be either 'per_warp' or 'per_thread'."
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    # an unknown value used to match no kernel at all and return the uninitialized output buffer
    if pv_accum_dtype not in ("fp32", "fp32+fp32", "fp32+fp16"):
        raise ValueError(f"Unsupported pv_accum_dtype: {pv_accum_dtype}")

    # cuda_major_version, cuda_minor_version = get_cuda_version()
    # if(cuda_major_version, cuda_minor_version) < (12, 8) and pv_accum_dtype == 'fp32+fp16':
    #     warnings.warn("cuda version < 12.8, change pv_accum_dtype to 'fp32+fp32'")
    #     pv_accum_dtype = 'fp32+fp32'

    # FIXME(DefTruth): make sage attention work compatible with distributed
    # env, for example, xDiT which launch by torchrun. Without this workaround,
    # sage attention will run into illegal memory access error after first
    # inference step in distributed env for multi gpus inference. This small
    # workaround also make sage attention work compatible with torch.compile
    # through non-fullgraph compile mode.
    torch.cuda.set_device(v.device)

    head_axis, seq_axis = _layout_axes(tensor_layout)
    _tensor_layout = 0 if tensor_layout == "NHD" else 1
    _is_causal = 1 if is_causal else 0
    _qk_quant_gran = 3 if qk_quant_gran == "per_thread" else 2
    _return_lse = 1 if return_lse else 0

    head_dim_og = q.size(-1)
    head_dim = _kernel_head_dim(head_dim_og)

    # assert last dim is contiguous
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1, "Last dim of qkv must be contiguous."

    h_qo, h_kv = q.size(head_axis), k.size(head_axis)
    qo_len, kv_len = q.size(seq_axis), k.size(seq_axis)
    if h_qo % h_kv != 0:
        raise ValueError(f"num_qo_heads ({h_qo}) must be divisible by num_kv_heads ({h_kv})")

    if sm_scale is None:
        sm_scale = head_dim_og**-0.5

    if pv_accum_dtype == 'fp32+fp32' and smooth_v:
        warnings.warn("pv_accum_dtype is 'fp32+fp32', smooth_v will be ignored.")
        smooth_v = False

    if pv_accum_dtype == 'fp32+fp16' and smooth_v:
        warnings.warn("pv_accum_dtype is 'fp32+fp16', smooth_v will be ignored.")
        smooth_v = False

    quant_v_scale_max = 448.0
    if pv_accum_dtype == 'fp32+fp16':
        quant_v_scale_max = 2.25

    # V is stored transposed and padded to 64 tokens: fp8 for the kernel, plus an fp16 copy while it is built
    kv_len_padded = (kv_len + 63) // 64 * 64
    pair_bytes = _pair_temp_bytes(
        head_dim, head_dim != head_dim_og, h_qo // h_kv, qo_len, kv_len,
        # the Triton quantizer subtracts the key mean into a copy of k; the CUDA one does it in the kernel
        key_smoothed_copy=(smooth_k and qk_quant_gran == "per_thread"),
        value_kept_bytes=kv_len_padded * head_dim,
        value_workspace_bytes=3 * kv_len_padded * head_dim,
    )

    def quantize(q_c, k_c, v_c, km_c):
        # V first: its fp16 transposed workspace is released before Q and K are quantized
        v_fp8, v_scale, vm = per_channel_fp8(_pad_head_dim(v_c, head_dim), tensor_layout=tensor_layout, scale_max=quant_v_scale_max, smooth_v=smooth_v)
        q_p, k_p = _pad_head_dim(q_c, head_dim), _pad_head_dim(k_c, head_dim)
        if qk_quant_gran == "per_warp":
            q_int8, q_scale, k_int8, k_scale = per_warp_int8_cuda(q_p, k_p, km_c, tensor_layout=tensor_layout, BLKQ=128, WARPQ=32, BLKK=64)
        else:
            q_int8, q_scale, k_int8, k_scale = per_thread_int8_triton(q_p, k_p, km_c, tensor_layout=tensor_layout, BLKQ=128, WARPQ=32, BLKK=64, WARPK=64)
        return q_int8, q_scale, k_int8, k_scale, v_fp8, v_scale, vm

    def launch(kernel_inputs, o_c, q_rect):
        q_int8, q_scale, k_int8, k_scale, v_fp8, v_scale, vm = kernel_inputs
        if pv_accum_dtype == "fp32+fp16":
            return sm89_compile.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(q_int8, k_int8, v_fp8, o_c, q_scale, k_scale, v_scale, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)
        if pv_accum_dtype == "fp32+fp32":
            return sm89_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(q_int8, k_int8, v_fp8, o_c, q_scale, k_scale, v_scale, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)
        if smooth_v:
            return sm89_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_fuse_v_mean_attn(q_int8, k_int8, v_fp8, o_c, q_scale, k_scale, v_scale, vm, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)
        return sm89_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn(q_int8, k_int8, v_fp8, o_c, q_scale, k_scale, v_scale, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)

    o, lse = _attend_in_chunks(q, k, v, smooth_k, tensor_layout, sm_scale, return_lse, temp_budget_mb, pair_bytes, quantize, launch)

    if return_lse:
        return o, lse
    else:
        return o


def sageattn_qk_int8_pv_fp8_cuda_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp32",
    smooth_k: bool = True,
    return_lse: bool = False,
    temp_budget_mb: Optional[float] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """
    SageAttention with INT8 quantization for Q and K, FP8 PV with FP32 accumulation, implemented using CUDA.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    k : torch.Tensor
        The key tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    v : torch.Tensor
        The value tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_kv_heads, kv_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, kv_len, num_kv_heads, head_dim]``.

    tensor_layout : str
        The tensor layout, either "HND" or "NHD".
        Default: "HND".

    is_causal : bool
        Whether to apply causal mask to the attention matrix. Only applicable when qo_len == kv_len.
        Default: False.

    qk_quant_gran : str
        The granularity of quantization for Q and K, either "per_warp" or "per_thread".
        Default: "per_thread".

    sm_scale : Optional[float]
        The scale used in softmax, if not provided, will be set to ``1.0 / sqrt(head_dim)``.

    pv_accum_dtype : str
        The dtype of the accumulation of the product of the value tensor and the attention weights. Only "fp32+fp32" is implemented:
        PV accumulation is done in FP32 (actually FP22), but added to a FP32 buffer every few iterations.
        Default: "fp32+fp32".

    smooth_k : bool
        Whether to smooth the key tensor by subtracting the mean along the sequence dimension.
        Default: True.

    return_lse : bool
        Whether to return the log sum of the exponentiated attention weights. Used for cases like Ring Attention.
        Default: False.

    temp_budget_mb : Optional[float]
        Target size in MiB of the temporaries alive at once; larger calls run a few KV heads at a time.
        The output is the same for any value. ``None`` uses ``sageattention.core.DEFAULT_TEMP_BUDGET_MB``,
        ``float("inf")`` never splits.
        Default: None.

    Returns
    -------
    torch.Tensor
        The output tensor. Shape:
        - If `tensor_layout` is "HND": ``[batch_size, num_qo_heads, qo_len, head_dim]``.
        - If `tensor_layout` is "NHD": ``[batch_size, qo_len, num_qo_heads, head_dim]``.

    torch.Tensor
        The logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax normalization factor).
        Shape: ``[batch_size, num_qo_heads, qo_len]``.
        Only returned if `return_lse` is True.

    Note
    ----
    - ``num_qo_heads`` must be divisible by ``num_kv_heads``.
    - The tensors `q`, `k`, and `v` must have the dtype ``torch.float16`` or ``torch.bfloat16``
    - All tensors must be on the same cuda device.
    - `smooth_k` will introduce slight overhead but will improve the accuracy under most circumstances.
    """

    dtype = q.dtype
    assert SM90_ENABLED, "SM90 kernel is not available. Make sure you GPUs with compute capability 9.0."
    assert q.is_cuda, "Input tensors must be on cuda."
    assert dtype in [torch.float16, torch.bfloat16], "Input tensors must be in dtype of torch.float16 or torch.bfloat16"
    assert qk_quant_gran in ["per_warp", "per_thread"], "qk_quant_gran must be either 'per_warp' or 'per_thread'."
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    if pv_accum_dtype == "fp32":
        raise NotImplementedError("Please use pv_accum_dtype='fp32+fp32' for sm90.")
    # an unknown value used to match no kernel at all and return the uninitialized output buffer
    if pv_accum_dtype != "fp32+fp32":
        raise ValueError(f"Unsupported pv_accum_dtype: {pv_accum_dtype}")

    torch.cuda.set_device(v.device)

    head_axis, seq_axis = _layout_axes(tensor_layout)
    _tensor_layout = 0 if tensor_layout == "NHD" else 1
    _is_causal = 1 if is_causal else 0
    _qk_quant_gran = 3 if qk_quant_gran == "per_thread" else 2
    _return_lse = 1 if return_lse else 0

    head_dim_og = q.size(-1)
    head_dim = _kernel_head_dim(head_dim_og)

    # assert last dim is contiguous
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1, "Last dim of qkv must be contiguous."

    h_qo, h_kv = q.size(head_axis), k.size(head_axis)
    qo_len, kv_len = q.size(seq_axis), k.size(seq_axis)
    if h_qo % h_kv != 0:
        raise ValueError(f"num_qo_heads ({h_qo}) must be divisible by num_kv_heads ({h_kv})")

    if sm_scale is None:
        sm_scale = head_dim_og**-0.5

    # the sm90 kernel reads V in 128-token blocks
    # TODO: modify per_channel_fp8 kernel to handle this
    v_pad_len = (128 - kv_len % 128) % 128
    kv_len_padded = kv_len + v_pad_len

    pair_bytes = _pair_temp_bytes(
        head_dim, head_dim != head_dim_og, h_qo // h_kv, qo_len, kv_len,
        # the Triton quantizer subtracts the key mean into a copy of k; the CUDA one does it in the kernel
        key_smoothed_copy=(smooth_k and qk_quant_gran == "per_thread"),
        value_kept_bytes=kv_len_padded * head_dim,
        # the fp16 token-padded copy, the fp16 transposed copy and the fp8 result
        value_workspace_bytes=5 * kv_len_padded * head_dim,
    )

    def quantize(q_c, k_c, v_c, km_c):
        # V first: its fp16 workspace is released before Q and K are quantized
        v_p = _pad_head_dim(v_c, head_dim)
        if v_pad_len > 0:
            if tensor_layout == "HND":
                v_p = torch.cat([v_p, torch.zeros(v_p.size(0), v_p.size(1), v_pad_len, v_p.size(3), dtype=v_p.dtype, device=v_p.device)], dim=2)
            else:
                v_p = torch.cat([v_p, torch.zeros(v_p.size(0), v_pad_len, v_p.size(2), v_p.size(3), dtype=v_p.dtype, device=v_p.device)], dim=1)
        v_fp8, v_scale, _ = per_channel_fp8(v_p, tensor_layout=tensor_layout, smooth_v=False)
        del v_p

        q_p, k_p = _pad_head_dim(q_c, head_dim), _pad_head_dim(k_c, head_dim)
        if qk_quant_gran == "per_warp":
            q_int8, q_scale, k_int8, k_scale = per_warp_int8_cuda(q_p, k_p, km_c, tensor_layout=tensor_layout, BLKQ=64, WARPQ=16, BLKK=128)
        else:
            q_int8, q_scale, k_int8, k_scale = per_thread_int8_triton(q_p, k_p, km_c, tensor_layout=tensor_layout, BLKQ=64, WARPQ=16, BLKK=128, WARPK=128)
        return q_int8, q_scale, k_int8, k_scale, v_fp8, v_scale

    def launch(kernel_inputs, o_c, q_rect):
        q_int8, q_scale, k_int8, k_scale, v_fp8, v_scale = kernel_inputs
        return sm90_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(q_int8, k_int8, v_fp8, o_c, q_scale, k_scale, v_scale, _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse)

    o, lse = _attend_in_chunks(q, k, v, smooth_k, tensor_layout, sm_scale, return_lse, temp_budget_mb, pair_bytes, quantize, launch)

    if return_lse:
        return o, lse
    else:
        return o
