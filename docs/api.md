# API Reference

## Softmax attention

The main functions implement scaled dot product attention
(softmax(Q @ K^T * softmax_scale) @ V), with the same names and arguments as
[flash-attn](https://github.com/Dao-AILab/flash-attention), taking and
returning JAX arrays:

```python
from flywheel_tpu import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache
```

All inputs must be bfloat16, except a paged KV cache, which may also be
float8_e4m3fn or float8_e5m2. `dropout_p`, `alibi_slopes`, `deterministic`,
`return_attn_probs` and `attention_chunk` are accepted for compatibility and
raise `NotImplementedError` on any non-default value. `interpret=True` runs
the Pallas TPU interpreter, e.g. on CPU.

### flash_attn_func

```python
flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                window_size=(-1, -1), attention_chunk=None, softcap=0.0,
                alibi_slopes=None, deterministic=False, return_attn_probs=False,
                return_softmax_lse=False, interpret=False, head_dim=None,
                token_major=False, *, rotary_cos=None, rotary_sin=None,
                rotary_interleaved=False, rotary_k=True, heads_outer_fold=False,
                learnable_sink=None):
"""Unlike flash-attn, the default layout is head-major, (batch, nheads, seqlen, headdim),
which is the kernel's own layout, so no operand is relaid out.
Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
If the row of the mask is all zero, the output will be zero (and lse -inf).
If window_size != (-1, -1), implements sliding window local attention. Query at position i
will only attend to keys between
[i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.
seqlen_q may be any length. seqlen_k must be a multiple of 128 unless causal=True or
window_size[1] == 0.
jax.grad runs the Pallas backward kernel for MHA and MQA/GQA with causal or full masks.
window_size, softcap, rotary, heads_outer_fold and learnable_sink are forward-only: their
gradient raises NotImplementedError.

Arguments:
    q: (batch_size, nheads, seqlen_q, headdim)
    k: (batch_size, nheads_k, seqlen_k, headdim)
    v: (batch_size, nheads_k, seqlen_k, headdim_v). headdim_v may differ from headdim.
        With token_major=True, q/k/v are (batch_size, seqlen, nheads * headdim).
    softmax_scale: float. The scaling of QK^T before applying softmax.
        Default to 1 / sqrt(headdim).
    causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
    window_size: (left, right). If not (-1, -1), implements sliding window local attention.
    softcap: float. Anything > 0 activates softcapping attention:
        tanh(softmax_scale * q @ k^T / softcap) * softcap.
    return_softmax_lse: bool. Whether to also return the logsumexp of the scaled, masked
        attention scores.
    head_dim: int. Required with token_major=True, where the fused last axis alone does not
        give the head split: a multiple of 128, or 64 with q, k and v all at headdim 64.
    token_major: bool. See above.
    rotary_cos [optional]: (seqlen_ro, headdim / 2), in q's dtype or float32. The cos of the
        rotary embedding applied to q and k inside the kernel. headdim must be divisible by 16.
        k is rotated at positions 0 .. seqlen_k - 1 and q from seqlen_k - seqlen_q on, so
        seqlen_q <= seqlen_k.
    rotary_sin [optional]: (seqlen_ro, headdim / 2). Similar to rotary_cos.
    rotary_interleaved: bool. Only applicable if rotary_cos and rotary_sin are passed in.
        If True, rotary embedding will combine dimensions 0 & 1, 2 & 3, etc. If False,
        rotary embedding will combine dimensions 0 & headdim / 2, 1 & headdim / 2 + 1
        (i.e. GPT-NeoX style).
    rotary_k: bool. If False, only q is rotated.
    heads_outer_fold: bool. q/k/v and out are (nheads, batch_size, seqlen, headdim) instead.
        Forward-only, with no return_softmax_lse and only q-only rotary (rotary_k=False).
    learnable_sink [optional]: (nheads,), float. One sink logit per query head (gpt-oss
        attention sinks), on the scale of the softcapped scores: exp(learnable_sink[h])
        joins head h's softmax denominator with no value row, and lse includes it. A row
        with no visible key returns out = 0 and lse = learnable_sink[h]. Each logit must be
        finite or -inf (no sink). May be traced.
Return:
    out: (batch_size, nheads, seqlen_q, headdim_v), or (batch_size, seqlen_q,
        nheads * headdim_v) with token_major=True.
    softmax_lse [optional, if return_softmax_lse=True]: (batch_size, nheads, seqlen_q), float32.
        The natural-log logsumexp of each row of the scaled, masked attention scores.
"""
```

### flash_attn_varlen_func

```python
flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                       dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
                       softcap=0.0, alibi_slopes=None, deterministic=False,
                       return_attn_probs=False, return_softmax_lse=False, interpret=False,
                       head_dim=None, token_major=False, block_sizes=None, *,
                       rotary_cos=None, rotary_sin=None, rotary_interleaved=False,
                       rotary_k=True, block_table=None, seqused_k=None, num_active=None,
                       k_descale=None, v_descale=None, nheads_k=None,
                       learnable_sink=None, guard_replay_unroll=1):
"""Attention over sequences packed along the token axis. Unlike flash-attn, the default layout
is head-major, (nheads, total, headdim), which is the kernel's own layout, so no operand is
relaid out.
causal and window_size are bottom-right aligned per sequence, as in flash_attn_func. A row
with no visible key is unspecified, so causal needs seqlen_k >= seqlen_q for every sequence.
Rotary uses per-sequence positions. Forward-only: jax.grad raises NotImplementedError.

Arguments:
    q: (nheads, total_q, headdim), where total_q = total number of query tokens in the batch.
    k: (nheads_k, total_k, headdim), where total_k = total number of key tokens in the batch.
    v: (nheads_k, total_k, headdim_v).
        With token_major=True, q/k/v are (total, nheads * headdim).
    cu_seqlens_q: (batch_size + 1,), int. The cumulative sequence lengths of the sequences
        in the batch, used to index into q. May be traced. Rows past cu_seqlens_q[-1] are
        padding that never attends or is attended.
    cu_seqlens_k: (batch_size + 1,), int. The cumulative sequence lengths of the sequences
        in the batch, used to index into k and v.
    max_seqlen_q: int. Maximum query sequence length in the batch. Must be static: it only
        caps the kernel's block sizes and is bucketed to a power of two, so an underestimate
        is slow, not wrong.
    max_seqlen_k: int. Maximum key sequence length in the batch. Must be static, as above.
        The rotary tables must cover it.
    block_sizes [optional]: (block_q, block_kv, block_q_compute, block_kv_compute). Pins the
        forward tiles instead of the tuned or analytic ones; block_q and block_kv must be
        multiples of 128.
    guard_replay_unroll [optional]: int >= 1, packed K/V only. Unroll factor of the replay
        that recomputes a head whose scores overflow the first pass's softmax base. The
        default 1 keeps the replay rolled and the kernel's code small. A larger factor
        speeds up the replay when it runs, but the larger kernel slows every call once
        libtpu splits its hot loop over several instruction overlays.
    block_table [optional]: (batch_size, max_num_blocks_per_seq), int. Reads k as a paged KV
        cache, read-only: one merged (num_blocks, page_block_size, cache_heads, headdim)
        cache laid out as flash_attn_with_kvcache's, bf16 or fp8, with v and cu_seqlens_k
        None. page_block_size is a multiple of 128; headdim is a multiple of 128, or 64 on
        the packed (num_blocks, page_block_size, rows, 128) cache; any nheads_k. q stays
        head-major; token_major and rotary_k=True are not supported,
        and window_size takes a right bound of -1 or 0 only (causal forces 0).
    seqused_k [optional]: (batch_size,), int. With block_table, each sequence's kv length,
        its new tokens included, which the cache must already hold; max_seqlen_k bounds it.
    num_active [optional]: int, may be traced. With block_table, only the first num_active
        sequences attend; rows past the last of them return out = 0 and lse = -inf.
    k_descale, v_descale, nheads_k [optional]: with block_table, as in
        flash_attn_with_kvcache. An fp8 cache and a headdim 64 cache need nheads_k.
    learnable_sink [optional]: as in flash_attn_func. Padding rows and rows past
        num_active still return out = 0 and lse = -inf.
    The other arguments are as in flash_attn_func.
Return:
    out: (nheads, total_q, headdim_v), or (total_q, nheads * headdim_v) with token_major=True.
    softmax_lse [optional, if return_softmax_lse=True]: (nheads, total_q), float32.
"""
```

### flash_attn_with_kvcache

```python
flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, *, cache_seqlens,
                        cache_batch_idx=None, block_table=None, num_active=None,
                        cu_seqlens_q=None, max_seqlen_q=None, softmax_scale=None,
                        causal=False, window_size=(-1, -1), softcap=0.0,
                        return_softmax_lse=False, interpret=False, k_descale=None,
                        v_descale=None, nheads_k=None, learnable_sink=None):
"""
If k and v are not None, they are appended to the cache after each row's cache_seqlens
entries, and attention runs against the updated cache, all in 1 kernel. This is useful for
incremental decoding: pass in the cache from the previous step and the new keys/values of
the current step.

JAX arrays are immutable, so unlike flash-attn the updated cache is returned. The function
is jitted with k_cache and v_cache donated, so the update happens in place in HBM; rebind
the returned caches and do not reuse the old ones. Under an outer jax.jit, donate the caches
on that jit instead.

If you pass in k / v, you must make sure that the cache is large enough to hold the new
values. For example, the KV cache could be pre-allocated with the max sequence length, and
you can use cache_seqlens to keep track of the current sequence lengths of each sequence in
the batch.

Unlike flash_attn_func, q is token-major, as in flash-attn. Decode is q with seqlen_q = 1;
seqlen_q > 1 or a packed q with cu_seqlens_q runs chunked prefill against the cache, which
needs the paged cache (block_table): the new tokens are appended, then flash_attn_varlen_func's
paged kernel attends the updated pages. A short (batch_size, seqlen_q) window with no left
window and at most 128 query rows per KV head (seqlen_q * nheads / nheads_k), such as a
speculative verify window, runs on the decode kernel instead, folded into the query heads.
The contiguous cache serves single-token decode only.

Supports MQA/GQA as flash_attn_func does. The paged cache takes any nheads_k; the contiguous
cache needs nheads_k even or 1, because its cache load packs two bf16 heads into one u32 lane.

If causal=True, the causal mask is aligned to the bottom right corner of each request's
attention matrix, as in flash_attn_func. A decode row with nothing to attend returns out = 0
and lse = -inf; on multi-token and packed calls, as in flash_attn_varlen_func, a row with no
visible key is unspecified.

If window_size != (-1, -1), implements sliding window local attention. Multi-token and
packed calls take a window right bound of -1 or 0 only (causal forces 0).

Arguments:
    q: (batch_size, seqlen_q, nheads, headdim), or (total_q, nheads, headdim) with
        cu_seqlens_q.
    k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no block_table,
        seqlen_cache a multiple of 128,
        or (num_blocks, page_block_size, 2 * nheads_k, headdim) if there's a block_table
        (i.e. paged KV cache). The paged cache merges K and V: a bfloat16 cache interleaves
        each KV head's K row and V row, [k0, v0, k1, v1, ...] (RPA v3's head order); a
        float8_e4m3fn or float8_e5m2 cache holds each head pair's two K rows then its two
        V rows, [k0, k1, v0, v1, ...], an odd nheads_k padded with one zero head.
        At headdim 64 the paged cache is (num_blocks, page_block_size, rows, 128): each KV
        head's K and V share one 128-lane row, K first, and rows is nheads_k rounded up to
        whole u32 words (a multiple of 2 for bfloat16, of 4 for float8). paged_cache_shape
        gives the shape. page_block_size must be a multiple of 128.
    v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no block_table,
        or None if there's a block_table.
    k [optional]: (batch_size, seqlen_new, nheads_k, headdim), or (total_q, nheads_k, headdim)
        with cu_seqlens_q. If not None, we concatenate k with k_cache, starting at the
        indices specified by cache_seqlens. Pass k and v together.
    v [optional]: Similar to k.
    cache_seqlens: int, or (batch_size,), int. The sequence lengths of the KV cache before
        the append.
    cache_batch_idx [optional]: (batch_size,), int. The indices used to index into the KV
        cache. If None, we assume that the batch indices are [0, 1, 2, ..., batch_size - 1].
        Contiguous cache only.
    block_table [optional]: (batch_size, max_num_blocks_per_seq), int. Maps each row's
        positions to cache pages. Pages an append writes must be private to the request.
    num_active [optional]: int. The leading rows that are real requests; later rows are
        skipped, and their out / lse are 0 / -inf on multi-token and packed calls but
        unspecified on single-token decode.
    cu_seqlens_q [optional]: (batch_size + 1,), int. Nondecreasing query boundaries from 0 to
        at most total_q; buffer padding past cu_seqlens_q[-1] returns out = 0 and lse = -inf.
    max_seqlen_q [optional]: int. Maximum query sequence length in the batch, required with
        cu_seqlens_q and rejected without it. Must be static: as in flash_attn_varlen_func it
        only caps the kernel's block sizes, so a bound off the true length is slow, not wrong.
    softmax_scale, causal, window_size, softcap, learnable_sink: as in flash_attn_func.
    k_descale, v_descale [optional]: float. Per-tensor descales of an fp8 cache, default 1
        (FlashAttention-3's): the cache stores K / k_descale and V / v_descale. k / v
        appends must already be in the cache's dtype. q stays bfloat16.
    nheads_k [optional]: int. The cache's KV head count. Defaults to k's heads, else to
        half the cache's head axis, so an fp8 cache or a headdim 64 paged cache without k
        needs it.
    cache_seqlens, cache_batch_idx, block_table, num_active, cu_seqlens_q, k_descale,
    v_descale and learnable_sink may be traced.

Return:
    out: (batch_size, seqlen_q, nheads, headdim), or (total_q, nheads, headdim) with
        cu_seqlens_q.
    softmax_lse [optional, if return_softmax_lse=True]: (batch_size, nheads, seqlen_q), or
        (nheads, total_q) with cu_seqlens_q, float32.
    k_cache, v_cache: the updated caches, or the updated merged kv_cache alone if there's a
        block_table. The full return is (out, [softmax_lse,] k_cache, v_cache) or
        (out, [softmax_lse,] kv_cache).
"""
```

To see the implementation of these functions, check
[prefill.py](../flywheel_tpu/softmax_attention/prefill.py) and
[decode.py](../flywheel_tpu/softmax_attention/decode.py).

### flash_mla_decode

Absorbed MLA decode for DeepSeek-V2/V3/R1 and Kimi-K2. The caller absorbs
W_UK into `q_nope`, applies RoPE to `q_pe` and `new_k_pe`, and applies W_UV
to the latent output. Unlike the functions above, this API is imported
from its module, not the package's top level:

```python
from flywheel_tpu.softmax_attention.mla.decode import flash_mla_decode, mla_cache_shape
```

```python
flash_mla_decode(q_nope, q_pe, new_kv_c, new_k_pe, kv_cache, kv_lens,
                 block_table, *, sm_scale, kv_scale=None, causal=True,
                 s_dtype=jnp.float32, return_lse=False, interpret=False,
                 max_seqlen_k=None):
"""Append s_q new latent tokens per request, then attend the updated cache.
The latent and RoPE form one key head; the latent is also the value.
Supports 1 <= s_q <= 16. Forward-only (no backward pass).

The cache is donated and updated in place: rebind the returned kv_cache and do not
reuse the old one. Under an outer jax.jit, donate the cache on that jit instead.

Arguments:
    q_nope: (B, s_q, H, 512), bfloat16. Non-RoPE queries with W_UK absorbed.
    q_pe: (B, s_q, H, 64), bfloat16. Queries with RoPE already applied.
    new_kv_c: (B, s_q, 512). New latent tokens in the cache's dtype.
    new_k_pe: (B, s_q, 64). New keys with RoPE already applied, in the cache's dtype.
    kv_cache: mla_cache_shape(num_pages, page_size, dtype), bfloat16 or
        float8_e4m3fn. page_size must be a multiple of 16 for bf16 or 32 for fp8.
        The cache must already hold each request's tokens before the append.
    kv_lens: (B,), int32. Tokens per request AFTER the append, unlike
        flash_attn_with_kvcache's cache_seqlens. New tokens go to
        [kv_lens - s_q, kv_lens); an active request needs kv_lens >= s_q.
        0 marks an inactive request: no append, out = 0 and lse = +inf.
    block_table: (B, pages_per_seq), int32. Maps each request's logical pages to
        cache pages. Must cover kv_lens; entries past the used pages may hold
        anything. Pages an append writes must be private to the request.
    sm_scale: float, required. The model's scale for q_nope @ latent + q_pe @ rope.
    kv_scale: float32 scalar, required for fp8 and None for bf16. Real cache
        values are fp8 * kv_scale; the caller quantizes BOTH new_kv_c and new_k_pe
        with this same scale before the call. May be traced, so changing the
        scale alone does not recompile the kernel.
    causal: bool. Query token i sees positions < kv_lens - s_q + i + 1.
        If False, each query token sees all kv_lens tokens.
    s_dtype: float32 or bfloat16. Score dtype of the online-softmax replay used
        when the anchored softmax's overflow guard trips.
    return_lse: bool. Also return the natural-log logsumexp of the attention scores.
    interpret: bool. Run the Pallas TPU interpreter, e.g. on CPU.
    max_seqlen_k: int, static. A bound on kv_lens used only to select the kernel
        config; it does not truncate attention. Defaults to pages_per_seq * page_size.
        If given, must be in [s_q, pages_per_seq * page_size].
    sm_scale, causal, s_dtype, return_lse and interpret must also be static.
Return:
    (out, kv_cache), or (out, kv_cache, lse) with return_lse=True.
    out: (B, s_q, H, 512), bfloat16. Apply the model's W_UV to this latent output.
    kv_cache: the updated cache, in its input dtype and layout.
    lse: (B, H, s_q), float32.
"""
```

`mla_cache_shape(num_pages, page_size, dtype)` returns
`(num_pages, page_size // packing, packing, 640)`, where `packing` is 2 for
bf16 or 4 for fp8. This is tpu-inference MLA v2's word layout: a row-major
reshape of `(num_pages, page_size, 640)`, with each token's latent in
`[0, 512)`, RoPE key in `[512, 576)` and zero padding in `[576, 640)`.
For example, allocate a bf16 cache with
`jnp.zeros(mla_cache_shape(num_pages, page_size, jnp.bfloat16), jnp.bfloat16)`.

Implementation: [mla/decode.py](../flywheel_tpu/softmax_attention/mla/decode.py).

### mla_cache_write

MLA prefill uses a separate cache write, unlike decode's fused append. Write
the new latent tokens first, then call `flash_mla_prefill` with the updated
cache and the same chunk offsets, lengths and page table:

```python
from flywheel_tpu.softmax_attention.mla.cache_write import mla_cache_write
from flywheel_tpu.softmax_attention.mla.prefill import flash_mla_prefill

kv_cache = mla_cache_write(
    new_kv_c, new_k_pe, kv_cache, cu_q_lens, kv_lens, block_table,
)
out = flash_mla_prefill(
    q_nope, q_pe, kv_cache, cu_q_lens, kv_lens, block_table,
    sm_scale=sm_scale, max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
)  # bf16 cache; pass kv_scale for an fp8 cache.
```

```python
mla_cache_write(new_kv_c, new_k_pe, kv_cache, cu_q_lens, kv_lens,
                 block_table, *, interpret=False):
"""Write each request's packed chunk into its paged latent cache.
The cache is donated and updated in place: rebind the returned kv_cache and do not
reuse the old one. Under an outer jax.jit, donate the cache on that jit instead.

Arguments:
    new_kv_c: (T, 512). New latent tokens in the cache's dtype, packed token-major.
    new_k_pe: (T, 64). New keys with RoPE already applied, in the cache's dtype.
    kv_cache: same layout, dtypes and page-size constraints as flash_mla_decode.
    cu_q_lens: (B + 1,), int32, nondecreasing from 0 to at most T. Request r's
        chunk is rows [cu_q_lens[r], cu_q_lens[r + 1]); an empty chunk writes
        nothing, and rows past cu_q_lens[B] are padding.
    kv_lens: (B,), int32. Tokens per request after the write. A chunk of q_len
        tokens goes to [kv_lens - q_len, kv_lens); requires kv_lens >= q_len.
    block_table: (B, pages_per_seq), int32. Must cover kv_lens. Pages written
        must be private to the request; entries past the used pages may hold anything.
    interpret: bool, static. Run the Pallas TPU interpreter, e.g. on CPU.
Return:
    kv_cache: the updated cache, in its input dtype and layout. Written rows hold
        the latent, RoPE key and zero padding; every other cache bit is unchanged.
"""
```

For fp8, quantize both new tensors with the cache's per-tensor scale before
the write. `mla_cache_write` copies the quantized values without a scale
argument; pass `kv_scale` to the subsequent attention call.

Implementation: [mla/cache_write.py](../flywheel_tpu/softmax_attention/mla/cache_write.py).

### flash_mla_prefill

Attends packed query chunks to the paged latent cache. As in
`flash_mla_decode`, the caller absorbs W_UK into `q_nope`, applies RoPE to
the RoPE queries and keys, and applies W_UV to the latent output. Both
prefill APIs are forward-only and imported from their modules, not the
package's top level.

```python
flash_mla_prefill(q_nope, q_pe, kv_cache, cu_q_lens, kv_lens, block_table,
                  *, sm_scale, kv_scale=None, causal=True, return_lse=False,
                  max_seqlen_q, max_seqlen_k, interpret=False):
"""Attend each request's chunk to its cached prefix and the chunk itself.
The chunk's latent tokens must already be in the cache, e.g. via mla_cache_write.
The cache is read-only: it is neither donated nor returned.

Arguments:
    q_nope: (T, H, 512), bfloat16. Packed token-major queries with W_UK absorbed;
        H must be 8, 16, 32, 64 or 128.
    q_pe: (T, H, 64), bfloat16. Queries with RoPE already applied.
    kv_cache: same layout, dtypes and page-size constraints as flash_mla_decode.
    cu_q_lens: (B + 1,), int32. Nondecreasing chunk offsets from 0 to at most T,
        as in mla_cache_write. Empty chunks are inactive; outputs for padding rows
        past cu_q_lens[B] are unspecified.
    kv_lens: (B,), int32. Cached tokens per request, including its query chunk
        as the last q_len tokens; requires kv_lens >= q_len.
    block_table: (B, pages_per_seq), int32. Maps logical pages to cache pages;
        must cover kv_lens. Entries past the used pages may hold anything.
    sm_scale: float, required. The model's scale for q_nope @ latent + q_pe @ rope.
    kv_scale: float32 scalar, required for fp8 and None for bf16. Real cache
        values are fp8 * kv_scale. May be traced without recompiling for a new scale.
    causal: bool. Chunk token i sees positions < kv_lens - q_len + i + 1.
        If False, each query token sees all kv_lens tokens.
    return_lse: bool. Also return the natural-log logsumexp of the attention scores.
    max_seqlen_q: int, required. Static upper bound on the per-request chunk
        lengths, in [1, T]; sizes the query blocks and schedule.
    max_seqlen_k: int, required. Static upper bound on kv_lens, in
        [1, pages_per_seq * page_size]; sizes the KV blocks.
    interpret: bool. Run the Pallas TPU interpreter, e.g. on CPU.
    sm_scale, causal, return_lse and interpret must also be static.
Return:
    out, or (out, lse) with return_lse=True.
    out: (T, H, 512), bfloat16. Apply the model's W_UV to this latent output.
    lse: (H, T), float32; +inf for a non-padding row with no visible key.
"""
```

Implementation: [mla/prefill.py](../flywheel_tpu/softmax_attention/mla/prefill.py).

## Sparse attention

Two DeepSeek sparse attentions run as fused serving layers over paged caches.
Both take a ragged batch packed along the token axis, use the SparseCore to
gather what each token selected while the TensorCore attends, and are
inference-only (no backward pass):

- **DSA** (v6e, v7x): the lightning indexer scores every cached position, each
  token keeps its top-k, and MLA attends the selected latents.
- **CSA2** (v7x only): DeepSeek-V4.1's compressed sparse attention over
  selected records, a sliding window and a sink.

The implementations are in [dsa/](../flywheel_tpu/sparse_attention/dsa/) and
[csa2/](../flywheel_tpu/sparse_attention/csa2/), with tests in
[tests/sparse_attention/](../tests/sparse_attention/).

```python
from flywheel_tpu.sparse_attention.csa2.attention import Csa2Selection, csa2_attention
from flywheel_tpu.sparse_attention.dsa.attention import (
    dsa_attention, dsa_attention_from_indices, dsa_indices,
)
from flywheel_tpu.sparse_attention.dsa.cache_write import dsa_cache_shapes, dsa_cache_write
from flywheel_tpu.sparse_attention.dsa.index_cache_write import dsa_index_cache_write
from flywheel_tpu.sparse_attention.dsa.indexer import index_cache_shape
```

These arguments mean the same in every function below, for B requests and T
packed tokens:

- `cu_q_lens`: (B + 1,), int32, from 0. Request r's tokens are rows
  `[cu_q_lens[r], cu_q_lens[r + 1])`; rows past `cu_q_lens[B]` are padding, with
  a zero output.
- `kv_lens`: (B,), int32. The length of each request including its new tokens,
  which are the last of it.

### dsa_attention

```python
dsa_attention(index_queries, index_weights, index_cache, q_nope, q_pe, nope_cache,
              rope_cache, cu_q_lens, kv_lens, block_table, *, max_seqlen_k, sm_scale,
              kv_scale, top_k=2048, return_lse=False, return_indices=False,
              chunk_tokens=None, max_seqlen_q=None, route=None):
"""One DSA layer: each token attends the top_k cached positions that its request's
indexer scores highest among those it sees. Write the batch's keys and latents into the
caches first, with dsa_index_cache_write and dsa_cache_write.

Arguments:
    index_queries: (T, index_heads, 128), float8_e4m3fn. index_heads must be a multiple
        of 32.
    index_weights: (T, index_heads), float32. The weight of each index head's score.
    index_cache: index_cache_shape(num_pages, page_size), uint8. The index keys.
    q_nope: (T, nheads, 512), bfloat16. The queries with W_UK absorbed. nheads must be a
        multiple of 8, at most 128.
    q_pe: (T, nheads, 64), bfloat16. The rope queries.
    nope_cache, rope_cache: dsa_cache_shapes(num_pages, page_size), int32. The latents.
    block_table: (B, pages_per_seq), int32. The page of each request page, shared by all
        three caches, so they have one page_size: a power of two of at least 128.
    max_seqlen_k: int. A static bound on kv_lens.
    sm_scale: float. The scale of q_nope . latent + q_pe . rope.
    kv_scale: float32 scalar. The scale of the fp8 latent caches. It is traced, so a new
        value does not recompile.
    top_k: int. Positions a token attends, a multiple of 128.
    return_lse: bool. Whether to also return the natural-log lse.
    return_indices: bool. Whether to also return the selection, for
        dsa_attention_from_indices.
    chunk_tokens: int. Tokens per chunk of the pipeline. Default: chosen from T.
    max_seqlen_q: int. A static bound on the new tokens of a request. Default: T. Pass 1
        for a decode step.
    route: "sparse", "masked_dense" or "union" puts every request on that mode, and raises
        where the mode cannot serve the call. Default: each request takes a mode by its
        lengths.
Return:
    out: (T, nheads, 512), bfloat16.
    lse [optional, if return_lse=True]: (nheads, T), float32. +inf for a token that sees
        no key.
    indices [optional, if return_indices=True]: (T, top_k), int32, as in dsa_indices.
"""
```

### dsa_indices

```python
dsa_indices(index_queries, index_weights, index_cache, cu_q_lens, kv_lens, block_table,
            *, max_seqlen_k, top_k=2048, chunk_tokens=None):
"""The selection of dsa_attention without its attention. The arguments are as in
dsa_attention.

Return:
    indices: (T, top_k), int32. Positions within each token's request, -1 for an unused
        slot.
"""
```

### dsa_attention_from_indices

```python
dsa_attention_from_indices(q_nope, q_pe, nope_cache, rope_cache, topk_indices, cu_q_lens,
                           kv_lens, block_table, *, max_seqlen_k, sm_scale, kv_scale,
                           return_lse=False, chunk_tokens=None, max_seqlen_q=None,
                           route=None):
"""The attention of dsa_attention over a given selection, for a layer that reuses another
layer's.

Arguments:
    topk_indices: (T, top_k), int32. The selection, as dsa_indices returns it, with
        top_k from 1 to 16384. A token's slots from min(top_k, position + 1) on are
        ignored. A request that holds at most top_k
        positions may attend its whole causal prefix, so its tokens must name every
        position they see.
    The other arguments are as in dsa_attention.
Return:
    out, and lse if return_lse=True, as in dsa_attention.
"""
```

### DSA cache writes

```python
dsa_index_cache_write(keys, index_cache, cu_q_lens, kv_lens, block_table):
"""Quantizes the new index keys to fp8, with one scale per token, and writes them into
index_cache. index_cache is donated: rebind the returned cache.

Arguments:
    keys: (T, 128), bfloat16. The Hadamard-rotated index keys.
Return:
    index_cache: The updated cache.
"""
```

```python
dsa_cache_write(new_nope, new_rope, nope_cache, rope_cache, cu_q_lens, kv_lens,
                block_table):
"""Writes the new latents into the split latent cache. nope_cache and rope_cache are
donated: rebind the returned caches.

Arguments:
    new_nope: (T, 512), float8_e4m3fn. The latents, already quantized with the kv_scale
        that dsa_attention takes.
    new_rope: (T, 64), float8_e4m3fn. The rope keys, likewise.
Return:
    (nope_cache, rope_cache): The updated caches.
"""
```

Under an outer `jax.jit`, donate the caches on that jit instead.

### csa2_attention

```python
csa2_attention(q, swa_cache, swa_block_table, cu_q_lens, kv_lens, sink, cos_sin, *,
               sm_scale, selection=None, gathered=None, swa_windows=None,
               return_gathered=False):
"""Each token attends the records it selected, the rows of its sliding window and a
per-head sink. A record or row is both the key and the value; the sink only adds
exp(sink) to the softmax denominator. The last 64 dims of the output are then rotated
back by the token's position.

Without selection and gathered, a token attends its window and the sink alone. A layer
that shares another layer's selection takes that layer's gathered records instead of
gathering them again.

The kernel does not check lengths or page ids: a length past its cache or table reads
unrelated memory without an error. The caller writes both caches.

Arguments:
    q: (T, nheads, 512), bfloat16. nheads must be a multiple of 8, at most 128.
    swa_cache: (num_pages, page_size, 512), bfloat16. The sliding window's rows. page_size
        must be a power of two of at least 64.
    swa_block_table: (B * swa_pages_per_seq,), int32. The page of each request page,
        request after request.
    sink: (nheads,), float32. The sink logit of each head. A head at +inf outputs 0; one
        at -inf has no sink.
    cos_sin: (max_position * 64,), float32. The 32 cosines, then the 32 sines, of each
        position.
    sm_scale: float. The scale of q . k.
    selection [optional]: Csa2Selection. The records each token attends (below).
    gathered [optional]: The records that a call with return_gathered returned for the
        same tokens. Not together with selection.
    swa_windows [optional]: (2 * T,), int32. Each token's window [lo, hi), as lo, hi pairs.
        lo and hi must not decrease within a request, and hi - lo must be at most 192.
        Default: the last 128 positions up to the token.
    return_gathered: bool. Whether to also return the gathered records. Needs selection.
Return:
    out: (T, nheads, 512), bfloat16.
    gathered [optional, if return_gathered=True]: Csa2Gathered. Pass it on as is; its
        layout is internal.
"""
```

`Csa2Selection` is a named tuple:

| Field | Shape, dtype | Meaning |
|---|---|---|
| `record_cache` | (num_pages, page_records, 128), int32 | The fp8 (e4m3) records, four dims a word: byte b of word w holds dim 128 b + w. `page_records` must be a power of two of at least 8. |
| `record_scales` | (num_pages * page_records,), float32 | The scale of each record: its value is fp8 * scale. |
| `block_table` | (B * pages_per_seq,), int32 | The record page of each request page, request after request. |
| `topk_indices` | (T, top_k), int32 | The records each token selects, distinct within a token. `top_k` is from 1 to 512. |
| `record_lens` | (T,), int32 | The records each token sees. A slot is used if it is below this length and its index is in [0, `record_lens[t]`). |

## Linear attention

The linear-attention layers of hybrid models, Gated DeltaNet (GDN, e.g.
Qwen3-Next) and Kimi Delta Attention (KDA, e.g. Kimi Linear), each run as one
fused kernel: causal depthwise conv1d + silu over the packed qkv projection,
then the chunked delta rule, over a ragged serving batch whose per-request
conv and recurrent states live in slot caches:

```python
from flywheel_tpu.linear_attention import fused_conv1d_gdn, fused_conv1d_kda
```

Both are inference-only (no backward pass), take bfloat16 activations, and are
jitted with `conv_state` and `recurrent_state` donated: rebind the returned
caches and do not reuse the old ones. Their implementations are in
[gdn/wrapper.py](../flywheel_tpu/linear_attention/gdn/wrapper.py) and
[kda/wrapper.py](../flywheel_tpu/linear_attention/kda/wrapper.py), with tests in
[tests/linear_attention/](../tests/linear_attention/).

### fused_conv1d_gdn

```python
fused_conv1d_gdn(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
                 a_log, dt_bias, query_start_loc, state_indices, distribution,
                 seq_lens, read_state_indices, read_offsets=None, *, n_kq, n_v,
                 d_k, d_v, kernel_size, num_spec_tokens=0, zero_initialize_out=True,
                 compute_precision=jnp.float32, decode_tile_size=None,
                 mixed_tile_size=128, compute_chunk_size=64,
                 split_out_heads=False, batched_only=False):
"""Per token t of a sequence, after the conv1d + silu, with one (d_k, d_v) state S per
value head:
    q_t = l2norm(q_t) / sqrt(d_k),  k_t = l2norm(k_t)
    beta_t = sigmoid(b_t),  g_t = -exp(a_log) * softplus(a_t + dt_bias)
    S_t = exp(g_t) * S_{t-1} + beta_t * k_t (v_t - exp(g_t) * S_{t-1}^T k_t)^T
    o_t = S_t^T q_t
Supports grouped value heads: n_v must be divisible by n_kq, and value head h reads
q/k head h // (n_v / n_kq).
Sequences are packed along the token axis as in flash_attn_varlen_func, decodes first. A
sequence with no prior context (seq_lens equal to its new token count) starts from a zero
state, so its slots may hold garbage.

Arguments:
    qkv: (num_tokens, dim), bfloat16, dim = 2 * n_kq * d_k + n_v * d_v. q, k and v
        concatenated along the last axis in that order, each (nheads * headdim).
    b: (num_tokens, n_v). The input to beta.
    a: (num_tokens, n_v). The input to the decay gate.
    conv_state: (num_slots, kernel_size - 1, dim). The last kernel_size - 1 conv inputs
        of each slot. Slot 0 is the null block for padded or invalid tokens.
    recurrent_state: (num_slots, n_v, d_k, d_v). The state S of each slot, same null block.
    conv_weight: (dim, 1, kernel_size). The depthwise conv weight.
    conv_bias [optional]: (dim,).
    a_log: (n_v,). The per-head log decay scale.
    dt_bias: (n_v,). The bias of the decay gate.
    query_start_loc: (num_seqs + 1,), int. The cumulative token counts of the sequences,
        used to index into qkv, like cu_seqlens_q.
    state_indices: (num_seqs,), int. The slot each sequence writes its final state to.
        With num_spec_tokens > 0, the base of each request's num_spec_tokens + 1
        consecutive slots.
    distribution: (3,), int32. [decode_end, prefill_end, mixed_end]. Sequences
        [0, decode_end) are single-token decodes, or verify windows of up to
        num_spec_tokens + 1 tokens; [decode_end, mixed_end) are prefills or chunked
        prefills; sequences from mixed_end on are skipped.
    seq_lens: (num_seqs,), int. The length of each sequence including its new tokens.
    read_state_indices: (num_seqs,), int. The slot each sequence reads its initial state
        from. Equals state_indices unless prefix caching resumes from a cached state block.
    read_offsets [optional]: (num_seqs,), int32. Required if num_spec_tokens > 0: the
        number of accepted tokens minus 1 from the last verify step. A windowed sequence
        reads its state from read_state_indices[s] + read_offsets[s] and writes the state
        after window position t to state_indices[s] + t.
    n_kq, n_v: int. The number of q/k heads and of value heads.
    d_k, d_v: int. The q/k and value head dims.
    kernel_size: int. The conv kernel size, between 2 and 17.
    num_spec_tokens: int. The speculative draft tokens per request; 0 gives plain
        one-token decode.
    zero_initialize_out: bool. Whether to zero the output rows past the last real token,
        which no sequence owns.
    compute_precision: dtype. The dtype of the in-kernel math.
    decode_tile_size: int. Sequences per decode tile. None picks it from the batch and
        head counts.
    mixed_tile_size: int. Tokens per prefill tile, a multiple of compute_chunk_size.
    compute_chunk_size: int. Tokens per chunked delta-rule step: a multiple of 16 larger
        than kernel_size - 1; above 64 a multiple of 64, above 256 of 256, and so on.
    split_out_heads: bool. Return out as (num_tokens, n_v, d_v).
    batched_only: bool. The call holds only decodes or verify windows
        (distribution[0] == distribution[2]), so the prefill kernel is skipped.
Return:
    (conv_state, recurrent_state): The updated caches, in their input dtypes.
    out: (num_tokens, n_v * d_v), bfloat16, or (num_tokens, n_v, d_v) with
        split_out_heads.
    The full return is ((conv_state, recurrent_state), out).
"""
```

### fused_conv1d_kda

```python
fused_conv1d_kda(qkv, b, g, conv_state, recurrent_state, conv_weight, conv_bias,
                 a_log, dt_bias, query_start_loc, state_indices, distribution,
                 seq_lens, read_state_indices, read_offsets=None, *, n_kq, n_v,
                 d_k, d_v, kernel_size, num_spec_tokens=0, zero_initialize_out=True,
                 compute_precision=jnp.float32, decode_tile_size=4,
                 mixed_tile_size=128, compute_chunk_size=64, lower_bound=None,
                 beta_is_activated=False):
"""The gated delta rule of fused_conv1d_gdn with one decay gate per key channel: the log
decay d_t is (n_v, d_k) per token, computed from the raw gate g_t, and decays the state
row-wise:
    d_t = -exp(a_log) * softplus(g_t + dt_bias), or, with lower_bound,
          lower_bound * sigmoid(exp(a_log) * (g_t + dt_bias))
    S_t = diag(exp(d_t)) S_{t-1} + beta_t * k_t (v_t - (diag(exp(d_t)) S_{t-1})^T k_t)^T

Arguments:
    g: (num_tokens, n_v * d_k), bfloat16. The raw gate, head-major like q and k. It
        replaces fused_conv1d_gdn's a.
    a_log: (n_v,). The per-head log decay scale.
    dt_bias: (n_v * d_k,). The per-channel bias of the decay gate.
    lower_bound [optional]: float. A finite negative bound on the log decay, switching the
        gate to the sigmoid form above.
    beta_is_activated: bool. Whether b already holds beta, skipping its sigmoid.
    The other arguments and the return are as in fused_conv1d_gdn, without
        split_out_heads and batched_only; decode_tile_size must be an int.
"""
```

### ReplaySSM decode

For decode, `fused_conv1d_gdn_replay` and `fused_conv1d_kda_replay` run
[ReplaySSM](https://arxiv.org/abs/2610.13778) (Liou et al., 2026): a decode
sequence keeps its recurrent state as a checkpoint plus up to `replay_window`
records of its recent tokens, computes its outputs from them without
materializing the state, and writes a new checkpoint only when the records
would overflow. Speculative tokens commit by moving `replay_lens`, so the
recurrent state needs no per-position checkpoints. The paper implements GDN
(and Mamba-2) in vLLM; the KDA variant is our extension. The f32 checkpoint is
stored as two 16-bit planes, so a decode step reads only the bf16 high plane;
`replay_layout`, `split_checkpoint` and `merge_checkpoint` in each wrapper give
the buffer shapes and convert the checkpoint from and to f32. Their arguments
are documented in their docstrings.

## MoE

`fused_moe_softmax_topk` and `fused_moe` run the routed experts of a MoE
layer, from the routing to the combined output:

```python
from flywheel_tpu import fused_moe, fused_moe_softmax_topk
from flywheel_tpu.moe import prepare_expert_weights
```

`fused_moe_softmax_topk` takes the router logits and computes the
renormalized softmax top-k routing itself. `fused_moe` takes the routing
(`topk_weights`, `topk_ids`) from the caller, for any other routing (sigmoid
scores, grouped or biased selection). Both then sort the (token, expert) pairs
by expert, moving only the indices and the routing weights. The fused MLP
kernel gathers each expert's token rows straight from the unsorted
activations, runs the gate/up matmul, the gated activation and the down matmul
with the intermediate kept in VMEM, and scales each row by its routing weight.
The combine gathers each token's top_k rows back and sums them in f32.

On v7x the sort runs on SparseCore, and so do the combine and the routing of
`fused_moe_softmax_topk` on batches large enough to fill its vector subcores;
on v6e the routing and the sort are XLA ops and the combine is a TensorCore
kernel. The SparseCore and TensorCore sort and combine give the same bits. The
fused MLP streams each expert's weights whole when two experts of w1 and of w2
fit VMEM next to its other buffers, and otherwise in intermediate-dim blocks
sized to fit.

Both are single-device and inference-only (no backward pass), and take
bfloat16 activations and weights. The API is in
[fused_moe.py](../flywheel_tpu/moe/fused_moe.py) and the Pallas kernels in
[kernels/](../flywheel_tpu/moe/kernels/), with tests in
[tests/moe/](../tests/moe/).

The kernels take an intermediate size that is a multiple of 128.
`prepare_expert_weights(w_gate, w_up, w2)` merges the gate and up projections
into `w1` and zero-pads the intermediate up to a multiple of 128, so
tensor-parallel slices such as 192 (TP4) or 96 (TP8) of 768 run too; the zero
columns and rows leave the output unchanged. It copies the weights, so call
it once when they are loaded, not in the jitted forward.

### fused_moe_softmax_topk

```python
fused_moe_softmax_topk(hidden_states, router_logits, w1, w2, *, top_k,
                       activation="silu", tile_m=None, tail_bucket=True,
                       tail_bucket_m_values=None, pipeline_depths=None,
                       weight_block_columns=None, weight_block_segment_rows=None,
                       gather_pipeline_rows=None, interpret=False):
"""fused_moe on the renormalized softmax top-k routing of the router logits.
Each token's experts are lax.top_k's choice and order of its logits (ties to the lower
expert), and its weights the softmax over those top_k logits, which equals the softmax
over all experts renormalized over the selected ones. The output is fused_moe's on that
routing, bit for bit; where the routing runs on SparseCore, its exp can differ from
XLA's in the last f32 bit.

Arguments:
    hidden_states: (num_tokens, hidden), bfloat16. hidden must be a multiple of 256.
    router_logits: (num_tokens, num_experts), bfloat16.
    w1, w2: as in fused_moe.
    top_k: int. Experts per token, at most 16 on SparseCore.
    The remaining arguments are fused_moe's.
Return:
    out: (num_tokens, hidden), bfloat16.
"""
```

### fused_moe

```python
fused_moe(hidden_states, topk_weights, topk_ids, w1, w2, *, activation="silu",
          tile_m=None, tail_bucket=True, tail_bucket_m_values=None,
          pipeline_depths=None, weight_block_columns=None,
          weight_block_segment_rows=None, gather_pipeline_rows=None,
          interpret=False):
"""For each token t:
    out[t] = sum_k topk_weights[t, k] * (act(h @ gate) * (h @ up)) @ w2[e]
with h = hidden_states[t], e = topk_ids[t, k] and [gate | up] = w1[e].

Arguments:
    hidden_states: (..., hidden), bfloat16. hidden must be a multiple of 256.
    topk_weights: (..., top_k), float. The routing weights.
    topk_ids: (..., top_k), int. The selected experts, in [0, num_experts).
    w1: (num_experts, hidden, 2 * intermediate), bfloat16. The gate and up projections,
        merged along the last axis by prepare_expert_weights. intermediate must be a
        multiple of 128.
    w2: (num_experts, intermediate, hidden), bfloat16. The down projection, from
        prepare_expert_weights.
    activation: "silu" or "gelu" (tanh approximation).
    tile_m: int. Expert-sorted rows per step of the fused MLP. Default: a tile that
        holds a typical expert's rows when two whole experts fit VMEM, else 256 with
        weight blocks; either steps down while the buffers exceed VMEM.
    tail_bucket: bool. Run the last, partial tile of each expert at the smallest of
        tail_bucket_m_values that covers it, instead of at tile_m, which cuts the work
        spent on rows of other experts.
    tail_bucket_m_values: The static row counts tail_bucket picks from. Values at or
        above tile_m are dropped and tile_m is appended; each must be a multiple of 8
        (16 on v7x). Default: derived from the rows per expert, keeping on the
        whole-expert path the buckets whose kernel code fits the instruction memory.
    pipeline_depths: flywheel_tpu.moe.PipelineDepths. The buffer depth and issue lead
        of each DMA stream of the fused MLP. Default: the tuned depths. The output is
        bitwise the same for every legal value.
    weight_block_columns: int. Force streaming the expert weights in intermediate-dim
        blocks of this many columns, a multiple of 128 that divides intermediate.
        Default: whole experts when two of w1 and of w2 fit VMEM next to the other
        buffers, else blocks sized to fit.
    weight_block_segment_rows: int. On the weight-blocked path, run each weight block
        over static segments of this many rows.
    gather_pipeline_rows: int. On the weight-blocked path, issue the next tile's row
        gathers in segments of this many rows (a divisor of tile_m, one segment per
        weight block), interleaved with the current tile's compute.
    interpret: bool. Run the Pallas TPU interpreter, e.g. on CPU.
Return:
    out: (..., hidden), bfloat16.
"""
```

### prepare_expert_weights

```python
prepare_expert_weights(w_gate, w_up, w2):
"""The fused_moe w1 and w2 of the experts' gate, up and down projections, with
intermediate zero-padded up to padded, the next multiple of 128.

Arguments:
    w_gate, w_up: (num_experts, hidden, intermediate). The gate and up projections.
    w2: (num_experts, intermediate, hidden). The down projection.
Return:
    w1: (num_experts, hidden, 2 * padded). The padded gate and up projections, merged
        along the last axis.
    w2: (num_experts, padded, hidden).
"""
```
