// SPDX-License-Identifier: AGPL-3.0-only

//! `DraftProposer::propose` body for [`super::BlockDiffusionDraftHead`].
//!
//! Split out of `dflash_head.rs` for file-size budget. Trait impl
//! delegates to [`BlockDiffusionDraftHead::propose_drafts`].

use anyhow::{Result, bail};
use spark_runtime::gpu::DevicePtr;

use super::{BlockDiffusionDraftHead, DflashProposerState};
use crate::layer::ForwardContext;
use crate::speculative::ProposerState;

impl BlockDiffusionDraftHead {
    pub(super) fn propose_drafts(
        &self,
        last_token: u32,
        _target_hidden: DevicePtr,
        position: usize,
        num_drafts: usize,
        state: &mut dyn ProposerState,
        ctx: &ForwardContext,
        _stream: u64,
        _draft_embed_target: Option<DevicePtr>,
        _grammar_bitmask: Option<&[i32]>,
        target_hidden_stack: Option<DevicePtr>,
    ) -> Result<Vec<u32>> {
        let dstate = state
            .as_any_mut()
            .downcast_mut::<DflashProposerState>()
            .ok_or_else(|| anyhow::anyhow!("Invalid DFlash proposer state"))?;

        // ── Phase 2.5b kernel-chain scaffold (commented for next-session
        // fill-in; current path falls through to empty-Vec stub below) ──
        //
        // Reference: `dflash.py` (in the drafter's HF snapshot) lines 60-95
        // for the per-layer attention pattern. Per-layer flow (one call into
        // Atlas's existing op wrappers per bullet):
        //
        // For each layer in `self.layers`:
        //   ops::rms_norm(self.kernels.rms_norm, stream_buf, layer.input_layernorm,
        //                 norm_buf, gamma, hidden_size, eps)
        //   ops::dense_gemm(self.kernels.dense_gemm, norm_buf, layer.q_proj.weight,
        //                   q_buf, gamma, q_dim, hidden_size)        // [γ, 32*128]
        //   ops::dense_gemm(self.kernels.dense_gemm, norm_buf, layer.k_proj.weight,
        //                   k_buf, gamma, kv_dim, hidden_size)        // [γ, 4*128]
        //   ops::dense_gemm(self.kernels.dense_gemm, norm_buf, layer.v_proj.weight,
        //                   v_buf, gamma, kv_dim, hidden_size)        // [γ, 4*128]
        //   per-head q_norm: ops::rms_norm over each [γ, head_dim] slice
        //   per-head k_norm: ops::rms_norm over each [γ, head_dim] slice
        //   ops::rope_yarn(self.kernels.rope_qwen3, q_buf, k_buf, position_ids,
        //                  gamma, num_q_heads, num_kv_heads, head_dim, rotary_dim,
        //                  inv_freq, theta)
        //   ops::prefill_attention(prefill_attn_kernel, q_buf, k_buf, v_buf,
        //                          attn_out, gamma, 1, num_q_heads, num_kv_heads,
        //                          head_dim, inv_sqrt_d, /* causal = */ false,
        //                          /* sliding_window = */ 0)
        //   ops::dense_gemm(dense_gemm, attn_out, layer.o_proj.weight,
        //                   stream_buf_acc, gamma, hidden_size, q_dim)
        //   ops::residual_add(self.kernels.residual_add, stream_buf, stream_buf_acc,
        //                     stream_buf, gamma * hidden_size)
        //   ops::rms_norm(self.kernels.rms_norm, stream_buf, layer.post_attn_norm,
        //                 norm_buf, gamma, hidden_size, eps)
        //   ops::dense_gemm(dense_gemm, norm_buf, layer.gate_proj.weight,
        //                   gate_out, gamma, intermediate_size, hidden_size)
        //   ops::dense_gemm(dense_gemm, norm_buf, layer.up_proj.weight,
        //                   up_out, gamma, intermediate_size, hidden_size)
        //   ops::silu_mul(self.kernels.silu_mul, gate_out, up_out, mlp_intermediate,
        //                 gamma * intermediate_size)
        //   ops::dense_gemm(dense_gemm, mlp_intermediate, layer.down_proj.weight,
        //                   stream_buf_acc, gamma, hidden_size, intermediate_size)
        //   ops::residual_add(stream_buf, stream_buf_acc, stream_buf,
        //                     gamma * hidden_size)
        //
        // After the layer loop:
        //   ops::rms_norm(rms_norm, stream_buf, self.norm, norm_buf, gamma,
        //                 hidden_size, eps)
        //   ops::dense_gemm(dense_gemm, norm_buf, self.lm_head_shared, logits,
        //                   gamma, vocab_size, hidden_size)
        //   ops::argmax_bf16(self.kernels.argmax, logits, draft_tokens_dev,
        //                    gamma, vocab_size)
        //   gpu.copy_d2h(draft_tokens_dev, &mut host_buf, gamma * 4)
        //   parse host_buf as [u32; γ]
        //
        // Required additional state on the head (not yet allocated):
        //   - position_ids: [γ] u32 device buffer (positions = state.seq_len..+γ)
        //   - inv_freq: [head_dim/2] f32 yarn-scaled frequencies (pre-computed
        //     from drafter's rope_scaling: factor=64, beta_fast=32, beta_slow=1,
        //     original_max_position_embeddings=4096)
        //   - per-rms-norm eps from drafter config (Qwen3 default 1e-6)
        //
        // Open design questions for ctx-conditioned drafting (later iter):
        //   1. ctx_len = ? — vLLM accumulates per-token captures across all
        //      decoded positions; Atlas currently captures only the latest
        //      step's 5 hiddens (model-level single slot). Per-sequence
        //      accumulator needs to land in DflashProposerState.
        //   2. Asymmetric q_len (γ) vs k_len (γ + ctx_len) — either pad q
        //      with a dummy row or use the paged attention with a 1-block
        //      scratch cache for ctx K/V.
        //   3. RoPE position offsets — ctx K positions map to the prior
        //      decoded positions; q/noise K positions map to seq_len..+γ.

        let _ = (ctx, position, last_token);

        // Phase 2.5 stub. Real propose() implementation roadmap:
        //
        // ── Step 0: validate inputs ──
        // - target_hidden_stack must be Some(ptr) — shape [N, target_hidden]
        //   BF16 where N = self.target_layer_ids.len() (5 for Qwen3.6-DFlash).
        // - dstate.prefill_done must be true OR this is the first call after
        //   target prefill (in which case run precompute_and_store_context_kv
        //   to populate drafter KV cache from the prompt-time captures).
        //
        // ── Step 1: project current target hiddens through `fc` ──
        // - Input:  target_hidden_stack: [N * target_hidden] BF16 = [10240]
        // - Op:     dense_gemv_bf16(fc, in)         → [draft_hidden] = [2048]
        // - Op:     rms_norm(hidden_norm)           → [2048] BF16
        // - Op:     reshape_and_cache(K, V at slot dstate.seq_len) into the
        //           drafter's first layer's paged KV cache (this represents
        //           ONE token of context, written through layer 0's K/V proj
        //           → RoPE → cache slot at logical position dstate.seq_len).
        // - Note:   vLLM's `precompute_and_store_context_kv` does this for
        //           the *full* prompt prefix on the first call, and one
        //           token per step thereafter. We follow the same pattern.
        //
        // ── Step 2: build γ-token query input ──
        // - Allocate [γ, draft_hidden] scratch buffer.
        // - Embed token 0 as `last_token` via shared embed_tokens_shared.
        // - Embed tokens 1..γ as `mask_token_id` via shared embed_tokens_shared.
        // - Add the projected fc context to position 0 (Qwen3-DFlash
        //   `combine_hidden_states` semantics — verify against vLLM
        //   `qwen3_dflash.py:DFlashQwen3Model.forward`).
        //
        // ── Step 3: run γ tokens through 8 drafter layers ──
        // For each layer i in 0..self.num_layers:
        //   a. input_layernorm.rms_norm(input → x_norm)
        //   b. q_proj.gemm(x_norm → q [γ, num_q_heads * head_dim])
        //      k_proj.gemm(x_norm → k [γ, num_kv_heads * head_dim])
        //      v_proj.gemm(x_norm → v [γ, num_kv_heads * head_dim])
        //   c. q_norm.rms_norm per-head, k_norm.rms_norm per-head
        //   d. rope(q, k, position+0..γ-1)
        //   e. reshape_and_cache(k, v) into layer i's paged FP8 cache at
        //      slot positions [dstate.seq_len + 1 .. + γ]
        //   f. ops::prefill_attention_paged_fp8_dflash(...) — γ queries,
        //      bidirectional in-block + full prefix attention. Optional
        //      sliding window via self.window_size.
        //   g. o_proj.gemm(attn_out → o)
        //   h. residual_add(input, o)
        //   i. post_attention_layernorm.rms_norm
        //   j. gate_proj+up_proj+silu_mul+down_proj  (Qwen3 SwiGLU)
        //   k. residual_add
        //
        // ── Step 4: final RMSNorm + LM head ──
        // - self.norm.rms_norm
        // - dense_gemm(lm_head_shared) → [γ, vocab_size]
        // - argmax per row → γ candidate token IDs (DEVICE)
        // - copy_d2h γ × 4 bytes
        //
        // ── Step 5: state update ──
        // - dstate.seq_len += γ + 1   (drafter cache now holds prefix + γ + 1)
        //   note: the +1 is for the bonus-token slot we just appended in Step 1
        // - dstate.last_num_drafted = γ
        //
        // ── Required kernel handles (resolved via ctx.gpu.kernel(...)) ──
        // rms_norm, dense_gemv_bf16, dense_gemm_bf16, rope_qwen3_yarn,
        // reshape_and_cache_fp8, prefill_attention_paged_fp8_dflash,
        // silu_mul, residual_add, argmax_bf16, batched_embed
        //
        // Phase 2.5b first-iteration impl.
        //
        // Runs the γ-block forward chain (8 layers × Qwen3-decoder,
        // non-causal self-attention) through `forward_block`. Returns
        // **only the first draft** (1 token) so the scheduler routes
        // through the proven `step_verify_k2` path which already handles
        // SSM state rollback via the K=2 graphed verify kernel's
        // populated intermediates.
        //
        // Why cap at 1? Atlas's K=γ eager verify path (`decode_verify`)
        // does NOT populate `h_state_intermediates` — those are only
        // written by the K=2/3/4 specialized GDN kernels. So a γ-token
        // verify with partial accept (the typical case) produces garbage
        // SSM state on hybrid models like Qwen3.6-A3B (30 GDN layers).
        // Capping at 1 makes drafts.len()=1, scheduler picks K=2 verify
        // which DOES populate intermediates, SSM rollback works correctly.
        //
        // This loses the γ-parallel speedup (DFlash's main advantage)
        // but produces correct output with acceptance >0 — strict
        // improvement over no-spec when drafts match. The full γ-parallel
        // path needs either:
        //   (a) a K=γ specialized GDN verify kernel that populates
        //       intermediates per position (multi-week kernel work), or
        //   (b) restricting DFlash to pure-attention targets (Gemma-4,
        //       MiniMax-M2 dense) where SSM rollback isn't needed.
        //
        // Quality note: drafter runs WITHOUT context conditioning
        // (`ctx_len=0`) — it was trained with 5×target_hidden ctx, so
        // first-token acceptance will be poor (<<70%). Adding ctx is the
        // next iteration on top of `forward_block`.
        append_latest_context_capture(dstate, ctx, _stream, target_hidden_stack, position)?;
        if num_drafts == 0 {
            dstate.last_num_drafted = 0;
            return Ok(Vec::new());
        }
        self.ensure_projected_context_cache(dstate, ctx, _stream)?;

        let block_tokens = self
            .forward_block(
                last_token,
                position,
                ctx,
                _stream,
                // Pass the projected-context accumulator; forward_block
                // selects the most recent ctx window from it.
                if dstate.ctx_proj_len > 0 {
                    Some((dstate.ctx_proj_acc, dstate.ctx_proj_len))
                } else {
                    None
                },
                if dstate.ctx_kv_len > 0 {
                    Some((
                        dstate.ctx_kv_acc,
                        dstate.ctx_kv_len,
                        dstate.ctx_kv_slot_bytes,
                        dstate.ctx_kv_layer_stride_bytes,
                    ))
                } else {
                    None
                },
            )
            .map_err(|e| {
                tracing::warn!("DFlash forward_block failed, falling back to no-spec: {e:#}");
                e
            })?;
        // z-lab DFlash block_size/gamma includes the already-emitted token
        // at row 0; rows 1..gamma-1 are speculative drafts.
        let cap: usize = std::env::var("ATLAS_DFLASH_DRAFT_CAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(num_drafts);
        let candidate_count = block_tokens.len();
        let speculative_width = cap.min(num_drafts).min(candidate_count);
        let drafts = block_tokens
            .into_iter()
            .take(speculative_width)
            .collect::<Vec<_>>();
        static ROW0_ALIGNMENT_LOGGED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !ROW0_ALIGNMENT_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(
                "DFlash row0 skip path active: q_len={} candidate_rows={} returned_drafts={} cap={} scheduler_num_drafts={} last_token={}",
                self.gamma,
                candidate_count,
                drafts.len(),
                cap,
                num_drafts,
                last_token,
            );
        }
        dstate.last_num_drafted = drafts.len();
        Ok(drafts)
    }

    fn ensure_projected_context_cache(
        &self,
        dstate: &mut DflashProposerState,
        ctx: &ForwardContext,
        stream: u64,
    ) -> Result<()> {
        use crate::layers::ops;

        if dstate.ctx_proj_len > dstate.ctx_len {
            dstate.ctx_proj_len = 0;
            dstate.ctx_kv_len = 0;
        }
        let start = dstate.ctx_proj_len;
        let rows = dstate.ctx_len.saturating_sub(start);
        let bf16 = 2usize;
        let target_hidden_dim = self.target_layer_ids.len() * self.target_hidden_size;
        let expected_ctx_slot = target_hidden_dim * bf16;
        let expected_proj_slot = self.hidden_size * bf16;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let expected_kv_slot = kv_dim * bf16;
        let expected_kv_stride = dstate.max_ctx_len * expected_kv_slot * 2;
        if dstate.ctx_slot_bytes != expected_ctx_slot
            || dstate.ctx_proj_slot_bytes != expected_proj_slot
            || dstate.ctx_kv_slot_bytes != expected_kv_slot
            || dstate.ctx_kv_layer_stride_bytes != expected_kv_stride
        {
            bail!("DFlash projected-context cache slot size mismatch");
        }

        if rows > 0 {
            let dst = dstate
                .ctx_proj_acc
                .offset(start * dstate.ctx_proj_slot_bytes);
            let src = dstate.ctx_hidden_acc.offset(start * dstate.ctx_slot_bytes);
            if rows == 1 {
                ops::dense_gemv(
                    ctx.gpu,
                    self.kernels.dense_gemv,
                    src,
                    &self.fc,
                    dst,
                    self.hidden_size as u32,
                    target_hidden_dim as u32,
                    stream,
                )?;
            } else {
                ops::dense_gemm(
                    ctx.gpu,
                    self.kernels.dense_gemm,
                    src,
                    &self.fc,
                    dst,
                    rows as u32,
                    self.hidden_size as u32,
                    target_hidden_dim as u32,
                    stream,
                )?;
            }
            ops::rms_norm(
                ctx.gpu,
                self.kernels.rms_norm,
                dst,
                &self.hidden_norm,
                dst,
                rows as u32,
                self.hidden_size as u32,
                self.rms_norm_eps,
                stream,
            )?;
            dstate.ctx_proj_len = dstate.ctx_len;
        }

        if dstate.ctx_kv_len > dstate.ctx_proj_len {
            dstate.ctx_kv_len = 0;
        }
        let mut kv_start = dstate.ctx_kv_len;
        while kv_start < dstate.ctx_proj_len {
            let rows_left = dstate.ctx_proj_len - kv_start;
            let chunk_rows = rows_left.min(self.ctx_window.max(1));
            let pos_host: Vec<i32> = (kv_start..kv_start + chunk_rows)
                .map(|p| p as i32)
                .collect();
            let pos_bytes: Vec<u8> = pos_host.iter().flat_map(|p| p.to_le_bytes()).collect();
            ctx.gpu.copy_h2d(&pos_bytes, self.scratch.position_ids)?;
            ctx.gpu.memset(
                self.scratch.q_buf,
                0,
                chunk_rows * self.num_q_heads * self.head_dim * bf16,
            )?;
            let proj_src = dstate
                .ctx_proj_acc
                .offset(kv_start * dstate.ctx_proj_slot_bytes);
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                let layer_base =
                    dstate.ctx_kv_acc.offset(layer_idx * dstate.ctx_kv_layer_stride_bytes);
                let k_dst = layer_base.offset(kv_start * dstate.ctx_kv_slot_bytes);
                let v_dst = layer_base.offset(
                    dstate.max_ctx_len * dstate.ctx_kv_slot_bytes
                        + kv_start * dstate.ctx_kv_slot_bytes,
                );
                ops::dense_gemm(
                    ctx.gpu,
                    self.kernels.dense_gemm,
                    proj_src,
                    &layer.k_proj,
                    k_dst,
                    chunk_rows as u32,
                    kv_dim as u32,
                    self.hidden_size as u32,
                    stream,
                )?;
                ops::dense_gemm(
                    ctx.gpu,
                    self.kernels.dense_gemm,
                    proj_src,
                    &layer.v_proj,
                    v_dst,
                    chunk_rows as u32,
                    kv_dim as u32,
                    self.hidden_size as u32,
                    stream,
                )?;
                ops::rms_norm(
                    ctx.gpu,
                    self.kernels.rms_norm,
                    k_dst,
                    &layer.k_norm,
                    k_dst,
                    chunk_rows as u32 * self.num_kv_heads as u32,
                    self.head_dim as u32,
                    self.rms_norm_eps,
                    stream,
                )?;
                if self.rope_uses_yarn {
                    ops::rope_yarn(
                        ctx.gpu,
                        self.kernels.rope_qwen3,
                        self.scratch.q_buf,
                        k_dst,
                        self.scratch.position_ids,
                        chunk_rows as u32,
                        self.num_q_heads as u32,
                        self.num_kv_heads as u32,
                        self.head_dim as u32,
                        self.rotary_dim as u32,
                        self.yarn_inv_freq,
                        self.rope_theta,
                        stream,
                    )?;
                } else {
                    ops::rope(
                        ctx.gpu,
                        self.kernels.rope_qwen3,
                        self.scratch.q_buf,
                        k_dst,
                        self.scratch.position_ids,
                        chunk_rows as u32,
                        self.num_q_heads as u32,
                        self.num_kv_heads as u32,
                        self.head_dim as u32,
                        self.rotary_dim as u32,
                        self.rope_theta,
                        stream,
                    )?;
                }
            }
            kv_start += chunk_rows;
            dstate.ctx_kv_len = kv_start;
        }
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(
                "DFlash projected ctx/KV cache active: lazy fc+hidden_norm and per-layer K/V for newly committed rows"
            );
        }
        Ok(())
    }
}

fn append_latest_context_capture(
    dstate: &mut DflashProposerState,
    ctx: &ForwardContext,
    stream: u64,
    target_hidden_stack: Option<DevicePtr>,
    position: usize,
) -> Result<()> {
    // The correct DFlash loop appends all committed verifier rows after
    // verification resolves, not a single stale "latest" row immediately
    // before proposing. Keep the old path behind an opt-in diagnostic flag
    // so existing row-dump/debug scripts can still force it when needed.
    let legacy_decode_append = std::env::var("ATLAS_DFLASH_LEGACY_DECODE_APPEND")
        .ok()
        .as_deref()
        == Some("1");
    let append_bootstrap_row = !legacy_decode_append
        && target_hidden_stack.is_some()
        && dstate.ctx_len < position
        && dstate.ctx_len + 1 == position;
    if !legacy_decode_append && !append_bootstrap_row {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(
                "DFlash committed-row ctx carry active: legacy latest-row append disabled"
            );
        }
        return Ok(());
    }
    if let Some(latest_ctx) = target_hidden_stack
        && dstate.ctx_len < dstate.max_ctx_len
    {
        let dst_offset = dstate.ctx_len * dstate.ctx_slot_bytes;
        ctx.gpu.copy_d2d_async(
            latest_ctx,
            dstate.ctx_hidden_acc.offset(dst_offset),
            dstate.ctx_slot_bytes,
            stream,
        )?;
        dstate.ctx_len += 1;
        if append_bootstrap_row {
            static LOGGED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::info!(
                    "DFlash bootstrap ctx alignment active: appended committed bootstrap row before first proposal"
                );
            }
        }
    }
    Ok(())
}
