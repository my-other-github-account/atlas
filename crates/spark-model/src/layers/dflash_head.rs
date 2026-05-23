// SPDX-License-Identifier: AGPL-3.0-only

//! DFlash block-diffusion draft head implementing [`DraftProposer`].
//!
//! Block-diffusion drafter (Z Lab, arXiv 2602.06036): a small Qwen3-architecture
//! transformer (8 layers, hidden=2048, GQA 32:4, head_dim=128) that emits γ=16
//! tokens **in a single forward pass** via bidirectional in-block attention.
//! Conditioned on five intermediate hidden states captured from the target
//! model at `target_layer_ids` (e.g., `[1, 10, 19, 28, 37]` for
//! Qwen3.6-35B-A3B-DFlash), projected through a single `fc` layer at model
//! entry — NOT per-layer KV injection (early plan was wrong; cf. vLLM
//! `qwen3_dflash.py`).
//!
//! Phase 1 deliverable: type + trait wiring. The actual γ-block forward kernel
//! (`inferspark_dflash_block_attn_fp8`) lands in Phase 2; until then `propose()`
//! returns the bonus token repeated `num_drafts` times so the verify path
//! degenerates to single-token decode (acceptance ~100% but no speedup).

use parking_lot::Mutex;
use std::any::Any;

use anyhow::Result;
use spark_runtime::gpu::{DevicePtr, GpuBackend, KernelHandle};
use spark_runtime::kv_cache::PagedKvCache;

use crate::speculative::{DraftProposer, ProposerState};
use crate::weight_map::{DenseWeight, QuantizedWeight};

/// Kernel handles for the DFlash γ-block forward chain. All resolved once
/// at `BlockDiffusionDraftHead::from_weights` against the active GPU backend
/// (which compiles target-specific PTX at startup); subsequent
/// `propose()` calls just `KernelLaunch::new(...).launch(stream)`.
pub struct DflashKernels {
    pub rms_norm: KernelHandle,
    pub residual_rms_norm: KernelHandle,
    pub dense_gemv: KernelHandle,
    pub dense_gemm: KernelHandle,
    pub w4a16_gemm: KernelHandle,
    pub w4a16_gemm_t: KernelHandle,
    pub w4a16_gemm_t_strided: KernelHandle,
    pub w4a16_gemv_batch2: KernelHandle,
    pub w4a16_gemv_batch3: KernelHandle,
    pub rope_qwen3: KernelHandle,
    pub reshape_cache_fp8: KernelHandle,
    pub prefill_attn_dflash_fp8: KernelHandle,
    pub silu_mul: KernelHandle,
    pub residual_add: KernelHandle,
    pub argmax: KernelHandle,
    pub batched_embed: KernelHandle,
    /// Non-paged prefill attention (used for the γ-block self-attention
    /// when there's no persistent K/V cache to walk).
    pub prefill_attn: KernelHandle,
    /// Non-paged DFlash attention: γ query rows over ctx+γ K/V rows.
    pub prefill_attn_qkv: KernelHandle,
}

/// Per-step scratch buffers for the γ-block forward.
///
/// Sized for `n_attn_slots = ctx_window + γ` rows, where ctx_window is the
/// max number of past target positions the drafter attends to per step. The
/// first `ctx_window` slots hold post-`fc` projected target context (K/V
/// only — Q is zero-padded); the next γ slots hold the noise tokens.
///
/// At γ=16 and ctx_window=γ=16: 32 rows × 2048 BF16 × ~10 buffers = ~1.3 MB
/// per head. lm_head logits buffer is the largest single alloc:
/// 32 × 248320 × 2 = 15 MB.
pub struct DflashScratch {
    pub stream_buf: DevicePtr,
    pub norm_buf: DevicePtr,
    pub q_buf: DevicePtr,
    pub k_buf: DevicePtr,
    pub v_buf: DevicePtr,
    pub attn_out: DevicePtr,
    pub mlp_intermediate: DevicePtr,
    pub mlp_up: DevicePtr,
    pub stream_acc: DevicePtr,
    /// `[ctx_window, draft_hidden]` BF16 — fc-projected + hidden_norm'd
    /// ctx for the most recent `ctx_window` target positions.
    pub fc_proj: DevicePtr,
    pub logits: DevicePtr,
    pub draft_tokens_dev: DevicePtr,
    /// `[ctx_window + γ]` i32 positions. First ctx_window are
    /// historical target positions (decoded indices); last γ are
    /// the to-be-predicted noise positions.
    pub position_ids: DevicePtr,
}

/// Drafter-side weight precision. Defaults to BF16 because community
/// reports an FP8 acceptance-rate collapse on SM12.x; `--mtp-quantization fp8`
/// is intentionally not honored for the DFlash drafter (warned at build time).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DflashQuantization {
    Bf16,
}

/// Per-drafter-layer Qwen3-style weights. Phase 1 is BF16-only; FP8/NVFP4
/// drafter quantization is deferred (see `DflashQuantization`).
#[allow(dead_code)]
pub struct DflashLayer {
    /// Drafter-side sliding-window size for layers whose checkpoint
    /// `layer_types` entry is `sliding_attention`.
    pub sliding_window: Option<usize>,
    // Norms
    pub input_layernorm: DenseWeight,
    pub post_attention_layernorm: DenseWeight,
    // Attention (Qwen3: per-head Q/K RMSNorm)
    pub q_proj: DenseWeight,
    pub k_proj: DenseWeight,
    pub v_proj: DenseWeight,
    pub o_proj: DenseWeight,
    pub q_norm: DenseWeight,
    pub k_norm: DenseWeight,
    // MLP
    pub gate_proj: DenseWeight,
    pub up_proj: DenseWeight,
    pub down_proj: DenseWeight,
}

/// Per-sequence DFlash drafter state. One paged KV cache per drafter layer
/// (8 typical), shared block table across layers since attention shape is
/// identical layer-to-layer for a vanilla Qwen3 architecture. Mirrors
/// `MtpProposerState` in spirit; the multi-layer cache keeps it distinct.
pub struct DflashProposerState {
    /// Block table for the drafter's KV cache (shared across all drafter layers).
    pub block_table: Vec<u32>,
    /// Current logical sequence length in the drafter's KV cache. Tracks how
    /// many target-aligned positions have been written via
    /// `precompute_and_store_context_kv`.
    pub seq_len: usize,
    /// Drafts produced in the last `propose()` call. `after_verify` consults
    /// this to know how many KV positions to roll back when the accept
    /// prefix is shorter than γ.
    pub last_num_drafted: usize,
    /// Whether the prompt-time `precompute_and_store_context_kv` has been
    /// called. The first `propose()` after model build needs to run prefill
    /// over the full prompt's captured hiddens; subsequent steps incrementally
    /// append the latest accepted tokens' projections.
    pub prefill_done: bool,
    /// Multi-token accumulator for captured target hidden states. Layout:
    /// `[max_ctx_len, 5 * target_hidden]` BF16 packed. The scheduler appends
    /// the model's `dflash_hidden_save` (latest decoded position's 5 hiddens)
    /// into slot `ctx_len` after each successful verify. `propose()` reads
    /// the full populated prefix and projects all positions through `fc`
    /// at forward time. Sized for `max_seq_len` total positions; not
    /// circular — fail-fast if exceeded (drafter can't handle longer
    /// context than allocated).
    pub ctx_hidden_acc: DevicePtr,
    /// Cached output of `hidden_norm(fc(ctx_hidden_acc[row]))`. Layout:
    /// `[max_ctx_len, draft_hidden]` BF16. `propose()` appends projections
    /// lazily for newly committed rows so the drafter no longer reprojects
    /// the full context prefix every step.
    pub ctx_proj_acc: DevicePtr,
    /// Cached per-layer ctx K/V after k_proj/v_proj, k_norm, and RoPE.
    /// Layout per layer: `K[max_ctx_len, kv_dim]` then
    /// `V[max_ctx_len, kv_dim]`, BF16. This mirrors the reference
    /// precompute-context-KV path and avoids per-step ctx K/V reprojection.
    pub ctx_kv_acc: DevicePtr,
    /// Number of populated slots in `ctx_hidden_acc`. Capped at `max_ctx_len`.
    pub ctx_len: usize,
    /// Number of populated projected slots in `ctx_proj_acc`.
    pub ctx_proj_len: usize,
    /// Number of populated per-layer K/V slots in `ctx_kv_acc`.
    pub ctx_kv_len: usize,
    /// Start slot for the latest verifier-staged context rows. These rows are
    /// tentatively appended before accept-prefix resolution, then trimmed in
    /// `after_verify` to match the accepted prefix.
    pub pending_ctx_start: usize,
    /// Number of verifier-staged rows tentatively present after
    /// `pending_ctx_start`.
    pub pending_ctx_rows: usize,
    /// Allocation cap for `ctx_hidden_acc` (in slot count). Mirrors the
    /// `max_seq_len` build arg so we can clamp without re-fetching it.
    pub max_ctx_len: usize,
    /// Width (bytes) of one `ctx_hidden_acc` slot — `5 * target_hidden * bf16`.
    /// Stored to avoid re-deriving on every append.
    pub ctx_slot_bytes: usize,
    /// Width (bytes) of one `ctx_proj_acc` slot — `draft_hidden * bf16`.
    pub ctx_proj_slot_bytes: usize,
    /// Width (bytes) of one K or V slot in `ctx_kv_acc`.
    pub ctx_kv_slot_bytes: usize,
    /// Width (bytes) of one layer in `ctx_kv_acc`: K table + V table.
    pub ctx_kv_layer_stride_bytes: usize,
}

impl ProposerState for DflashProposerState {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Block-diffusion draft head. Public API is the [`DraftProposer`] trait.
///
/// The drafter shares `embed_tokens` and `lm_head` with the target — these
/// are NOT in the drafter's safetensors checkpoint (verified against
/// `z-lab/Qwen3.6-35B-A3B-DFlash` commit 42d3b34). The constructor takes
/// the target's `embed_tokens_shared` and `lm_head_shared` device pointers
/// at build time and slots them in alongside the drafter's own `fc`,
/// `hidden_norm`, `norm`, and per-layer weights.
#[allow(dead_code)]
pub struct BlockDiffusionDraftHead {
    // Drafter-architecture config (mirrors the drafter's HF config.json).
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub draft_vocab_size: usize,
    pub gamma: usize,
    pub mask_token_id: u32,
    pub window_size: Option<usize>,
    /// `target_layer_ids`. Same data as `TransformerModel::dflash_capture_layers`,
    /// repeated here so the loader is the single source of truth; the model
    /// reads these to size its capture buffer.
    pub target_layer_ids: Vec<usize>,
    /// Target-side hidden_size (used for the `fc` projection input width:
    /// `target_layer_ids.len() * target_hidden_size`).
    pub target_hidden_size: usize,

    // === Weights shared with the target ===
    /// Target's embed_tokens GPU pointer. The drafter's checkpoint has no
    /// own embeddings — both vocab and embedding dim must match the target
    /// (Qwen3.6-35B-A3B-DFlash: vocab=248320, hidden=2048 — same as target).
    pub embed_tokens_shared: DevicePtr,
    /// Target's lm_head GPU pointer. Used for the drafter's per-position
    /// argmax over `[γ, vocab]` logits.
    pub lm_head_shared: DevicePtr,
    /// Target's NVFP4 lm_head when the verifier uses it. DFlash must score
    /// candidates through the same projection as the verifier, otherwise
    /// acceptance compares BF16-drafter argmaxes against NVFP4-target argmaxes.
    pub lm_head_nvfp4: Option<QuantizedWeight>,
    /// Optional transposed copy of the same target lm_head for coalesced
    /// DFlash proposer vocab GEMM. The verifier keeps using the canonical
    /// layout, so this is proposer-local only.
    pub lm_head_nvfp4_t: Option<QuantizedWeight>,
    /// Row stride for `lm_head_nvfp4_t`'s transposed `[K/2, N_STRIDE]` layout.
    pub lm_head_nvfp4_t_stride: usize,

    // === Weights from the drafter checkpoint ===
    /// Hidden-norm applied to the projected target context before mixing
    /// with the embedded tokens (Qwen3-DFlash convention; see vLLM
    /// `DFlashQwen3Model.hidden_norm`).
    pub hidden_norm: DenseWeight,
    /// Final RMSNorm before LM head.
    pub norm: DenseWeight,
    /// `fc` projection — `[draft_hidden, target_layer_ids.len() * target_hidden_size]`
    /// BF16. Maps the stack of captured target hiddens to drafter's input space
    /// once at model entry. Replaces the earlier (incorrect) "per-layer KV
    /// injection" design.
    pub fc: DenseWeight,
    /// Optional draft-vocab-id → target-vocab-id remap. `None` when the
    /// drafter shares vocab with the target (Qwen3.6-35B-A3B-DFlash case:
    /// vocab_size == draft_vocab_size == 248320).
    pub draft_id_to_target_id: Option<DevicePtr>,
    /// Drafter transformer layers (8 for Qwen3.6-35B-A3B-DFlash).
    pub layers: Vec<DflashLayer>,

    /// Paged FP8 KV cache. One cache holding all `num_layers` drafter layers,
    /// laid out the same way the target's KV cache is — block-table-keyed,
    /// `num_layers × num_kv_heads × head_dim` per slot. Allocating a single
    /// multi-layer cache (vs. one per drafter layer) matches Atlas's existing
    /// `PagedKvCache` ABI and lets us reuse the existing `reshape_and_cache`
    /// kernel without per-layer dispatch overhead.
    pub kv_cache: Mutex<PagedKvCache>,

    /// Per-step scratch buffers (allocated once at construction, reused).
    pub scratch: DflashScratch,

    /// All kernel handles needed by `propose()` and the eventual prefill
    /// projection (`precompute_and_store_context_kv`).
    pub kernels: DflashKernels,

    /// Per-sequence ctx accumulator capacity (mirrors model's `max_seq_len`).
    /// Used by `alloc_state` to size each new sequence's `ctx_hidden_acc`.
    pub max_seq_len: usize,

    /// Pre-computed inv_freq table (`[head_dim/2]` f32 on GPU). Used when
    /// the drafter checkpoint requests YaRN RoPE; plain RoPE uses theta
    /// directly through `rope_forward`.
    pub yarn_inv_freq: DevicePtr,
    /// True when the drafter checkpoint config requests YaRN RoPE.
    pub rope_uses_yarn: bool,

    /// Drafter RoPE theta, read from the drafter checkpoint config.
    pub rope_theta: f32,

    /// rotary_dim. Drafter uses full-rotation (rotary_dim = head_dim = 128).
    pub rotary_dim: usize,

    /// RMSNorm epsilon (drafter inherits Qwen3 default 1e-6).
    pub rms_norm_eps: f32,

    /// Max number of past target positions injected into the drafter's K/V
    /// per step. Default γ — drafter sees at most γ ctx + γ noise = 2γ
    /// attention positions per step. ctx_window=0 disables ctx conditioning
    /// (degraded quality, ablation only).
    pub ctx_window: usize,

    // Quantization mode (BF16 only for Phase 1).
    pub quant: DflashQuantization,
}

mod forward_block;
mod forward_block_layer;
mod from_weights;
mod propose;

impl DraftProposer for BlockDiffusionDraftHead {
    fn alloc_state(&self, gpu: &dyn GpuBackend) -> Result<Box<dyn ProposerState>> {
        // Per-seq ctx accumulator: `[max_seq_len, 5 * target_hidden] BF16`.
        // Sized once, re-used across the seq's lifetime; reset on
        // `free_state`. At max_seq_len=16384 and 5×2048 BF16: 320 MB per
        // seq — tolerable on a single Spark with max_batch_size=1; for
        // higher batch we may want to reduce to a smaller working window.
        let bf16 = 2usize;
        let ctx_slot_bytes = self.target_layer_ids.len() * self.target_hidden_size * bf16;
        let total = self.max_seq_len * ctx_slot_bytes;
        let cleanup = |ctx_hidden_acc: Option<spark_runtime::gpu::DevicePtr>,
                       ctx_proj_acc: Option<spark_runtime::gpu::DevicePtr>,
                       ctx_kv_acc: Option<spark_runtime::gpu::DevicePtr>| {
            for ptr in [ctx_hidden_acc, ctx_proj_acc, ctx_kv_acc].into_iter().flatten() {
                if let Err(e) = gpu.free(ptr) {
                    tracing::error!("DFlash alloc_state cleanup: gpu.free({:?}): {e:#}", ptr);
                }
            }
        };

        let ctx_hidden_acc = gpu.alloc(total)?;
        let ctx_proj_slot_bytes = self.hidden_size * bf16;
        let ctx_proj_total = self.max_seq_len * ctx_proj_slot_bytes;
        let ctx_proj_acc = match gpu.alloc(ctx_proj_total) {
            Ok(ptr) => ptr,
            Err(e) => {
                cleanup(Some(ctx_hidden_acc), None, None);
                return Err(e);
            }
        };
        let kv_dim = self.num_kv_heads * self.head_dim;
        let ctx_kv_slot_bytes = kv_dim * bf16;
        let ctx_kv_layer_stride_bytes = self.max_seq_len * ctx_kv_slot_bytes * 2;
        let ctx_kv_total = self.num_layers * ctx_kv_layer_stride_bytes;
        let ctx_kv_acc = match gpu.alloc(ctx_kv_total) {
            Ok(ptr) => ptr,
            Err(e) => {
                cleanup(Some(ctx_hidden_acc), Some(ctx_proj_acc), None);
                return Err(e);
            }
        };
        // Initialize to zero so stale data doesn't leak between sequences.
        if let Err(e) = gpu.memset(ctx_hidden_acc, 0, total) {
            cleanup(Some(ctx_hidden_acc), Some(ctx_proj_acc), Some(ctx_kv_acc));
            return Err(e);
        }
        if let Err(e) = gpu.memset(ctx_proj_acc, 0, ctx_proj_total) {
            cleanup(Some(ctx_hidden_acc), Some(ctx_proj_acc), Some(ctx_kv_acc));
            return Err(e);
        }
        if let Err(e) = gpu.memset(ctx_kv_acc, 0, ctx_kv_total) {
            cleanup(Some(ctx_hidden_acc), Some(ctx_proj_acc), Some(ctx_kv_acc));
            return Err(e);
        }
        Ok(Box::new(DflashProposerState {
            block_table: Vec::with_capacity(64),
            seq_len: 0,
            last_num_drafted: 0,
            prefill_done: false,
            ctx_hidden_acc,
            ctx_proj_acc,
            ctx_kv_acc,
            ctx_len: 0,
            ctx_proj_len: 0,
            ctx_kv_len: 0,
            pending_ctx_start: 0,
            pending_ctx_rows: 0,
            max_ctx_len: self.max_seq_len,
            ctx_slot_bytes,
            ctx_proj_slot_bytes,
            ctx_kv_slot_bytes,
            ctx_kv_layer_stride_bytes,
        }))
    }

    fn propose(
        &self,
        last_token: u32,
        target_hidden: spark_runtime::gpu::DevicePtr,
        position: usize,
        num_drafts: usize,
        state: &mut dyn ProposerState,
        ctx: &crate::layer::ForwardContext,
        stream: u64,
        draft_embed_target: Option<spark_runtime::gpu::DevicePtr>,
        grammar_bitmask: Option<&[i32]>,
        target_hidden_stack: Option<spark_runtime::gpu::DevicePtr>,
    ) -> Result<Vec<u32>> {
        self.propose_drafts(
            last_token,
            target_hidden,
            position,
            num_drafts,
            state,
            ctx,
            stream,
            draft_embed_target,
            grammar_bitmask,
            target_hidden_stack,
        )
    }

    fn after_verify(
        &self,
        num_accepted: usize,
        state: &mut dyn ProposerState,
        _stream: u64,
    ) -> Result<()> {
        let dstate = state
            .as_any_mut()
            .downcast_mut::<DflashProposerState>()
            .ok_or_else(|| anyhow::anyhow!("Invalid DFlash proposer state"))?;
        if dstate.pending_ctx_rows > 0 {
            // Reference DFlash keeps target-hidden context for the current
            // block's row 0 plus accepted draft rows, then crops away the
            // rejected/future rows. The bonus token is only the next row-0
            // embedding, so its hidden is not appended yet.
            let keep_rows = (num_accepted + 1).min(dstate.pending_ctx_rows);
            let new_len = dstate
                .pending_ctx_start
                .saturating_add(keep_rows)
                .min(dstate.max_ctx_len);
            dstate.ctx_len = new_len;
            if dstate.ctx_proj_len > dstate.ctx_len {
                dstate.ctx_proj_len = dstate.ctx_len;
            }
            if dstate.ctx_kv_len > dstate.ctx_len {
                dstate.ctx_kv_len = dstate.ctx_len;
            }
            dstate.pending_ctx_start = 0;
            dstate.pending_ctx_rows = 0;
        }
        dstate.last_num_drafted = 0;
        Ok(())
    }

    fn free_state(
        &self,
        state: &mut dyn ProposerState,
        gpu: &dyn spark_runtime::gpu::GpuBackend,
    ) -> Result<()> {
        let dstate = state
            .as_any_mut()
            .downcast_mut::<DflashProposerState>()
            .ok_or_else(|| anyhow::anyhow!("Invalid DFlash proposer state"))?;
        let mut first_error = None;
        let mut free_owned = |name: &str, ptr: &mut DevicePtr| {
            if ptr.0 == 0 {
                return;
            }
            let owned = *ptr;
            if let Err(e) = gpu.free(owned) {
                tracing::error!("DFlash free_state: gpu.free({name}={owned:?}): {e:#}");
                if first_error.is_none() {
                    first_error = Some(e);
                }
            }
            *ptr = DevicePtr(0);
        };
        free_owned("ctx_hidden_acc", &mut dstate.ctx_hidden_acc);
        free_owned("ctx_proj_acc", &mut dstate.ctx_proj_acc);
        free_owned("ctx_kv_acc", &mut dstate.ctx_kv_acc);
        dstate.block_table.clear();
        dstate.seq_len = 0;
        dstate.ctx_len = 0;
        dstate.ctx_proj_len = 0;
        dstate.ctx_kv_len = 0;
        dstate.pending_ctx_start = 0;
        dstate.pending_ctx_rows = 0;
        if let Some(e) = first_error {
            return Err(e);
        }
        Ok(())
    }
}
