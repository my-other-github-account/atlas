// SPDX-License-Identifier: AGPL-3.0-only

//! Per-layer body of `BlockDiffusionDraftHead::forward_block`. Extracted
//! from `forward_block.rs` so the parent file fits the 500-LoC budget.
//! Contains the 12-step kernel chain (input_layernorm → q/k/v projections
//! → ctx K/V override → q_norm/k_norm → RoPE → attention → o_proj →
//! residual → post_attention_layernorm → MLP gate/up → silu_mul →
//! down_proj → residual). Called once per drafter layer from
//! `forward_block`'s Step 3 loop.

use anyhow::{Result, bail};

use super::{BlockDiffusionDraftHead, DflashLayer};
use crate::layer::ForwardContext;

/// Inputs passed to the per-layer kernel chain. Holds local computations
/// from the surrounding `forward_block` body so the helper can be called
/// without re-deriving them in every layer iteration.
#[allow(clippy::too_many_arguments)]
pub(super) struct LayerArgs {
    pub layer_idx: usize,
    pub n_attn: u32,
    pub eff_ctx: usize,
    pub h: u32,
    pub q_dim: u32,
    pub kv_dim: u32,
    pub inter: u32,
    pub bf16: usize,
    pub inv_sqrt_d: f32,
    pub stream: u64,
    pub ctx_kv_base: Option<spark_runtime::gpu::DevicePtr>,
    pub ctx_kv_total: usize,
    pub ctx_kv_slot_bytes: usize,
    pub ctx_kv_layer_stride_bytes: usize,
}

impl BlockDiffusionDraftHead {
    /// Run one drafter transformer layer. Mutates `self.scratch.*` buffers
    /// in place, leaving `stream_buf` updated with the layer's output.
    pub(super) fn forward_block_layer(
        &self,
        layer: &DflashLayer,
        args: &LayerArgs,
        ctx: &ForwardContext,
        debug_dump: bool,
    ) -> Result<()> {
        use crate::layers::ops;

        let LayerArgs {
            layer_idx,
            n_attn,
            eff_ctx,
            h,
            q_dim,
            kv_dim,
            inter,
            bf16,
            inv_sqrt_d,
            stream,
            ctx_kv_base,
            ctx_kv_total,
            ctx_kv_slot_bytes,
            ctx_kv_layer_stride_bytes,
        } = *args;
        let gpu = ctx.gpu;
        let gamma = self.gamma as u32;
        let noise_h_offset = eff_ctx * self.hidden_size * bf16;
        let noise_q_offset = eff_ctx * q_dim as usize * bf16;
        let noise_kv_offset = eff_ctx * kv_dim as usize * bf16;
        let stream_noise = self.scratch.stream_buf.offset(noise_h_offset);
        let norm_noise = self.scratch.norm_buf.offset(noise_h_offset);
        let q_noise = self.scratch.q_buf.offset(noise_q_offset);
        let k_noise = self.scratch.k_buf.offset(noise_kv_offset);
        let v_noise = self.scratch.v_buf.offset(noise_kv_offset);
        let attn_noise = self.scratch.attn_out.offset(noise_q_offset);
        let stream_acc_noise = self.scratch.stream_acc.offset(noise_h_offset);

        let dump_bf16 = |label: &str, ptr: spark_runtime::gpu::DevicePtr, n: usize| -> Result<()> {
            if !debug_dump {
                return Ok(());
            }
            let mut buf = vec![0u8; n * 2];
            gpu.synchronize(stream)?;
            gpu.copy_d2h(ptr, &mut buf)?;
            let vals: Vec<f32> = buf
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect();
            tracing::info!("DFLASH DUMP {label} [{n}]: {:?}", &vals);
            Ok(())
        };
        let dump_this_layer = layer_idx == 0
            || (debug_dump
                && std::env::var("ATLAS_DFLASH_DEBUG_DUMP_LAYERS")
                    .ok()
                    .as_deref()
                    == Some("1"));

        // 3a. input_layernorm for the γ noise/query rows. Ctx rows only
        // supply K/V from fc_proj below; their transformer outputs are not
        // consumed by later layers in this implementation.
        ops::rms_norm(
            gpu,
            self.kernels.rms_norm,
            stream_noise,
            &layer.input_layernorm,
            norm_noise,
            gamma,
            h,
            self.rms_norm_eps,
            stream,
        )?;

        // 3b. q/k/v projections for the γ noise/query rows.
        ops::dense_gemm(
            gpu,
            self.kernels.dense_gemm,
            norm_noise,
            &layer.q_proj,
            q_noise,
            gamma,
            q_dim,
            h,
            stream,
        )?;
        ops::dense_gemm(
            gpu,
            self.kernels.dense_gemm,
            norm_noise,
            &layer.k_proj,
            k_noise,
            gamma,
            kv_dim,
            h,
            stream,
        )?;
        ops::dense_gemm(
            gpu,
            self.kernels.dense_gemm,
            norm_noise,
            &layer.v_proj,
            v_noise,
            gamma,
            kv_dim,
            h,
            stream,
        )?;

        // 3b'. Ctx K/V override from the per-sequence precomputed cache.
        if eff_ctx > 0 {
            let base = ctx_kv_base
                .ok_or_else(|| anyhow::anyhow!("DFlash ctx K/V cache missing"))?;
            if ctx_kv_total < eff_ctx {
                bail!("DFlash ctx K/V cache shorter than requested ctx window");
            }
            let start_slot = ctx_kv_total - eff_ctx;
            let layer_base = base.offset(layer_idx * ctx_kv_layer_stride_bytes);
            let k_src = layer_base.offset(start_slot * ctx_kv_slot_bytes);
            let v_src = layer_base.offset(
                self.max_seq_len * ctx_kv_slot_bytes + start_slot * ctx_kv_slot_bytes,
            );
            gpu.copy_d2d_async(k_src, self.scratch.k_buf, eff_ctx * ctx_kv_slot_bytes, stream)?;
            gpu.copy_d2d_async(v_src, self.scratch.v_buf, eff_ctx * ctx_kv_slot_bytes, stream)?;
        }

        if dump_this_layer {
            dump_bf16(&format!("layer{layer_idx}.k_buf[ctx0].pre_k_norm"), self.scratch.k_buf, 10)?;
            dump_bf16(&format!("layer{layer_idx}.v_buf[ctx0]"), self.scratch.v_buf, 10)?;
            dump_bf16(&format!("layer{layer_idx}.q_buf[noise0].pre_q_norm"), q_noise, 10)?;
            dump_bf16(&format!("layer{layer_idx}.k_buf[noise0].pre_k_norm"), k_noise, 10)?;
        }

        // 3c. q_norm / k_norm — per-head RMSNorm over head_dim slices.
        ops::rms_norm(
            gpu,
            self.kernels.rms_norm,
            q_noise,
            &layer.q_norm,
            q_noise,
            gamma * self.num_q_heads as u32,
            self.head_dim as u32,
            self.rms_norm_eps,
            stream,
        )?;
        ops::rms_norm(
            gpu,
            self.kernels.rms_norm,
            k_noise,
            &layer.k_norm,
            k_noise,
            gamma * self.num_kv_heads as u32,
            self.head_dim as u32,
            self.rms_norm_eps,
            stream,
        )?;
        if dump_this_layer {
            dump_bf16(&format!("layer{layer_idx}.k_buf[ctx0].post_k_norm"), self.scratch.k_buf, 10)?;
            dump_bf16(&format!("layer{layer_idx}.q_buf[noise0].post_q_norm"), q_noise, 10)?;
            dump_bf16(&format!("layer{layer_idx}.k_buf[noise0].post_k_norm"), k_noise, 10)?;
        }

        // 3d. RoPE for the DFlash drafter, driven by the drafter checkpoint
        // config rather than target-model rotary settings.
        if self.rope_uses_yarn {
            ops::rope_yarn(
                gpu,
                self.kernels.rope_qwen3,
                q_noise,
                k_noise,
                self.scratch.position_ids.offset(eff_ctx * 4),
                gamma,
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
                gpu,
                self.kernels.rope_qwen3,
                q_noise,
                k_noise,
                self.scratch.position_ids.offset(eff_ctx * 4),
                gamma,
                self.num_q_heads as u32,
                self.num_kv_heads as u32,
                self.head_dim as u32,
                self.rotary_dim as u32,
                self.rope_theta,
                stream,
            )?;
        }
        if dump_this_layer {
            dump_bf16(&format!("layer{layer_idx}.q_buf[noise0].post_rope"), q_noise, 10)?;
            dump_bf16(&format!("layer{layer_idx}.k_buf[noise0].post_rope"), k_noise, 10)?;
            dump_bf16(&format!("layer{layer_idx}.k_buf[ctx0].post_rope"), self.scratch.k_buf, 10)?;
        }

        // 3e. attention. DFlash is non-causal inside the gamma block even
        // for sliding-attention drafter layers; the sliding_window argument
        // only limits old ctx keys. This matches the z-lab Qwen3DFlash
        // reference, where self.is_causal=false and sliding_window is passed
        // separately.
        let sliding_window = layer.sliding_window.unwrap_or(0) as u32;
        let causal = false;
        if debug_dump && sliding_window > 0 {
            tracing::info!(
                "DFlash SWA attention non-causal sliding-window path active: layer={layer_idx} sliding_window={sliding_window}"
            );
        }
        ops::prefill_attention_qkv(
            gpu,
            self.kernels.prefill_attn_qkv,
            q_noise,
            self.scratch.k_buf,
            self.scratch.v_buf,
            attn_noise,
            gamma,
            n_attn,
            eff_ctx as u32,
            self.num_q_heads as u32,
            self.num_kv_heads as u32,
            self.head_dim as u32,
            inv_sqrt_d,
            causal,
            sliding_window,
            stream,
        )?;
        if dump_this_layer {
            dump_bf16(&format!("layer{layer_idx}.attn_out[noise0]"), attn_noise, 10)?;
            dump_bf16(
                &format!("layer{layer_idx}.attn_out[noise0][1000..1010]"),
                attn_noise.offset(1000 * bf16),
                10,
            )?;
            dump_bf16(
                &format!("layer{layer_idx}.attn_out[noise0][4086..4096]"),
                attn_noise.offset(4086 * bf16),
                10,
            )?;
            // ATLAS_DFLASH_DEBUG_DUMP_FULL=1: write the FULL 4096-element
            // attn_out[noise0] row to /tmp/atlas_attn_out.bin so PyTorch
            // can run o_proj on the exact same bytes.
            if layer_idx == 0
                && std::env::var("ATLAS_DFLASH_DEBUG_DUMP_FULL")
                .ok()
                .as_deref()
                == Some("1")
            {
                let n_bytes = q_dim as usize * bf16;
                let mut buf = vec![0u8; n_bytes];
                gpu.synchronize(stream)?;
                gpu.copy_d2h(attn_noise, &mut buf)?;
                std::fs::write("/tmp/atlas_attn_out.bin", &buf)
                    .map_err(|e| anyhow::anyhow!("write attn_out dump: {e}"))?;
                tracing::info!(
                    "DFLASH DUMP wrote {} bytes attn_out[noise0] to /tmp/atlas_attn_out.bin",
                    n_bytes
                );
            }
        }

        // 3f. o_proj for γ noise/query rows only.
        ops::dense_gemm(
            gpu,
            self.kernels.dense_gemm,
            attn_noise,
            &layer.o_proj,
            stream_acc_noise,
            gamma,
            h,
            q_dim,
            stream,
        )?;
        if dump_this_layer {
            dump_bf16(
                &format!("layer{layer_idx}.stream_acc[noise0].post_o_proj"),
                stream_acc_noise,
                10,
            )?;
            dump_bf16(
                &format!("layer{layer_idx}.stream_buf[noise0].pre_residual"),
                stream_noise,
                10,
            )?;
            if layer_idx == 0
                && std::env::var("ATLAS_DFLASH_DEBUG_DUMP_FULL")
                .ok()
                .as_deref()
                == Some("1")
            {
                let n_bytes = self.hidden_size * bf16;
                let mut buf = vec![0u8; n_bytes];
                gpu.synchronize(stream)?;
                gpu.copy_d2h(stream_acc_noise, &mut buf)?;
                std::fs::write("/tmp/atlas_o_proj_out.bin", &buf)
                    .map_err(|e| anyhow::anyhow!("write o_proj_out: {e}"))?;
            }
        }

        // 3g. residual: stream_buf += stream_acc (γ noise/query rows).
        ops::residual_add(
            gpu,
            self.kernels.residual_add,
            stream_noise,
            stream_acc_noise,
            gamma * h,
            stream,
        )?;
        if dump_this_layer {
            dump_bf16(
                &format!("layer{layer_idx}.stream_buf[noise0].post_attn_residual"),
                stream_noise,
                10,
            )?;
        }

        // 3h. post_attention_layernorm for γ noise/query rows.
        ops::rms_norm(
            gpu,
            self.kernels.rms_norm,
            stream_noise,
            &layer.post_attention_layernorm,
            norm_noise,
            gamma,
            h,
            self.rms_norm_eps,
            stream,
        )?;

        // 3i. MLP: gate + up for γ noise/query rows.
        ops::dense_gemm(
            gpu,
            self.kernels.dense_gemm,
            norm_noise,
            &layer.gate_proj,
            self.scratch.mlp_intermediate,
            gamma,
            inter,
            h,
            stream,
        )?;
        ops::dense_gemm(
            gpu,
            self.kernels.dense_gemm,
            norm_noise,
            &layer.up_proj,
            self.scratch.mlp_up,
            gamma,
            inter,
            h,
            stream,
        )?;

        // 3j. silu_mul.
        ops::silu_mul(
            gpu,
            self.kernels.silu_mul,
            self.scratch.mlp_intermediate,
            self.scratch.mlp_up,
            self.scratch.mlp_intermediate,
            gamma * inter,
            stream,
        )?;

        // 3k. down_proj for γ noise/query rows.
        ops::dense_gemm(
            gpu,
            self.kernels.dense_gemm,
            self.scratch.mlp_intermediate,
            &layer.down_proj,
            stream_acc_noise,
            gamma,
            h,
            inter,
            stream,
        )?;

        // 3l. residual for γ noise/query rows.
        ops::residual_add(
            gpu,
            self.kernels.residual_add,
            stream_noise,
            stream_acc_noise,
            gamma * h,
            stream,
        )?;
        if dump_this_layer {
            dump_bf16(&format!("layer{layer_idx}.stream_buf[noise0].post_layer"), stream_noise, 10)?;
        }

        Ok(())
    }
}
