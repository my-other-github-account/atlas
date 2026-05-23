// SPDX-License-Identifier: AGPL-3.0-only

//! DFlash γ-block forward (Phase 2 kernel chain). Split out of
//! `dflash_head.rs` for file-size budget — body still exceeds the
//! 500 LoC target because the per-step kernel chain (fc → pos →
//! 8 drafter layers → final norm/lm_head/argmax → D2H) shares
//! many locals with no clean extraction boundary.

use anyhow::Result;
use spark_runtime::gpu::DevicePtr;

use super::BlockDiffusionDraftHead;
use crate::layer::ForwardContext;

impl BlockDiffusionDraftHead {
    pub(super) fn forward_block(
        &self,
        last_token: u32,
        position: usize,
        ctx: &ForwardContext,
        stream: u64,
        ctx_buffer: Option<(DevicePtr, usize)>,
        ctx_kv_buffer: Option<(DevicePtr, usize, usize, usize)>,
    ) -> Result<Vec<u32>> {
        use crate::layers::ops;

        let g = self.gamma as u32;
        let h = self.hidden_size as u32;
        let q_dim = (self.num_q_heads * self.head_dim) as u32;
        let kv_dim = (self.num_kv_heads * self.head_dim) as u32;
        let inter = self.intermediate_size as u32;
        let bf16 = 2usize;
        let inv_sqrt_d = 1.0f32 / (self.head_dim as f32).sqrt();
        let gpu = ctx.gpu;
        let timing = std::env::var("ATLAS_DFLASH_TIMING").ok().as_deref() == Some("1");
        let total_t0 = std::time::Instant::now();
        let mut stage_t0 = total_t0;

        // Determine effective ctx_len: capped by the configured ctx_window
        // and the accumulator's actual fill. Use the LAST `eff_ctx` ctx
        // positions (most recent) — drafter trained on locally recent
        // context, distant history adds noise to attention.
        // ATLAS_DFLASH_DEBUG_CTX_OFF=1 disables ctx entirely (eff_ctx=0)
        // for A/B testing whether the drafter actually responds to ctx.
        let force_no_ctx = std::env::var("ATLAS_DFLASH_DEBUG_CTX_OFF").ok().as_deref() == Some("1");
        let force_ctx_used: Option<usize> = std::env::var("ATLAS_DFLASH_DEBUG_CTX_USED")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let (ctx_base_ptr, ctx_total, eff_ctx) = match ctx_buffer {
            Some(_) if force_no_ctx => (None, 0, 0),
            Some((p, n)) => {
                let eff = match force_ctx_used {
                    Some(forced) => forced.min(n).min(self.ctx_window),
                    None => n.min(self.ctx_window),
                };
                (Some(p), n, eff)
            }
            None => (None, 0, 0),
        };
        let (ctx_kv_base_ptr, ctx_kv_total, ctx_kv_slot_bytes, ctx_kv_layer_stride_bytes) =
            match ctx_kv_buffer {
                Some((p, n, slot, stride)) => (Some(p), n, slot, stride),
                None => (None, 0, 0, 0),
            };
        let n_attn = (eff_ctx + self.gamma) as u32;
        let ctx_slot_bytes = self.hidden_size * bf16;

        // Debug dump gated by env var: prints first 10 BF16 floats of key
        // intermediates so a Python reference run on the same checkpoint
        // can be compared element-wise. Use ATLAS_DFLASH_DEBUG_DUMP=1.
        let debug_dump = std::env::var("ATLAS_DFLASH_DEBUG_DUMP").ok().as_deref() == Some("1");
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

        // ── Step 0: stage cached projected ctx ──
        // `propose()` lazily fills the per-sequence cache with
        // hidden_norm(fc(target_hidden_stack[row])) and per-layer K/V.
        // The hot path no longer needs to stage projected rows here.
        if let Some(base) = ctx_base_ptr {
            let start_slot = ctx_total.saturating_sub(eff_ctx);
            if eff_ctx > 0 {
                dump_bf16(
                    "step0.fc_proj.cached[0]",
                    base.offset(start_slot * ctx_slot_bytes),
                    10,
                )?;
            }
            // ATLAS_DFLASH_DEBUG_DUMP_FULL=1: write the projected ctx window
            // used by the drafter for parity/debug scripts.
            static FULL_DUMP_DONE: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if eff_ctx > 0
                && !FULL_DUMP_DONE.load(std::sync::atomic::Ordering::Relaxed)
                && std::env::var("ATLAS_DFLASH_DEBUG_DUMP_FULL")
                    .ok()
                    .as_deref()
                    == Some("1")
            {
                // Dump ALL eff_ctx slots — needed to reproduce the
                // multi-token ctx in PyTorch reference. Layout:
                // contiguous BF16, eff_ctx slots × 5 layers × 2048 dims.
                let n_bytes = eff_ctx * ctx_slot_bytes;
                let mut buf = vec![0u8; n_bytes];
                gpu.synchronize(stream)?;
                gpu.copy_d2h(base.offset(start_slot * ctx_slot_bytes), &mut buf)?;
                if let Err(e) = std::fs::write("/tmp/atlas_projected_ctx.bin", &buf) {
                    tracing::warn!("DFLASH DUMP_FULL: projected ctx write failed: {e}");
                } else {
                    tracing::info!(
                        "DFLASH DUMP_FULL: wrote {} bytes ({} ctx slots × {} BF16 elements) to /tmp/atlas_projected_ctx.bin (last_token={}, position={}, eff_ctx={})",
                        n_bytes,
                        eff_ctx,
                        ctx_slot_bytes / 2,
                        last_token,
                        position,
                        eff_ctx,
                    );
                }
                FULL_DUMP_DONE.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if timing {
            gpu.synchronize(stream)?;
            tracing::info!(
                "DFLASH timing forward_block.ctx_cache_us={} eff_ctx={} ctx_total={}",
                stage_t0.elapsed().as_micros(),
                eff_ctx,
                ctx_total
            );
            stage_t0 = std::time::Instant::now();
        }

        // ── Step 1: build position ids ──
        // Layout: [ctx_pos_0, ..., ctx_pos_{eff_ctx-1}, seq_pos, ..., seq_pos+γ-1].
        // ctx_pos_i = position - eff_ctx + i — the absolute target indices
        // of the captured positions in chronological order.
        let ctx_start = position.saturating_sub(eff_ctx);
        let pos_host: Vec<i32> = (0..eff_ctx)
            .map(|i| (ctx_start + i) as i32)
            .chain((0..self.gamma).map(|i| (position + i) as i32))
            .collect();
        let pos_bytes: Vec<u8> = pos_host.iter().flat_map(|p| p.to_le_bytes()).collect();
        gpu.copy_h2d(&pos_bytes, self.scratch.position_ids)?;
        if debug_dump {
            tracing::info!(
                "DFLASH DUMP positions: eff_ctx={} ctx_total={} position={} pos_ids[0..min(8,n_attn)]={:?}",
                eff_ctx,
                ctx_total,
                position,
                &pos_host[..pos_host.len().min(8)]
            );
        }

        // ── Step 2: stream_buf layout ──
        // First eff_ctx rows: zero (Q-side ctx is zero; K/V-side gets
        // overwritten in step 3b' below). Next γ rows: embed of
        // [last_token, mask, mask, ..., mask].
        // Total stream_buf width = n_attn rows.
        if eff_ctx > 0 {
            gpu.memset(
                self.scratch.stream_buf,
                0,
                eff_ctx * self.hidden_size * bf16,
            )?;
        }
        let token_ids_host: Vec<i32> = std::iter::repeat_n(0i32, eff_ctx)
            .chain(std::iter::once(last_token as i32))
            .chain(std::iter::repeat_n(
                self.mask_token_id as i32,
                self.gamma - 1,
            ))
            .collect();
        if debug_dump {
            tracing::info!(
                "DFLASH DUMP token_ids_host: last_token={} mask={} eff_ctx={} ids[0..8]={:?}",
                last_token,
                self.mask_token_id,
                eff_ctx,
                &token_ids_host[..token_ids_host.len().min(8)],
            );
        }
        let tid_bytes: Vec<u8> = token_ids_host
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        gpu.copy_h2d(&tid_bytes, self.scratch.draft_tokens_dev)?;
        ops::batched_embed(
            gpu,
            self.kernels.batched_embed,
            self.scratch.draft_tokens_dev,
            self.embed_tokens_shared,
            self.scratch.stream_buf,
            n_attn,
            h,
            stream,
        )?;
        // Re-zero ctx slots (batched_embed wrote token-0 embedding to them).
        if eff_ctx > 0 {
            gpu.memset(
                self.scratch.stream_buf,
                0,
                eff_ctx * self.hidden_size * bf16,
            )?;
        }
        // ATLAS_DFLASH_DEBUG_FORCE_NOISE_PATTERN=1: overwrite noise rows
        // [eff_ctx..n_attn) with a deterministic pattern matching the
        // PyTorch reference. Lets us compare layer-0 q/k/v post-projection
        // when both Atlas and PyTorch see identical input.
        let force_noise_pattern = std::env::var("ATLAS_DFLASH_DEBUG_FORCE_NOISE_PATTERN")
            .ok()
            .as_deref()
            == Some("1");
        if force_noise_pattern {
            let mut bytes = Vec::with_capacity(self.gamma * self.hidden_size * 2);
            for t in 0..self.gamma {
                for j in 0..self.hidden_size {
                    let v =
                        0.001_f32 * ((t + 1) as f32) * ((j + 1) as f32) / (self.hidden_size as f32);
                    let bf16_bits = (v.to_bits() >> 16) as u16;
                    bytes.extend_from_slice(&bf16_bits.to_le_bytes());
                }
            }
            gpu.copy_h2d(
                &bytes,
                self.scratch
                    .stream_buf
                    .offset(eff_ctx * self.hidden_size * bf16),
            )?;
        }
        if timing {
            gpu.synchronize(stream)?;
            tracing::info!(
                "DFLASH timing forward_block.embed_pos_us={} n_attn={}",
                stage_t0.elapsed().as_micros(),
                n_attn
            );
            stage_t0 = std::time::Instant::now();
        }

        // ── Step 3: 8 drafter layers ──
        //
        // All compute runs on `n_attn = eff_ctx + γ` rows. Slots [0..eff_ctx]
        // are CTX (Q-zero / KV from fc_proj projection) and slots
        // [eff_ctx..n_attn] are NOISE (full Q/K/V from embeddings).
        // Per-layer flow follows `dflash.py:Qwen3DFlashDecoderLayer.forward`.
        // Body extracted to `forward_block_layer.rs` for the 500-LoC budget.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let args = super::forward_block_layer::LayerArgs {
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
                ctx_kv_base: ctx_kv_base_ptr,
                ctx_kv_total,
                ctx_kv_slot_bytes,
                ctx_kv_layer_stride_bytes,
            };
            self.forward_block_layer(layer, &args, ctx, debug_dump)?;
        }
        if timing {
            gpu.synchronize(stream)?;
            tracing::info!(
                "DFLASH timing forward_block.layers_us={} layers={} n_attn={}",
                stage_t0.elapsed().as_micros(),
                self.layers.len(),
                n_attn
            );
            stage_t0 = std::time::Instant::now();
        }
        // Drop the original inline loop body — extracted to helper.

        // ── Step 4: final RMSNorm + LM head on noise rows only ──
        // Skip ctx slots [0..eff_ctx] (their stream_buf is garbage from
        // layer accumulation). Read from offset `eff_ctx * h * bf16`.
        let noise_byte_offset = eff_ctx * self.hidden_size * bf16;
        let stream_noise = self.scratch.stream_buf.offset(noise_byte_offset);
        let norm_noise = self.scratch.norm_buf.offset(noise_byte_offset);
        ops::rms_norm(
            gpu,
            self.kernels.rms_norm,
            stream_noise,
            &self.norm,
            norm_noise,
            self.gamma as u32,
            h,
            self.rms_norm_eps,
            stream,
        )?;
        // z-lab DFlash block semantics normally treat row 0 as the
        // already-emitted token and rows 1..gamma-1 as speculative drafts.
        // Keep a diagnostic switch for row-layout parity checks.
        let row0_as_draft =
            std::env::var("ATLAS_DFLASH_ROW0_AS_DRAFT").ok().as_deref() == Some("1");
        let candidate_rows = if row0_as_draft {
            self.gamma
        } else {
            self.gamma.saturating_sub(1)
        };
        if candidate_rows == 0 {
            return Ok(Vec::new());
        }
        let norm_candidates = if row0_as_draft {
            static LOGGED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::info!("DFlash row0-as-draft diagnostic active");
            }
            norm_noise
        } else {
            norm_noise.offset(self.hidden_size * bf16)
        };
        if let Some(ref lm_head_nvfp4) = self.lm_head_nvfp4 {
            match candidate_rows {
                2 => ops::w4a16_gemv_batch2(
                    gpu,
                    self.kernels.w4a16_gemv_batch2,
                    norm_candidates,
                    lm_head_nvfp4,
                    self.scratch.logits,
                    self.vocab_size as u32,
                    h,
                    stream,
                )?,
                3 => ops::w4a16_gemv_batch3(
                    gpu,
                    self.kernels.w4a16_gemv_batch3,
                    norm_candidates,
                    lm_head_nvfp4,
                    self.scratch.logits,
                    self.vocab_size as u32,
                    h,
                    stream,
                )?,
                _ => {
                    if let Some(ref lm_head_nvfp4_t) = self.lm_head_nvfp4_t {
                        ops::w4a16_gemm_n128_strided(
                            gpu,
                            self.kernels.w4a16_gemm_t_strided,
                            norm_candidates,
                            lm_head_nvfp4_t,
                            self.scratch.logits,
                            candidate_rows as u32,
                            self.vocab_size as u32,
                            h,
                            self.lm_head_nvfp4_t_stride as u32,
                            stream,
                        )?
                    } else {
                        ops::w4a16_gemm(
                            gpu,
                            self.kernels.w4a16_gemm,
                            norm_candidates,
                            lm_head_nvfp4,
                            self.scratch.logits,
                            candidate_rows as u32,
                            self.vocab_size as u32,
                            h,
                            stream,
                        )?
                    }
                }
            }
        } else {
            ops::dense_gemm(
                gpu,
                self.kernels.dense_gemm,
                norm_candidates,
                &crate::weight_map::DenseWeight {
                    weight: self.lm_head_shared,
                },
                self.scratch.logits,
                candidate_rows as u32,
                self.vocab_size as u32,
                h,
                stream,
            )?;
        }

        // Optional full-stream dump after final norm (debug; before lm_head).
        if debug_dump {
            dump_bf16("final.norm_buf[noise0]", norm_noise, 10)?;
            // Sanity-check: dump first 10 BF16 values of target's lm_head_shared.
            // If this returns zeros or garbage, the BF16 lm_head was freed by
            // factory.rs's NVFP4 quantization step.
            dump_bf16("final.lm_head_shared[0..10]", self.lm_head_shared, 10)?;
        }

        // ── Step 5: argmax per candidate row → draft token ids ──
        for i in 0..candidate_rows {
            let logits_row = self.scratch.logits.offset(i * self.vocab_size * bf16);
            let token_slot = self.scratch.draft_tokens_dev.offset(i * 4);
            ops::argmax_bf16(
                gpu,
                self.kernels.argmax,
                logits_row,
                token_slot,
                self.vocab_size as u32,
                stream,
            )?;
        }
        if timing {
            gpu.synchronize(stream)?;
            tracing::info!(
                "DFLASH timing forward_block.head_argmax_us={} candidate_rows={} vocab={}",
                stage_t0.elapsed().as_micros(),
                candidate_rows,
                self.vocab_size
            );
            stage_t0 = std::time::Instant::now();
        }
        if debug_dump {
            dump_bf16("final.logits[noise0]", self.scratch.logits, 10)?;
        }

        // ── Step 6: D2H candidate_rows × 4 bytes ──
        let mut host_buf = vec![0u8; candidate_rows * 4];
        gpu.synchronize(stream)?;
        gpu.copy_d2h(self.scratch.draft_tokens_dev, &mut host_buf)?;
        if timing {
            tracing::info!(
                "DFLASH timing forward_block.d2h_us={} total_us={}",
                stage_t0.elapsed().as_micros(),
                total_t0.elapsed().as_micros()
            );
        }
        let drafts: Vec<u32> = host_buf
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // ATLAS_DFLASH_DEBUG_DUMP_FULL=1 (one-shot): log all γ drafts so
        // we can compare against the PyTorch reference run on the same
        // captured target_hidden. Static guard mirrors the input dump.
        static DRAFTS_DUMP_DONE: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !DRAFTS_DUMP_DONE.load(std::sync::atomic::Ordering::Relaxed)
            && std::env::var("ATLAS_DFLASH_DEBUG_DUMP_FULL")
                .ok()
                .as_deref()
                == Some("1")
        {
            tracing::info!(
                "DFLASH DUMP_FULL candidate drafts (γ={}, last_token={}, position={}, eff_ctx={}): {:?}",
                self.gamma,
                last_token,
                position,
                eff_ctx,
                drafts,
            );
            DRAFTS_DUMP_DONE.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let _ = g; // suppress unused
        Ok(drafts)
    }
}
