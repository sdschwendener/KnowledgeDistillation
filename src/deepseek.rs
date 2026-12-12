//! Floating-point DeepSeek-V3 and Kimi-K2 text checkpoints.
use crate::decoder::{Adapter, Projection, causal_mask};
use anyhow::{Result, ensure};
use candle_core::{D, Tensor};
use candle_nn::{Embedding, Linear, Module, RmsNorm, VarBuilder, ops};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
pub struct Config {
    pub quantization_config: Option<crate::fp8::Config>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub hidden_size: usize,
    intermediate_size: usize,
    moe_intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    q_lora_rank: Option<usize>,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    qk_nope_head_dim: usize,
    v_head_dim: usize,
    first_k_dense_replace: usize,
    moe_layer_freq: Option<usize>,
    n_routed_experts: usize,
    n_shared_experts: usize,
    num_experts_per_tok: usize,
    n_group: usize,
    topk_group: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
    hidden_act: String,
    rms_norm_eps: f64,
    scoring_func: Option<String>,
    topk_method: Option<String>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    attention_dropout: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    rope_theta: Option<f64>,
    rope_interleave: Option<bool>,
    rope_scaling: Option<Rope>,
    rope_parameters: Option<Rope>,
}

#[derive(Deserialize, Default)]
struct Rope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f64>,
    factor: Option<f64>,
    mscale: Option<f64>,
    mscale_all_dim: Option<f64>,
    attention_factor: Option<f64>,
    beta_fast: Option<f64>,
    beta_slow: Option<f64>,
    original_max_position_embeddings: Option<usize>,
    truncate: Option<bool>,
}

impl Config {
    fn validate(&self, context: usize) -> Result<()> {
        ensure!(
            self.hidden_size > 0
                && self.intermediate_size > 0
                && self.num_hidden_layers > 0
                && self.num_attention_heads > 0
                && self
                    .num_key_value_heads
                    .is_none_or(|n| n == self.num_attention_heads)
                && self.q_lora_rank != Some(0)
                && self.kv_lora_rank > 0
                && self.qk_nope_head_dim > 0
                && self.qk_rope_head_dim > 0
                && self.qk_rope_head_dim.is_multiple_of(2)
                && self.v_head_dim > 0
                && self.vocab_size >= 2
                && (1..=self.max_position_embeddings).contains(&context),
            "invalid MLA dimensions or context"
        );
        ensure!(
            self.n_group > 0
                && self.n_routed_experts.is_multiple_of(self.n_group)
                && self.n_routed_experts / self.n_group >= 2
                && (1..=self.n_group).contains(&self.topk_group)
                && (1..=self.topk_group * (self.n_routed_experts / self.n_group))
                    .contains(&self.num_experts_per_tok)
                && self.moe_intermediate_size > 0
                && self.n_shared_experts > 0
                && self.moe_layer_freq != Some(0),
            "invalid expert grouping, top-k or expert dimensions"
        );
        ensure!(
            self.hidden_act == "silu"
                && self.attention_dropout == 0.
                && self.scoring_func.as_deref().is_none_or(|s| s == "sigmoid")
                && self.topk_method.as_deref().is_none_or(|s| s == "noaux_tc"),
            "expected gated SiLU experts and grouped sigmoid routing"
        );
        ensure!(
            self.routed_scaling_factor.is_finite()
                && self.rms_norm_eps.is_finite()
                && self.rms_norm_eps > 0.,
            "invalid router scale or norm epsilon"
        );
        Ok(())
    }

    fn rotary(&self, context: usize, vb: &VarBuilder) -> Result<(Tensor, Tensor, f64)> {
        let defaults = Rope::default();
        let r = self
            .rope_parameters
            .as_ref()
            .or(self.rope_scaling.as_ref())
            .unwrap_or(&defaults);
        let theta = r.rope_theta.or(self.rope_theta).unwrap_or(10000.);
        let dim = self.qk_rope_head_dim;
        ensure!(theta.is_finite() && theta > 1., "invalid RoPE base");
        let mut freq: Vec<f64> = (0..dim)
            .step_by(2)
            .map(|i| theta.powf(-(i as f64) / dim as f64))
            .collect();
        let mut amplitude = 1.;
        let mut scale = ((dim + self.qk_nope_head_dim) as f64).sqrt().recip();
        match r.rope_type.as_deref().unwrap_or("default") {
            "default" => (),
            "yarn" => {
                let original = r.original_max_position_embeddings.unwrap_or(0);
                ensure!(original > 0, "missing YaRN original context");
                let factor = r
                    .factor
                    .unwrap_or(self.max_position_embeddings as f64 / original as f64);
                let fast = r.beta_fast.unwrap_or(32.);
                let slow = r.beta_slow.unwrap_or(1.);
                ensure!(
                    factor.is_finite() && factor >= 1. && fast > slow && slow > 0.,
                    "invalid YaRN scaling"
                );
                let mscale = |m: f64| 1. + 0.1 * m * factor.ln();
                let all = r.mscale_all_dim.unwrap_or(0.);
                let m = r.mscale.unwrap_or(0.);
                amplitude = r.attention_factor.unwrap_or_else(|| {
                    if m != 0. && all != 0. {
                        mscale(m) / mscale(all)
                    } else {
                        mscale(1.)
                    }
                });
                scale *= mscale(all).powi(2);
                let correction = |rotations: f64| {
                    dim as f64 * (original as f64 / (rotations * std::f64::consts::TAU)).ln()
                        / (2. * theta.ln())
                };
                let (mut low, mut high) = (correction(fast), correction(slow));
                if r.truncate.unwrap_or(true) {
                    low = low.floor();
                    high = high.ceil();
                }
                low = low.max(0.);
                high = high.min((dim - 1) as f64);
                let span = if high == low { 0.001 } else { high - low };
                for (i, f) in freq.iter_mut().enumerate() {
                    let blend = ((i as f64 - low) / span).clamp(0., 1.);
                    *f *= 1. - blend + blend / factor;
                }
            }
            kind => anyhow::bail!("unsupported MLA RoPE scaling {kind}"),
        }
        let inv = Tensor::from_vec(
            freq.into_iter().map(|v| v as f32).collect(),
            (1, dim / 2),
            vb.device(),
        )?;
        let phase = Tensor::arange(0f32, context as f32, vb.device())?
            .reshape((context, 1))?
            .matmul(&inv)?;
        Ok((
            phase.cos()?.affine(amplitude, 0.)?,
            phase.sin()?.affine(amplitude, 0.)?,
            scale,
        ))
    }
}

struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Mlp {
    fn new(width: usize, hidden: usize, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            gate: candle_nn::linear_no_bias(width, hidden, vb.pp("gate_proj"))?,
            up: candle_nn::linear_no_bias(width, hidden, vb.pp("up_proj"))?,
            down: candle_nn::linear_no_bias(hidden, width, vb.pp("down_proj"))?,
        })
    }
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.down
            .forward(&(ops::silu(&self.gate.forward(x)?)? * self.up.forward(x)?)?)
    }
}

enum Experts {
    Split(Vec<Mlp>),
    Packed {
        gate_up: Tensor,
        down: Tensor,
        hidden: usize,
    },
}
impl Experts {
    fn forward(&self, expert: usize, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::Split(experts) => experts[expert].forward(x),
            Self::Packed {
                gate_up,
                down,
                hidden,
            } => {
                let both = x.matmul(&gate_up.get(expert)?.t()?)?;
                (ops::silu(&both.narrow(1, 0, *hidden)?)? * both.narrow(1, *hidden, *hidden)?)?
                    .matmul(&down.get(expert)?.t()?)
            }
        }
    }
}

struct Moe {
    gate: Linear,
    bias: Tensor,
    experts: Experts,
    shared: Mlp,
    n: usize,
    groups: usize,
    selected_groups: usize,
    k: usize,
    normalize: bool,
    scale: f64,
}
impl Moe {
    fn new(c: &Config, vb: VarBuilder, packed: bool) -> Result<Self> {
        let ex = vb.pp("experts");
        let (n, w, h) = (c.n_routed_experts, c.hidden_size, c.moe_intermediate_size);
        let experts = if packed {
            Experts::Packed {
                gate_up: ex.get((n, 2 * h, w), "gate_up_proj")?,
                down: ex.get((n, w, h), "down_proj")?,
                hidden: h,
            }
        } else {
            Experts::Split(
                (0..n)
                    .map(|i| Mlp::new(w, h, ex.pp(i)))
                    .collect::<candle_core::Result<_>>()?,
            )
        };
        Ok(Self {
            gate: candle_nn::linear_no_bias(w, n, vb.pp("gate"))?,
            bias: vb.pp("gate").get(n, "e_score_correction_bias")?.detach(),
            experts,
            shared: Mlp::new(w, h * c.n_shared_experts, vb.pp("shared_experts"))?,
            n,
            groups: c.n_group,
            selected_groups: c.topk_group,
            k: c.num_experts_per_tok,
            normalize: c.norm_topk_prob,
            scale: c.routed_scaling_factor,
        })
    }
    fn select(&self, scores: &[f32]) -> Vec<u32> {
        let size = self.n / self.groups;
        let mut ranked: Vec<_> = scores
            .chunks_exact(size)
            .enumerate()
            .map(|(group, row)| {
                let mut best = [f32::NEG_INFINITY; 2];
                for &v in row {
                    if v > best[0] {
                        best = [v, best[0]];
                    } else if v > best[1] {
                        best[1] = v;
                    }
                }
                (group, best[0] + best[1])
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut candidates: Vec<_> = ranked[..self.selected_groups]
            .iter()
            .flat_map(|&(group, _)| group * size..(group + 1) * size)
            .collect();
        candidates.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        candidates[..self.k].iter().map(|&id| id as u32).collect()
    }
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let scores = ops::sigmoid(&self.gate.forward(x)?)?;
        // Correction bias only affects the discrete choice. Gather mixture weights
        // from the original sigmoid scores so the router receives the right gradient.
        let corrected = scores
            .detach()
            .broadcast_add(&self.bias)?
            .to_vec2::<f32>()?;
        let len = x.dim(0)?;
        let mut by_expert = vec![Vec::new(); self.n];
        let mut ids = Vec::with_capacity(len * self.k);
        for (token, row) in corrected.iter().enumerate() {
            for (slot, expert) in self.select(row).into_iter().enumerate() {
                ids.push(expert);
                by_expert[expert as usize].push((token as u32, (token * self.k + slot) as u32));
            }
        }
        let ids = Tensor::from_vec(ids, (len, self.k), x.device())?;
        let mut weights = scores.gather(&ids, 1)?;
        if self.normalize {
            weights = weights.broadcast_div(&(weights.sum_keepdim(1)? + 1e-20)?)?;
        }
        let weights = weights.affine(self.scale, 0.)?.flatten_all()?;
        let mut out = self.shared.forward(x)?;
        for (expert, assignments) in by_expert.into_iter().enumerate() {
            if assignments.is_empty() {
                continue;
            }
            let (tokens, slots): (Vec<_>, Vec<_>) = assignments.into_iter().unzip();
            let tokens = Tensor::new(tokens.as_slice(), x.device())?;
            let slots = Tensor::new(slots.as_slice(), x.device())?;
            let result = self.experts.forward(expert, &x.index_select(&tokens, 0)?)?;
            let weighted = result.broadcast_mul(&weights.index_select(&slots, 0)?.unsqueeze(1)?)?;
            out = out.index_add(&tokens, &weighted, 0)?;
        }
        Ok(out)
    }
}

enum FeedForward {
    Dense(Mlp),
    Sparse(Box<Moe>),
}
struct Block {
    pre: RmsNorm,
    post: RmsNorm,
    query_a: Option<(Linear, RmsNorm)>,
    query: Projection,
    kv_a: Linear,
    kv_norm: RmsNorm,
    kv_b: Projection,
    out: Linear,
    mlp: FeedForward,
}
pub struct Decoder {
    embed: Embedding,
    blocks: Vec<Block>,
    norm: RmsNorm,
    head: Linear,
    cos: Tensor,
    sin: Tensor,
    scale: f64,
    heads: usize,
    nope: usize,
    rot: usize,
    value: usize,
    kv_rank: usize,
    interleave: bool,
}

impl Decoder {
    pub fn new(
        c: &Config,
        base: VarBuilder,
        adapter: Adapter<'_>,
        context: usize,
        weights: &HashMap<String, Tensor>,
    ) -> Result<Self> {
        c.validate(context)?;
        let (cos, sin, scale) = c.rotary(context, &base)?;
        let model = base.pp("model");
        let w = c.hidden_size;
        let embed = candle_nn::embedding(c.vocab_size, w, model.pp("embed_tokens"))?;
        let head = if c.tie_word_embeddings {
            Linear::new(embed.embeddings().clone(), None)
        } else {
            candle_nn::linear_no_bias(w, c.vocab_size, base.pp("lm_head"))?
        };
        let mut blocks = Vec::new();
        for i in 0..c.num_hidden_layers {
            let layer = model.pp("layers").pp(i);
            let att = layer.pp("self_attn");
            let mlp = layer.pp("mlp");
            let at = |name: &str| {
                adapter
                    .as_ref()
                    .map(|(vb, r, a)| (vb.pp(i).pp(name), *r, *a))
            };
            let qname = if c.q_lora_rank.is_some() {
                "q_b_proj"
            } else {
                "q_proj"
            };
            let query_a = c
                .q_lora_rank
                .map(|r| -> candle_core::Result<_> {
                    Ok((
                        candle_nn::linear_b(w, r, c.attention_bias, att.pp("q_a_proj"))?,
                        candle_nn::rms_norm(r, 1e-6, att.pp("q_a_layernorm"))?,
                    ))
                })
                .transpose()?;
            let mlp = if i >= c.first_k_dense_replace
                && i.is_multiple_of(c.moe_layer_freq.unwrap_or(1))
            {
                let packed =
                    weights.contains_key(&format!("model.layers.{i}.mlp.experts.gate_up_proj"));
                FeedForward::Sparse(Box::new(Moe::new(c, mlp, packed)?))
            } else {
                FeedForward::Dense(Mlp::new(w, c.intermediate_size, mlp)?)
            };
            blocks.push(Block {
                query_a,
                query: Projection::new(
                    c.q_lora_rank.unwrap_or(w),
                    c.num_attention_heads * (c.qk_nope_head_dim + c.qk_rope_head_dim),
                    att.pp(qname),
                    at(qname),
                    false,
                )?,
                kv_a: candle_nn::linear_b(
                    w,
                    c.kv_lora_rank + c.qk_rope_head_dim,
                    c.attention_bias,
                    att.pp("kv_a_proj_with_mqa"),
                )?,
                kv_norm: candle_nn::rms_norm(c.kv_lora_rank, 1e-6, att.pp("kv_a_layernorm"))?,
                kv_b: Projection::new(
                    c.kv_lora_rank,
                    c.num_attention_heads * (c.qk_nope_head_dim + c.v_head_dim),
                    att.pp("kv_b_proj"),
                    at("kv_b_proj"),
                    false,
                )?,
                out: candle_nn::linear_b(
                    c.num_attention_heads * c.v_head_dim,
                    w,
                    c.attention_bias,
                    att.pp("o_proj"),
                )?,
                pre: candle_nn::rms_norm(w, c.rms_norm_eps, layer.pp("input_layernorm"))?,
                post: candle_nn::rms_norm(w, c.rms_norm_eps, layer.pp("post_attention_layernorm"))?,
                mlp,
            });
        }
        Ok(Self {
            embed,
            blocks,
            norm: candle_nn::rms_norm(w, c.rms_norm_eps, model.pp("norm"))?,
            head,
            cos,
            sin,
            scale,
            heads: c.num_attention_heads,
            nope: c.qk_nope_head_dim,
            rot: c.qk_rope_head_dim,
            value: c.v_head_dim,
            kv_rank: c.kv_lora_rank,
            interleave: c.rope_interleave.unwrap_or(true),
        })
    }
    fn rotate(&self, input: Tensor) -> candle_core::Result<Tensor> {
        let (heads, len, dim) = input.dims3()?;
        let x = if self.interleave {
            input
                .reshape((heads, len, dim / 2, 2))?
                .transpose(2, 3)?
                .reshape((heads, len, dim))?
        } else {
            input
        };
        candle_nn::rotary_emb::rope_slow(&x.unsqueeze(0)?, &self.cos, &self.sin)?.squeeze(0)
    }
    pub fn forward(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
        let len = ids.dim(0)?;
        let mask = causal_mask(len, None, ids.device())?;
        let mut x = self.embed.forward(ids)?;
        for b in &self.blocks {
            let input = b.pre.forward_diff(&x)?;
            let q = match &b.query_a {
                Some((a, norm)) => b.query.forward(&norm.forward_diff(&a.forward(&input)?)?)?,
                None => b.query.forward(&input)?,
            };
            let q = q
                .reshape((len, self.heads, self.nope + self.rot))?
                .transpose(0, 1)?;
            let q = Tensor::cat(
                &[
                    q.narrow(2, 0, self.nope)?,
                    self.rotate(q.narrow(2, self.nope, self.rot)?)?,
                ],
                2,
            )?;
            let compressed = b.kv_a.forward(&input)?;
            let kv = b
                .kv_b
                .forward(
                    &b.kv_norm
                        .forward_diff(&compressed.narrow(1, 0, self.kv_rank)?)?,
                )?
                .reshape((len, self.heads, self.nope + self.value))?
                .transpose(0, 1)?;
            let k_rot = self
                .rotate(compressed.narrow(1, self.kv_rank, self.rot)?.unsqueeze(0)?)?
                .broadcast_as((self.heads, len, self.rot))?;
            let k = Tensor::cat(&[kv.narrow(2, 0, self.nope)?, k_rot], 2)?;
            let scores = q
                .matmul(&k.t()?)?
                .affine(self.scale, 0.)?
                .broadcast_add(&mask)?;
            let attended = ops::softmax(&scores, D::Minus1)?
                .matmul(&kv.narrow(2, self.nope, self.value)?.contiguous()?)?
                .transpose(0, 1)?
                .reshape((len, self.heads * self.value))?;
            x = (x + b.out.forward(&attended)?)?;
            let input = b.post.forward_diff(&x)?;
            let ff = match &b.mlp {
                FeedForward::Dense(m) => m.forward(&input)?,
                FeedForward::Sparse(m) => m.forward(&input)?,
            };
            x = (x + ff)?;
        }
        self.head.forward(&self.norm.forward_diff(&x)?)
    }
    pub fn merge(&self, weights: &mut HashMap<String, Tensor>) -> Result<()> {
        for (i, b) in self.blocks.iter().enumerate() {
            let q = if b.query_a.is_some() {
                "q_b_proj"
            } else {
                "q_proj"
            };
            for (name, proj) in [(q, &b.query), ("kv_b_proj", &b.kv_b)] {
                let name = format!("model.layers.{i}.self_attn.{name}.weight");
                let original = weights
                    .get(&name)
                    .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
                weights.insert(name, proj.merge_into(original)?.detach());
            }
        }
        Ok(())
    }
}
