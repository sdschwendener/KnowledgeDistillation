//! Qwen3.5 text backbone. Each example starts with empty attention and recurrent state.
use crate::decoder::{Adapter, Projection, causal_mask};
use crate::vision;
use anyhow::{Result, ensure};
use candle_core::{D, DType, Tensor};
use candle_nn::{Embedding, Init, Linear, Module, RmsNorm, VarBuilder, ops};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Layer {
    LinearAttention,
    FullAttention,
}

#[derive(Deserialize)]
struct Rope {
    mrope_section: Option<[usize; 3]>,
    #[serde(default = "default_rope_type", alias = "type")]
    rope_type: String,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
}

fn default_rope_type() -> String {
    "default".into()
}

#[derive(Deserialize)]
pub(crate) struct Config {
    #[serde(skip)]
    pub vision: Option<vision::Config>,
    #[serde(skip)]
    pub image_token_id: Option<u32>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f64,
    hidden_act: String,
    #[serde(default)]
    pub(crate) tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    attention_dropout: f64,
    rope_parameters: Option<Rope>,
    rope_scaling: Option<Rope>,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    full_attention_interval: Option<usize>,
    layer_types: Option<Vec<Layer>>,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
}

impl Config {
    fn layers(&self) -> Result<Vec<Layer>> {
        if let Some(layers) = &self.layer_types {
            ensure!(
                layers.len() == self.num_hidden_layers,
                "layer_types length must match num_hidden_layers"
            );
            return Ok(layers.clone());
        }
        let interval = self.full_attention_interval.unwrap_or(4);
        ensure!(interval > 0, "full_attention_interval must be positive");
        Ok((1..=self.num_hidden_layers)
            .map(|index| {
                if index.is_multiple_of(interval) {
                    Layer::FullAttention
                } else {
                    Layer::LinearAttention
                }
            })
            .collect())
    }

    fn rotary(&self, base: &VarBuilder, context: usize) -> Result<(Tensor, Tensor)> {
        let rope = self.rope_parameters.as_ref().or(self.rope_scaling.as_ref());
        ensure!(
            rope.is_none_or(|r| r.rope_type == "default"),
            "Qwen3.5 text requires default RoPE"
        );
        let theta = rope
            .and_then(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(10_000.);
        let fraction = rope
            .and_then(|r| r.partial_rotary_factor)
            .or(self.partial_rotary_factor)
            .unwrap_or(0.25);
        ensure!(
            theta.is_finite() && theta > 0. && fraction > 0. && fraction <= 1.,
            "invalid Qwen3.5 RoPE parameters"
        );
        let width = (self.head_dim as f64 * fraction) as usize;
        ensure!(
            width > 0 && width.is_multiple_of(2),
            "Qwen3.5 rotary width must be positive and even"
        );
        let inverse: Vec<_> = (0..width)
            .step_by(2)
            .map(|index| (theta as f32).powf(-(index as f32 / width as f32)))
            .collect();
        // The temporal, height and width position IDs are equal for unpadded text.
        let device = base.device();
        let positions = Tensor::arange(0f32, context as f32, device)?.reshape((context, 1))?;
        let inverse = Tensor::from_vec(inverse, (1, width / 2), device)?;
        let phase = positions.matmul(&inverse)?;
        Ok((
            phase.cos()?.to_dtype(base.dtype)?,
            phase.sin()?.to_dtype(base.dtype)?,
        ))
    }
}

struct OffsetNorm {
    weight: Tensor,
    eps: f64,
}

impl OffsetNorm {
    fn new(size: usize, eps: f64, vb: VarBuilder) -> candle_core::Result<Self> {
        Ok(Self {
            weight: vb.get_with_hints(size, "weight", Init::Const(0.))?,
            eps,
        })
    }

    fn forward(&self, input: &Tensor) -> candle_core::Result<Tensor> {
        let weight = (self.weight.to_dtype(DType::F32)? + 1.)?;
        RmsNorm::new(weight, self.eps)
            .forward_diff(&input.to_dtype(DType::F32)?)?
            .to_dtype(input.dtype())
    }
}

/// Expand grouped heads in head-major layout (heads, tokens, head width).
fn repeat_heads(input: &Tensor, repeats: usize) -> candle_core::Result<Tensor> {
    if repeats == 1 {
        return Ok(input.clone());
    }
    let (heads, tokens, width) = input.dims3()?;
    input
        .unsqueeze(1)?
        .broadcast_as((heads, repeats, tokens, width))?
        .contiguous()?
        .reshape((heads * repeats, tokens, width))
}

fn apply_rope(input: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
    let rotary = cos.dim(1)? * 2;
    let rotated = candle_nn::rotary_emb::rope_slow(
        &input.narrow(D::Minus1, 0, rotary)?.unsqueeze(0)?,
        cos,
        sin,
    )?
    .squeeze(0)?;
    let tail = input.dim(D::Minus1)? - rotary;
    if tail == 0 {
        Ok(rotated)
    } else {
        Tensor::cat(
            &[rotated, input.narrow(D::Minus1, rotary, tail)?],
            D::Minus1,
        )
    }
}

struct FullAttention {
    q: Projection,
    k: Linear,
    v: Projection,
    out: Linear,
    q_norm: OffsetNorm,
    k_norm: OffsetNorm,
    heads: usize,
    kv_heads: usize,
    width: usize,
}

impl FullAttention {
    fn new(config: &Config, vb: VarBuilder, adapter: Adapter<'_>) -> candle_core::Result<Self> {
        let dim = config.hidden_size;
        let width = config.head_dim;
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads;
        let bias = config.attention_bias;
        Ok(Self {
            q: Projection::new(
                dim,
                heads * width * 2,
                vb.pp("q_proj"),
                at(&adapter, "q_proj"),
                bias,
            )?,
            k: candle_nn::linear_b(dim, kv_heads * width, bias, vb.pp("k_proj"))?,
            v: Projection::new(
                dim,
                kv_heads * width,
                vb.pp("v_proj"),
                at(&adapter, "v_proj"),
                bias,
            )?,
            out: candle_nn::linear_b(heads * width, dim, bias, vb.pp("o_proj"))?,
            q_norm: OffsetNorm::new(width, config.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: OffsetNorm::new(width, config.rms_norm_eps, vb.pp("k_norm"))?,
            heads,
            kv_heads,
            width,
        })
    }

    fn forward(
        &self,
        input: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let length = input.dim(0)?;
        let queries_and_gates =
            self.q
                .forward(input)?
                .reshape((length, self.heads, 2 * self.width))?;
        // The two halves are interleaved per head in the projection.
        let queries = self
            .q_norm
            .forward(&queries_and_gates.narrow(2, 0, self.width)?)?
            .transpose(0, 1)?;
        let gates = queries_and_gates
            .narrow(2, self.width, self.width)?
            .reshape((length, self.heads * self.width))?;
        let keys = self
            .k
            .forward(input)?
            .reshape((length, self.kv_heads, self.width))?;
        let keys = self.k_norm.forward(&keys)?.transpose(0, 1)?;
        let values = self
            .v
            .forward(input)?
            .reshape((length, self.kv_heads, self.width))?
            .transpose(0, 1)?;
        let groups = self.heads / self.kv_heads;
        let queries = apply_rope(&queries, cos, sin)?.contiguous()?;
        let keys = repeat_heads(&apply_rope(&keys, cos, sin)?, groups)?.contiguous()?;
        let values = repeat_heads(&values, groups)?.contiguous()?;
        let scores = queries
            .matmul(&keys.t()?)?
            .affine((self.width as f64).sqrt().recip(), 0.)?;
        let scores = scores.to_dtype(DType::F32)?.broadcast_add(mask)?;
        let attention = ops::softmax(&scores, D::Minus1)?.to_dtype(input.dtype())?;
        let output = attention
            .matmul(&values)?
            .transpose(0, 1)?
            .reshape((length, self.heads * self.width))?;
        self.out.forward(&(output * ops::sigmoid(&gates)?)?)
    }
}

struct DeltaNet {
    qkv: Projection,
    z: Linear,
    beta: Linear,
    decay: Linear,
    convolution: Tensor,
    dt_bias: Tensor,
    a_log: Tensor,
    weight: Tensor,
    eps: f64,
    out: Linear,
    key_heads: usize,
    value_heads: usize,
    key_width: usize,
    value_width: usize,
}

impl DeltaNet {
    fn new(config: &Config, vb: VarBuilder, adapter: Adapter<'_>) -> candle_core::Result<Self> {
        let dim = config.hidden_size;
        let key_heads = config.linear_num_key_heads;
        let value_heads = config.linear_num_value_heads;
        let key_width = config.linear_key_head_dim;
        let value_width = config.linear_value_head_dim;
        let value_size = value_heads * value_width;
        let channels = 2 * key_heads * key_width + value_size;
        Ok(Self {
            qkv: Projection::new(
                dim,
                channels,
                vb.pp("in_proj_qkv"),
                at(&adapter, "in_proj_qkv"),
                false,
            )?,
            z: candle_nn::linear_no_bias(dim, value_size, vb.pp("in_proj_z"))?,
            beta: candle_nn::linear_no_bias(dim, value_heads, vb.pp("in_proj_b"))?,
            decay: candle_nn::linear_no_bias(dim, value_heads, vb.pp("in_proj_a"))?,
            convolution: vb
                .pp("conv1d")
                .get_with_hints(
                    (channels, 1, config.linear_conv_kernel_dim),
                    "weight",
                    candle_nn::init::DEFAULT_KAIMING_NORMAL,
                )?
                .squeeze(1)?,
            dt_bias: vb.get_with_hints(value_heads, "dt_bias", Init::Const(1.))?,
            a_log: vb.get_with_hints(value_heads, "A_log", Init::Const(0.))?,
            weight: vb
                .pp("norm")
                .get_with_hints(value_width, "weight", Init::Const(1.))?,
            eps: config.rms_norm_eps,
            out: candle_nn::linear_no_bias(value_size, dim, vb.pp("out_proj"))?,
            key_heads,
            value_heads,
            key_width,
            value_width,
        })
    }

    fn forward(&self, input: &Tensor) -> candle_core::Result<Tensor> {
        let length = input.dim(0)?;
        let key_size = self.key_heads * self.key_width;
        let value_size = self.value_heads * self.value_width;
        let kernel_size = self.convolution.dim(1)?;
        let qkv = self.qkv.forward(input)?.to_dtype(DType::F32)?;
        let padded = qkv.pad_with_zeros(0, kernel_size - 1, 0)?;
        let kernel = self.convolution.to_dtype(DType::F32)?;
        // Depthwise cross-correlation with left padding. Candle's grouped conv issues
        // one convolution per channel, which is prohibitive for these projections.
        let mut conv = padded
            .narrow(0, 0, length)?
            .broadcast_mul(&kernel.narrow(1, 0, 1)?.t()?)?;
        for offset in 1..kernel_size {
            conv = (conv
                + padded
                    .narrow(0, offset, length)?
                    .broadcast_mul(&kernel.narrow(1, offset, 1)?.t()?)?)?;
        }
        let mixed = ops::silu(&conv.to_dtype(input.dtype())?)?;
        let head_major = |x: Tensor, heads, width| {
            x.reshape((length, heads, width))?
                .transpose(0, 1)?
                .contiguous()
        };
        let groups = self.value_heads / self.key_heads;
        let query = head_major(
            mixed.narrow(1, 0, key_size)?,
            self.key_heads,
            self.key_width,
        )?;
        let key = head_major(
            mixed.narrow(1, key_size, key_size)?,
            self.key_heads,
            self.key_width,
        )?;
        let value = head_major(
            mixed.narrow(1, 2 * key_size, value_size)?,
            self.value_heads,
            self.value_width,
        )?;
        let query = repeat_heads(&l2norm(&query)?, groups)?
            .affine((self.key_width as f64).sqrt().recip(), 0.)?;
        let key = repeat_heads(&l2norm(&key)?, groups)?;
        let beta = ops::sigmoid(&self.beta.forward(input)?)?
            .to_dtype(DType::F32)?
            .t()?
            .contiguous()?;
        let decay = self
            .decay
            .forward(input)?
            .to_dtype(DType::F32)?
            .broadcast_add(&self.dt_bias.to_dtype(DType::F32)?)?;
        // Stable softplus, including for half-precision projection outputs.
        let softplus = softplus(&decay)?;
        let decay = softplus
            .broadcast_mul(&self.a_log.to_dtype(DType::F32)?.exp()?.neg()?)?
            .t()?
            .contiguous()?;
        let state = gated_delta(&query, &key, &value.to_dtype(DType::F32)?, &decay, &beta)?;
        let hidden = state.to_dtype(input.dtype())?.transpose(0, 1)?;
        let normalized = RmsNorm::new(
            Tensor::ones(self.value_width, DType::F32, input.device())?,
            self.eps,
        )
        .forward_diff(&hidden.to_dtype(DType::F32)?)?
        .to_dtype(input.dtype())?;
        let normalized = normalized.broadcast_mul(&self.weight)?;
        let gate = self
            .z
            .forward(input)?
            .reshape((length, self.value_heads, self.value_width))?;
        let gated = (normalized.to_dtype(DType::F32)? * ops::silu(&gate.to_dtype(DType::F32)?)?)?;
        self.out.forward(
            &gated
                .to_dtype(input.dtype())?
                .reshape((length, value_size))?,
        )
    }
}

fn softplus(input: &Tensor) -> candle_core::Result<Tensor> {
    let central = (input.clamp(-15., 20.)?.exp()? + 1.)?.log()?;
    let negative_tail = input.clamp(f32::NEG_INFINITY, -15.)?.exp()?;
    let small = input.lt(-15.)?.where_cond(&negative_tail, &central)?;
    input.gt(20.)?.where_cond(input, &small)
}

fn l2norm(input: &Tensor) -> candle_core::Result<Tensor> {
    let f32_input = input.to_dtype(DType::F32)?;
    let divisor = (f32_input.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
    f32_input
        .broadcast_div(&divisor)?
        .to_dtype(input.dtype())?
        .to_dtype(DType::F32)
}

/// Equivalent to the token-by-token delta recurrence. Chunking stores one large
/// recurrent state per chunk rather than one per token in the backward graph.
fn gated_delta(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
) -> candle_core::Result<Tensor> {
    const CHUNK: usize = 32;
    let (heads, length, key_width) = k.dims3()?;
    let device = k.device();
    let mut state = Tensor::zeros((heads, key_width, v.dim(2)?), DType::F32, device)?;
    let mut chunks = Vec::with_capacity(length.div_ceil(CHUNK));
    for offset in (0..length).step_by(CHUNK) {
        let count = CHUNK.min(length - offset);
        let q_i = q.narrow(1, offset, count)?.contiguous()?;
        let k_i = k.narrow(1, offset, count)?.contiguous()?;
        let v_i = v.narrow(1, offset, count)?.contiguous()?;
        let beta_i = beta.narrow(1, offset, count)?.unsqueeze(2)?;
        let g_i = g
            .narrow(1, offset, count)?
            .contiguous()?
            .cumsum(1)?
            .unsqueeze(2)?;
        let lower = Tensor::tril2(count, DType::U8, device)?.broadcast_as((heads, count, count))?;
        let difference = g_i.broadcast_sub(&g_i.t()?)?;
        // Mask before exponentiating. Differences above the diagonal can overflow.
        let decay = lower
            .where_cond(&difference, &difference.zeros_like()?)?
            .exp()?
            .mul(&lower.to_dtype(DType::F32)?)?;
        let identity =
            Tensor::eye(count, DType::F32, device)?.broadcast_as((heads, count, count))?;
        let strict_decay = (decay.clone() - &identity)?;
        let k_beta = k_i.broadcast_mul(&beta_i)?;
        let v_beta = v_i.broadcast_mul(&beta_i)?;
        let mut power = (k_beta.matmul(&k_i.t()?)? * strict_decay)?.neg()?;
        let mut inverse = (&identity + &power)?;
        // A is strictly lower triangular; (I-A)^-1 is the finite sum of its powers.
        let mut covered = 2;
        while covered < count {
            power = power.matmul(&power)?;
            inverse = (&inverse + power.matmul(&inverse)?)?;
            covered *= 2;
        }
        let cumulative_decay = g_i.exp()?;
        let residual = (inverse.matmul(&v_beta)?
            - inverse
                .matmul(&k_beta.broadcast_mul(&cumulative_decay)?)?
                .matmul(&state)?)?;
        let local = (q_i.matmul(&k_i.t()?)? * decay)?.matmul(&residual)?;
        chunks.push((q_i.broadcast_mul(&cumulative_decay)?.matmul(&state)? + local)?);
        if offset + count < length {
            let final_g = g_i.narrow(1, count - 1, 1)?;
            let keys_at_end = k_i.broadcast_mul(&final_g.broadcast_sub(&g_i)?.exp()?)?;
            state =
                (state.broadcast_mul(&final_g.exp()?)? + keys_at_end.t()?.matmul(&residual)?)?;
        }
    }
    Tensor::cat(&chunks, 1)
}

fn at<'a>(adapter: &Adapter<'a>, name: impl ToString) -> Adapter<'a> {
    adapter
        .as_ref()
        .map(|(vb, rank, alpha)| (vb.pp(name), *rank, *alpha))
}

enum Mixer {
    Delta(DeltaNet),
    Full(FullAttention),
}

struct Block {
    pre: OffsetNorm,
    post: OffsetNorm,
    mixer: Mixer,
    gate: Linear,
    up: Linear,
    down: Linear,
}

pub(crate) struct Decoder {
    vision: Option<vision::Encoder>,
    sections: [usize; 3],
    tokens: Embedding,
    blocks: Vec<Block>,
    norm: OffsetNorm,
    head: Linear,
    cos: Tensor,
    sin: Tensor,
    prefix: &'static str,
}

impl Decoder {
    pub(crate) fn new(
        config: &Config,
        prefix: &'static str,
        with_images: bool,
        base: VarBuilder,
        adapter: Adapter<'_>,
        context: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=config.max_position_embeddings).contains(&context),
            "context exceeds checkpoint limit"
        );
        ensure!(
            config.hidden_act == "silu" && config.attention_dropout == 0.,
            "Qwen3.5 requires SiLU and zero attention dropout"
        );
        ensure!(
            config.hidden_size > 0
                && config.intermediate_size > 0
                && config.num_hidden_layers > 0
                && config.vocab_size >= 2
                && config.head_dim > 0
                && config.num_key_value_heads > 0
                && config.num_attention_heads > 0
                && config
                    .num_attention_heads
                    .is_multiple_of(config.num_key_value_heads)
                && config.linear_num_key_heads > 0
                && config.linear_num_value_heads > 0
                && config
                    .linear_num_value_heads
                    .is_multiple_of(config.linear_num_key_heads)
                && config.linear_key_head_dim > 0
                && config.linear_value_head_dim > 0
                && config.linear_conv_kernel_dim > 0
                && config.rms_norm_eps.is_finite()
                && config.rms_norm_eps > 0.,
            "invalid Qwen3.5 decoder dimensions or epsilon"
        );
        let model = base.pp(prefix);
        let width = config.hidden_size;
        let hidden = config.intermediate_size;
        let tokens = candle_nn::embedding(config.vocab_size, width, model.pp("embed_tokens"))?;
        let head = if config.tie_word_embeddings {
            Linear::new(tokens.embeddings().clone(), None)
        } else {
            candle_nn::linear_no_bias(width, config.vocab_size, base.pp("lm_head"))?
        };
        let norm = |vb| OffsetNorm::new(width, config.rms_norm_eps, vb);
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for (index, layer_type) in config.layers()?.into_iter().enumerate() {
            let layer = model.pp("layers").pp(index);
            let adapter = at(&adapter, index);
            let mixer = match layer_type {
                Layer::FullAttention => {
                    Mixer::Full(FullAttention::new(config, layer.pp("self_attn"), adapter)?)
                }
                Layer::LinearAttention => {
                    Mixer::Delta(DeltaNet::new(config, layer.pp("linear_attn"), adapter)?)
                }
            };
            let mlp = layer.pp("mlp");
            blocks.push(Block {
                pre: norm(layer.pp("input_layernorm"))?,
                post: norm(layer.pp("post_attention_layernorm"))?,
                mixer,
                gate: candle_nn::linear_no_bias(width, hidden, mlp.pp("gate_proj"))?,
                up: candle_nn::linear_no_bias(width, hidden, mlp.pp("up_proj"))?,
                down: candle_nn::linear_no_bias(hidden, width, mlp.pp("down_proj"))?,
            });
        }
        let (cos, sin) = config.rotary(&base, context)?;
        let vision = if with_images {
            Some(vision::Encoder::new(
                config.vision.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("image inputs require a wrapped Qwen3.5 vision checkpoint")
                })?,
                width,
                base.pp("model.visual"),
            )?)
        } else {
            None
        };
        Ok(Self {
            vision,
            sections: config
                .rope_parameters
                .as_ref()
                .or(config.rope_scaling.as_ref())
                .and_then(|r| r.mrope_section)
                .unwrap_or([11, 11, 10]),
            tokens,
            blocks,
            norm: norm(model.pp("norm"))?,
            head,
            prefix,
            cos,
            sin,
        })
    }

    pub(crate) fn forward(
        &self,
        ids: &Tensor,
        image: Option<&vision::Input>,
    ) -> candle_core::Result<Tensor> {
        let length = ids.dim(0)?;
        let mask = causal_mask(length, None, ids.device())?;
        let mut hidden = self.tokens.forward(ids)?;
        let (cos, sin) = if let Some(input) = image {
            let encoder = self
                .vision
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("missing vision encoder".into()))?;
            let mut pieces = Vec::new();
            let mut end = 0;
            for span in &input.spans {
                if span.start > end {
                    pieces.push(hidden.narrow(0, end, span.start - end)?);
                }
                let encoded = encoder.forward(span)?;
                end = span.start + encoded.dim(0)?;
                pieces.push(encoded);
            }
            if end < length {
                pieces.push(hidden.narrow(0, end, length - end)?);
            }
            hidden = Tensor::cat(&pieces, 0)?;
            (
                input.rotary(&self.cos, self.sections)?,
                input.rotary(&self.sin, self.sections)?,
            )
        } else {
            (
                self.cos.narrow(0, 0, length)?,
                self.sin.narrow(0, 0, length)?,
            )
        };
        for layer in &self.blocks {
            let normalized = layer.pre.forward(&hidden)?;
            let mixed = match &layer.mixer {
                Mixer::Full(mixer) => mixer.forward(&normalized, &cos, &sin, &mask)?,
                Mixer::Delta(mixer) => mixer.forward(&normalized)?,
            };
            hidden = (hidden + mixed)?;
            let normalized = layer.post.forward(&hidden)?;
            let gated =
                (ops::silu(&layer.gate.forward(&normalized)?)? * layer.up.forward(&normalized)?)?;
            hidden = (hidden + layer.down.forward(&gated)?)?;
        }
        self.head
            .forward(&self.norm.forward(&hidden)?)?
            .to_dtype(DType::F32)
    }

    pub(crate) fn merge_adapters(&self, weights: &mut HashMap<String, Tensor>) -> Result<()> {
        for (index, block) in self.blocks.iter().enumerate() {
            let projections: &[(&str, &Projection)] = match &block.mixer {
                Mixer::Full(attn) => {
                    &[("self_attn.q_proj", &attn.q), ("self_attn.v_proj", &attn.v)]
                }
                Mixer::Delta(attn) => &[("linear_attn.in_proj_qkv", &attn.qkv)],
            };
            for (name, projection) in projections {
                let key = format!("{}.layers.{index}.{name}.weight", self.prefix);
                let original = weights
                    .get(&key)
                    .ok_or_else(|| anyhow::anyhow!("missing tensor {key}"))?;
                let merged = projection.merge_into(original)?.detach();
                weights.insert(key, merged);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};

    #[test]
    fn chunked_delta_matches_token_recurrence_and_its_gradients() -> Result<()> {
        let device = Device::Cpu;
        let length = 35;
        let q = Var::rand_f64(-0.25, 0.25, (2, length, 4), DType::F32, &device)?;
        let k = Var::rand_f64(-0.25, 0.25, (2, length, 4), DType::F32, &device)?;
        let v = Var::rand_f64(-0.25, 0.25, (2, length, 6), DType::F32, &device)?;
        let g = Var::rand_f64(-0.35, -0.05, (2, length), DType::F32, &device)?;
        let beta = Var::rand_f64(0.2, 0.8, (2, length), DType::F32, &device)?;
        let chunked = gated_delta(&q, &k, &v, &g, &beta)?;
        let mut state = Tensor::zeros((2, 4, 6), DType::F32, &device)?;
        let mut outputs = Vec::new();
        for position in 0..length {
            let q_t = q.narrow(1, position, 1)?.contiguous()?;
            let k_t = k.narrow(1, position, 1)?.contiguous()?;
            let v_t = v.narrow(1, position, 1)?.contiguous()?;
            let decay = g.narrow(1, position, 1)?.unsqueeze(2)?.exp()?;
            let beta_t = beta.narrow(1, position, 1)?.unsqueeze(2)?;
            let previous = state.broadcast_mul(&decay)?;
            let delta = (v_t - k_t.matmul(&previous)?)?.broadcast_mul(&beta_t)?;
            state = (previous + k_t.t()?.matmul(&delta)?)?;
            outputs.push(q_t.matmul(&state)?);
        }
        let recurrent = Tensor::cat(&outputs, 1)?;
        let max_error = |left: &Tensor, right: &Tensor| -> candle_core::Result<f32> {
            (left - right)?.abs()?.max_all()?.to_scalar()
        };
        assert!(max_error(&chunked, &recurrent)? < 5e-6);
        let lhs = chunked.sqr()?.sum_all()?.backward()?;
        let rhs = recurrent.sqr()?.sum_all()?.backward()?;
        for input in [&q, &k, &v, &g, &beta] {
            assert!(max_error(lhs.get(input).unwrap(), rhs.get(input).unwrap())? < 5e-6);
        }
        Ok(())
    }

    #[test]
    fn decay_softplus_is_stable_and_keeps_the_gradient_at_zero() -> Result<()> {
        let x = Var::new(&[-1000f32, 0., 1000.], &Device::Cpu)?;
        let result = softplus(&x)?;
        let values = result.to_vec1::<f32>()?;
        assert_eq!(values, [0., std::f32::consts::LN_2, 1000.]);
        let grad = result.sum_all()?.backward()?;
        assert_eq!(grad.get(&x).unwrap().to_vec1::<f32>()?, [0., 0.5, 1.]);
        Ok(())
    }
}
