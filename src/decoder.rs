use anyhow::{Result, ensure};
use candle_core::{D, Device, Tensor};
use candle_nn::{Embedding, Linear, Module, RmsNorm, VarBuilder};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Config {
    pub model_type: String,
    pub vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    rms_norm_eps: f64,
    #[serde(default = "default_theta")]
    rope_theta: f64,
    partial_rotary_factor: Option<f64>,
    rope_scaling: Option<RopeScaling>,
    rope_parameters: Option<RopeScaling>,
    sliding_window: Option<usize>,
    #[serde(default)]
    use_sliding_window: bool,
    hidden_act: String,
    hidden_activation: Option<String>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
}

#[derive(Deserialize)]
struct RopeScaling {
    #[serde(alias = "type")]
    rope_type: String,
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
    factor: Option<f64>,
    low_freq_factor: Option<f64>,
    high_freq_factor: Option<f64>,
    original_max_position_embeddings: Option<f64>,
}

impl Config {
    pub fn tied(&self) -> bool {
        self.tie_word_embeddings
            .unwrap_or(self.model_type == "gemma")
    }
}

fn frequencies(config: &Config, head_dim: usize) -> Result<Vec<f32>> {
    let scaling = config
        .rope_parameters
        .as_ref()
        .or(config.rope_scaling.as_ref());
    let theta = scaling
        .and_then(|s| s.rope_theta)
        .unwrap_or(config.rope_theta);
    ensure!(theta.is_finite() && theta > 0., "invalid RoPE theta");
    let fraction = scaling
        .and_then(|s| s.partial_rotary_factor)
        .or(config.partial_rotary_factor)
        .unwrap_or(1.);
    let rotary = (head_dim as f64 * fraction) as usize;
    ensure!(
        fraction <= 1. && rotary > 0 && rotary.is_multiple_of(2),
        "invalid partial rotary width"
    );
    let common = (0..rotary)
        .step_by(2)
        .map(|i| 1. / theta.powf(i as f64 / rotary as f64));
    let Some(scaling) = scaling.filter(|s| s.rope_type != "default") else {
        return Ok(common.map(|frequency| frequency as f32).collect());
    };
    let factor = scaling.factor.unwrap_or_default();
    ensure!(factor.is_finite() && factor >= 1., "invalid RoPE factor");
    if scaling.rope_type == "linear" {
        return Ok(common
            .map(|frequency| (frequency / factor) as f32)
            .collect());
    }
    ensure!(
        scaling.rope_type == "llama3",
        "unsupported RoPE scaling: {}",
        scaling.rope_type
    );
    let low = scaling.low_freq_factor.unwrap_or_default();
    let high = scaling.high_freq_factor.unwrap_or_default();
    let original = scaling.original_max_position_embeddings.unwrap_or_default();
    ensure!(
        low > 0. && high > low && original > 0.,
        "invalid Llama 3 RoPE scaling parameters"
    );
    Ok(common
        .map(|frequency| {
            let wavelength = std::f64::consts::TAU / frequency;
            let blend = ((original / wavelength - low) / (high - low)).clamp(0., 1.);
            ((1. - blend) * frequency / factor + blend * frequency) as f32
        })
        .collect())
}

fn default_theta() -> f64 {
    10_000.
}

pub(crate) fn apply_rope(
    input: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> candle_core::Result<Tensor> {
    let rotary = cos.dim(1)? * 2;
    let rotated = candle_nn::rotary_emb::rope_slow(&input.narrow(D::Minus1, 0, rotary)?, cos, sin)?;
    let tail = input.dim(D::Minus1)? - rotary;
    if tail == 0 {
        return Ok(rotated);
    }
    Tensor::cat(
        &[rotated, input.narrow(D::Minus1, rotary, tail)?],
        D::Minus1,
    )
}

pub(crate) type Adapter<'a> = Option<(VarBuilder<'a>, usize, f64)>;

pub(crate) struct LowRank {
    down: Linear,
    up: Linear,
    scale: f64,
}

impl LowRank {
    pub(crate) fn new(
        input: usize,
        output: usize,
        adapter: Adapter<'_>,
    ) -> candle_core::Result<Option<Self>> {
        adapter
            .map(|(vb, rank, alpha)| {
                let down = candle_nn::linear_no_bias(input, rank, vb.pp("down"))?;
                let up = vb.get_with_hints((output, rank), "up", candle_nn::Init::Const(0.))?;
                Ok(Self {
                    down,
                    up: Linear::new(up, None),
                    scale: alpha / rank as f64,
                })
            })
            .transpose()
    }
    pub(crate) fn add(&self, x: &Tensor, base: &Tensor) -> candle_core::Result<Tensor> {
        let update = self.up.forward(
            &self
                .down
                .forward(&x.to_dtype(self.down.weight().dtype())?)?,
        )?;
        base + update.affine(self.scale, 0.)?.to_dtype(base.dtype())?
    }
}

pub(crate) struct Projection {
    base: Linear,
    adapter: Option<LowRank>,
}

impl Projection {
    pub(crate) fn new(
        input: usize,
        output: usize,
        base: VarBuilder,
        adapter: Adapter<'_>,
        bias: bool,
    ) -> candle_core::Result<Self> {
        Ok(Self {
            base: candle_nn::linear_b(input, output, bias, base)?,
            adapter: LowRank::new(input, output, adapter)?,
        })
    }

    pub(crate) fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let base = self.base.forward(x)?;
        match &self.adapter {
            Some(a) => a.add(x, &base),
            None => Ok(base),
        }
    }

    pub(crate) fn merge_into(&self, base: &Tensor) -> candle_core::Result<Tensor> {
        match &self.adapter {
            Some(a) => {
                let update = a.up.weight().matmul(a.down.weight())?.affine(a.scale, 0.)?;
                let update = update.to_device(base.device())?;
                (base.to_dtype(update.dtype())? + update)?.to_dtype(base.dtype())
            }
            None => Ok(base.clone()),
        }
    }
}

struct Norm {
    weight: Tensor,
    epsilon: f64,
    unit_offset: bool,
}

impl Norm {
    fn forward(&self, input: &Tensor) -> candle_core::Result<Tensor> {
        let weight = if self.unit_offset {
            (&self.weight + 1.)?
        } else {
            self.weight.clone()
        };
        RmsNorm::new(weight, self.epsilon).forward_diff(input)
    }
}

enum Qkv {
    Separate {
        q: Projection,
        k: Linear,
        v: Projection,
    },
    Fused(Projection),
}

impl Qkv {
    fn forward(
        &self,
        x: &Tensor,
        query: usize,
        kv: usize,
    ) -> candle_core::Result<(Tensor, Tensor, Tensor)> {
        match self {
            Self::Separate { q, k, v } => Ok((q.forward(x)?, k.forward(x)?, v.forward(x)?)),
            Self::Fused(projection) => {
                let combined = projection.forward(x)?;
                Ok((
                    combined.narrow(D::Minus1, 0, query)?,
                    combined.narrow(D::Minus1, query, kv)?,
                    combined.narrow(D::Minus1, query + kv, kv)?,
                ))
            }
        }
    }
}

enum FeedForwardInput {
    Separate { gate: Linear, up: Linear },
    Fused(Linear),
}

impl FeedForwardInput {
    fn forward(&self, x: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        match self {
            Self::Separate { gate, up } => Ok((gate.forward(x)?, up.forward(x)?)),
            Self::Fused(projection) => {
                let combined = projection.forward(x)?;
                let half = combined.dim(D::Minus1)? / 2;
                Ok((
                    combined.narrow(D::Minus1, 0, half)?,
                    combined.narrow(D::Minus1, half, half)?,
                ))
            }
        }
    }
}

struct Block {
    pre: Norm,
    post: Norm,
    qkv: Qkv,
    qk_norm: Option<(RmsNorm, RmsNorm)>,
    o: Linear,
    mlp: FeedForwardInput,
    down: Linear,
}

pub struct Decoder {
    tokens: Embedding,
    blocks: Vec<Block>,
    norm: Norm,
    gemma: bool,
    exact_gelu: bool,
    width: usize,
    head: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    cos: Tensor,
    sin: Tensor,
}

impl Decoder {
    pub fn new(
        config: &Config,
        base: VarBuilder,
        adapter: Option<(VarBuilder, usize, f64)>,
        context: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(
                config.model_type.as_str(),
                "llama" | "mistral" | "qwen2" | "qwen3" | "gemma" | "phi3"
            ),
            "unsupported model_type: {}",
            config.model_type
        );
        let gemma = config.model_type == "gemma";
        let activation = config
            .hidden_activation
            .as_deref()
            .unwrap_or(&config.hidden_act);
        ensure!(
            !config.mlp_bias
                && if gemma {
                    matches!(activation, "gelu_pytorch_tanh" | "gelu")
                } else {
                    activation == "silu"
                },
            "unsupported MLP configuration"
        );
        ensure!(
            !config.use_sliding_window,
            "mixed sliding-window layers are unsupported"
        );
        let phi3 = config.model_type == "phi3";
        let qwen2 = config.model_type == "qwen2";
        let qwen3 = config.model_type == "qwen3";
        let qkv_bias = qwen2 || config.attention_bias;
        let sliding_window = if config.model_type == "mistral" || phi3 {
            config.sliding_window
        } else {
            None
        };
        ensure!(sliding_window != Some(0), "invalid sliding window");
        let heads = config.num_attention_heads;
        let kv_heads = config.num_key_value_heads.unwrap_or(heads);
        let width = config.hidden_size;
        ensure!(
            heads > 0 && kv_heads > 0 && heads.is_multiple_of(kv_heads),
            "invalid attention head counts"
        );
        let head_dim = config.head_dim.unwrap_or(width / heads);
        ensure!(
            head_dim > 0
                && head_dim.is_multiple_of(2)
                && width > 0
                && config.num_hidden_layers > 0
                && config.intermediate_size > 0
                && config.vocab_size >= 2,
            "invalid decoder dimensions"
        );
        ensure!(
            (1..=config.max_position_embeddings).contains(&context),
            "context exceeds checkpoint limit"
        );
        let hidden = config.intermediate_size;
        let norm = |vb: VarBuilder| -> candle_core::Result<Norm> {
            Ok(Norm {
                weight: vb.get_with_hints(
                    width,
                    "weight",
                    candle_nn::Init::Const(if gemma { 0. } else { 1. }),
                )?,
                epsilon: config.rms_norm_eps,
                unit_offset: gemma,
            })
        };
        let model = base.pp("model");
        let tokens = candle_nn::embedding(config.vocab_size, width, model.pp("embed_tokens"))?;
        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let layer = model.pp("layers").pp(index);
            let attention = layer.pp("self_attn");
            let mlp = layer.pp("mlp");
            let adapter_at = |name| {
                adapter
                    .as_ref()
                    .map(|(vb, rank, alpha)| (vb.pp(index).pp(name), *rank, *alpha))
            };
            blocks.push(Block {
                pre: norm(layer.pp("input_layernorm"))?,
                post: norm(layer.pp("post_attention_layernorm"))?,
                qkv: if phi3 {
                    Qkv::Fused(Projection::new(
                        width,
                        (heads + 2 * kv_heads) * head_dim,
                        attention.pp("qkv_proj"),
                        adapter_at("qkv_proj"),
                        false,
                    )?)
                } else {
                    Qkv::Separate {
                        q: Projection::new(
                            width,
                            heads * head_dim,
                            attention.pp("q_proj"),
                            adapter_at("q_proj"),
                            qkv_bias,
                        )?,
                        k: candle_nn::linear_b(
                            width,
                            kv_heads * head_dim,
                            qkv_bias,
                            attention.pp("k_proj"),
                        )?,
                        v: Projection::new(
                            width,
                            kv_heads * head_dim,
                            attention.pp("v_proj"),
                            adapter_at("v_proj"),
                            qkv_bias,
                        )?,
                    }
                },
                qk_norm: qwen3
                    .then(|| -> candle_core::Result<_> {
                        Ok((
                            candle_nn::rms_norm(
                                head_dim,
                                config.rms_norm_eps,
                                attention.pp("q_norm"),
                            )?,
                            candle_nn::rms_norm(
                                head_dim,
                                config.rms_norm_eps,
                                attention.pp("k_norm"),
                            )?,
                        ))
                    })
                    .transpose()?,
                o: candle_nn::linear_b(
                    heads * head_dim,
                    width,
                    config.attention_bias && !qwen2,
                    attention.pp("o_proj"),
                )?,
                mlp: if phi3 {
                    FeedForwardInput::Fused(candle_nn::linear_no_bias(
                        width,
                        2 * hidden,
                        mlp.pp("gate_up_proj"),
                    )?)
                } else {
                    FeedForwardInput::Separate {
                        gate: candle_nn::linear_no_bias(width, hidden, mlp.pp("gate_proj"))?,
                        up: candle_nn::linear_no_bias(width, hidden, mlp.pp("up_proj"))?,
                    }
                },
                down: candle_nn::linear_no_bias(hidden, width, mlp.pp("down_proj"))?,
            });
        }
        let head = if config.tied() {
            Linear::new(tokens.embeddings().clone(), None)
        } else {
            candle_nn::linear_no_bias(width, config.vocab_size, base.pp("lm_head"))?
        };
        let frequency = frequencies(config, head_dim)?;
        let device = base.device();
        let positions: Vec<_> = (0..context).map(|i| i as f32).collect();
        let angles = Tensor::from_vec(positions, (context, 1), device)?
            .matmul(&Tensor::new(frequency.as_slice(), device)?.unsqueeze(0)?)?;
        Ok(Self {
            tokens,
            blocks,
            norm: norm(model.pp("norm"))?,
            head,
            gemma,
            exact_gelu: gemma && activation == "gelu",
            width,
            heads,
            kv_heads,
            head_dim,
            sliding_window,
            cos: angles.cos()?,
            sin: angles.sin()?,
        })
    }

    pub fn forward(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
        let length = ids.dim(0)?;
        let cos = self.cos.narrow(0, 0, length)?;
        let sin = self.sin.narrow(0, 0, length)?;
        let mask = causal_mask(length, self.sliding_window, ids.device())?;
        let mut x = self.tokens.forward(ids)?;
        if self.gemma {
            x = x.affine((self.width as f64).sqrt(), 0.)?;
        }
        let split = |x: Tensor, heads| {
            x.reshape((1, length, heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let repeat = |x: Tensor| {
            x.unsqueeze(2)?
                .broadcast_as((
                    1,
                    self.kv_heads,
                    self.heads / self.kv_heads,
                    length,
                    self.head_dim,
                ))?
                .contiguous()?
                .reshape((1, self.heads, length, self.head_dim))
        };
        for block in &self.blocks {
            let input = block.pre.forward(&x)?;
            let (q, k, v) = block.qkv.forward(
                &input,
                self.heads * self.head_dim,
                self.kv_heads * self.head_dim,
            )?;
            let mut q = split(q, self.heads)?;
            let mut k = split(k, self.kv_heads)?;
            if let Some((q_norm, k_norm)) = &block.qk_norm {
                q = q_norm.forward_diff(&q)?;
                k = k_norm.forward_diff(&k)?;
            }
            let q = apply_rope(&q, &cos, &sin)?;
            let k = repeat(apply_rope(&k, &cos, &sin)?)?;
            let v = repeat(split(v, self.kv_heads)?)?;
            let scores = q
                .matmul(&k.t()?)?
                .affine((self.head_dim as f64).sqrt().recip(), 0.)?;
            let attention = candle_nn::ops::softmax(&scores.broadcast_add(&mask)?, D::Minus1)?;
            let values = attention
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((length, self.heads * self.head_dim))?;
            x = (x + block.o.forward(&values)?)?;
            let input = block.post.forward(&x)?;
            let (gate, up) = block.mlp.forward(&input)?;
            let gate = if self.exact_gelu {
                gate.gelu_erf()?
            } else if self.gemma {
                gate.gelu()?
            } else {
                candle_nn::ops::silu(&gate)?
            };
            let gated = (gate * up)?;
            x = (x + block.down.forward(&gated)?)?;
        }
        self.head.forward(&self.norm.forward(&x)?)
    }

    pub fn merge_adapters(
        &self,
        weights: &mut std::collections::HashMap<String, Tensor>,
    ) -> Result<()> {
        for (index, block) in self.blocks.iter().enumerate() {
            let projections: &[(&str, &Projection)] = match &block.qkv {
                Qkv::Separate { q, v, .. } => &[("q_proj", q), ("v_proj", v)],
                Qkv::Fused(projection) => &[("qkv_proj", projection)],
            };
            for (name, projection) in projections {
                let name = format!("model.layers.{index}.self_attn.{name}.weight");
                let original = weights
                    .get(&name)
                    .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
                weights.insert(name, projection.merge_into(original)?.detach());
            }
        }
        Ok(())
    }
}

pub fn causal_mask(
    length: usize,
    window: Option<usize>,
    device: &Device,
) -> candle_core::Result<Tensor> {
    let mask: Vec<_> = (0..length)
        .flat_map(|row| {
            (0..length).map(move |col| {
                if col > row || window.is_some_and(|size| row - col >= size) {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
        })
        .collect();
    Tensor::from_vec(mask, (length, length), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;
    use candle_nn::{AdamW, Optimizer, VarMap};
    use std::collections::HashMap;

    #[test]
    fn merged_lora_reproduces_adapter_logits_for_separate_and_fused_projections() -> Result<()> {
        let device = Device::Cpu;
        for (model_type, fraction) in [("llama", 1.), ("phi3", 1.), ("phi3", 0.5)] {
            let config: Config = serde_json::from_value(serde_json::json!({
                "model_type": model_type, "vocab_size": 8, "hidden_size": 8,
                "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                "num_key_value_heads": 1, "max_position_embeddings": 8,
                "hidden_act": "silu", "rms_norm_eps": 1e-5, "partial_rotary_factor": fraction
            }))?;
            let base = VarMap::new();
            let adapters = VarMap::new();
            let builder = |map| VarBuilder::from_varmap(map, DType::F32, &device);
            let model = Decoder::new(
                &config,
                builder(&base),
                Some((builder(&adapters), 2, 4.)),
                8,
            )?;
            assert_eq!(model.cos.dim(1)?, (2. * fraction) as usize);
            let inputs = Tensor::new(&[1_u32, 2, 3], &device)?;
            let targets = Tensor::new(&[2_u32, 3, 4], &device)?;
            let before = model.forward(&inputs)?;
            let mut optimizer = AdamW::new_lr(adapters.all_vars(), 0.01)?;
            optimizer.backward_step(&candle_nn::loss::cross_entropy(&before, &targets)?)?;
            let adapted = model.forward(&inputs)?;
            assert!((&before - &adapted)?.abs()?.max_all()?.to_scalar::<f32>()? > 1e-6);
            let mut weights: HashMap<_, _> = base
                .data()
                .lock()
                .unwrap()
                .iter()
                .map(|(name, var)| (name.clone(), var.as_tensor().detach()))
                .collect();
            model.merge_adapters(&mut weights)?;
            let merged = Decoder::new(
                &config,
                VarBuilder::from_tensors(weights, DType::F32, &device),
                None,
                8,
            )?;
            let difference = (adapted - merged.forward(&inputs)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(difference < 1e-5, "{model_type}: logit error {difference}");
        }
        Ok(())
    }
}
