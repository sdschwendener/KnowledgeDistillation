use candle_core::{D, Result, Tensor};
use candle_nn::{Embedding, Init, Linear, Module, RmsNorm, VarBuilder};

#[derive(Clone, Copy, serde::Deserialize, serde::Serialize)]
pub struct Config {
    pub vocab: usize,
    pub width: usize,
    pub context: usize,
    pub rank: Option<usize>,
    pub alpha: f64,
}

struct Projection {
    base: Linear,
    adapter: Option<(Linear, Linear, f64)>,
}

impl Projection {
    fn new(
        width: usize,
        base: VarBuilder,
        adapter: Option<VarBuilder>,
        config: Config,
    ) -> Result<Self> {
        let base = candle_nn::linear_no_bias(width, width, base)?;
        let adapter = match (adapter, config.rank) {
            (Some(vb), Some(rank)) => {
                let down = candle_nn::linear_no_bias(width, rank, vb.pp("down"))?;
                let up = vb.get_with_hints((width, rank), "up.weight", Init::Const(0.))?;
                Some((down, Linear::new(up, None), config.alpha / rank as f64))
            }
            _ => None,
        };
        Ok(Self { base, adapter })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let base = self.base.forward(x)?;
        match &self.adapter {
            Some((down, up, scale)) => base + up.forward(&down.forward(x)?)?.affine(*scale, 0.)?,
            None => Ok(base),
        }
    }
}

pub struct Student {
    tokens: Embedding,
    positions: Embedding,
    attention_norm: RmsNorm,
    query: Projection,
    key: Linear,
    value: Projection,
    attention_out: Linear,
    mlp_norm: RmsNorm,
    expand: Linear,
    contract: Linear,
    final_norm: RmsNorm,
    head: Linear,
    config: Config,
}

impl Student {
    pub fn new(config: Config, base: VarBuilder, adapter: Option<VarBuilder>) -> Result<Self> {
        let width = config.width;
        Ok(Self {
            tokens: candle_nn::embedding(config.vocab, width, base.pp("tokens"))?,
            positions: candle_nn::embedding(config.context, width, base.pp("positions"))?,
            attention_norm: candle_nn::rms_norm(width, 1e-5, base.pp("attention_norm"))?,
            query: Projection::new(
                width,
                base.pp("query"),
                adapter.as_ref().map(|v| v.pp("query")),
                config,
            )?,
            key: candle_nn::linear_no_bias(width, width, base.pp("key"))?,
            value: Projection::new(
                width,
                base.pp("value"),
                adapter.as_ref().map(|v| v.pp("value")),
                config,
            )?,
            attention_out: candle_nn::linear_no_bias(width, width, base.pp("attention_out"))?,
            mlp_norm: candle_nn::rms_norm(width, 1e-5, base.pp("mlp_norm"))?,
            expand: candle_nn::linear(width, 4 * width, base.pp("expand"))?,
            contract: candle_nn::linear(4 * width, width, base.pp("contract"))?,
            final_norm: candle_nn::rms_norm(width, 1e-5, base.pp("final_norm"))?,
            head: candle_nn::linear_no_bias(width, config.vocab, base.pp("head"))?,
            config,
        })
    }

    pub fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let length = ids.dim(0)?;
        let positions = Tensor::arange(0_u32, length as u32, ids.device())?;
        let x = (self.tokens.forward(ids)? + self.positions.forward(&positions)?)?;
        let normalized = self.attention_norm.forward_diff(&x)?;
        let query = self.query.forward(&normalized)?;
        let key = self.key.forward(&normalized)?;
        let value = self.value.forward(&normalized)?;
        let scores = query
            .matmul(&key.t()?)?
            .affine((self.config.width as f64).sqrt().recip(), 0.)?;
        let mask: Vec<_> = (0..length)
            .flat_map(|row| {
                (0..length).map(move |col| if col > row { f32::NEG_INFINITY } else { 0.0 })
            })
            .collect();
        let mask = Tensor::from_vec(mask, (length, length), ids.device())?;
        let attention = candle_nn::ops::softmax(&(scores + mask)?, D::Minus1)?;
        let x = (x + self.attention_out.forward(&attention.matmul(&value)?)?)?;
        let hidden = self
            .expand
            .forward(&self.mlp_norm.forward_diff(&x)?)?
            .gelu()?;
        let x = (x + self.contract.forward(&hidden)?)?;
        self.head.forward(&self.final_norm.forward_diff(&x)?)
    }
}
