//! Still-image encoder and merged-patch positions for wrapped Qwen3.5 checkpoints.
use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Embedding, LayerNorm, Linear, Module, VarBuilder, ops};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(default)]
pub struct Config {
    depth: usize,
    hidden_size: usize,
    hidden_act: String,
    intermediate_size: usize,
    num_heads: usize,
    in_channels: usize,
    patch_size: usize,
    pub spatial_merge_size: usize,
    temporal_patch_size: usize,
    out_hidden_size: usize,
    num_position_embeddings: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            hidden_act: "gelu_pytorch_tanh".into(),
            intermediate_size: 4304,
            num_heads: 16,
            in_channels: 3,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 3584,
            num_position_embeddings: 2304,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    grid_thw: [usize; 3],
    pixel_values: Vec<Vec<f32>>,
}

pub struct Span {
    pub start: usize,
    grid: [usize; 2],
    pixels: Tensor,
}
pub struct Input {
    pub spans: Vec<Span>,
    positions: [Vec<u32>; 3],
}

impl Input {
    pub fn new(images: Vec<Image>, tokens: &[u32], sentinel: u32, c: &Config) -> Result<Self> {
        let merge = c.spatial_merge_size;
        ensure!(merge > 0, "invalid vision merge size");
        let patch = [
            c.in_channels,
            c.temporal_patch_size,
            c.patch_size,
            c.patch_size,
        ]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .context("invalid patch dimensions")?;
        let mut images = images.into_iter();
        let mut spans = Vec::new();
        let mut positions: [Vec<_>; 3] = Default::default();
        let (mut i, mut pos) = (0, 0u32);
        while i < tokens.len() {
            if tokens[i] != sentinel {
                for axis in &mut positions {
                    axis.push(pos);
                }
                pos += 1;
                i += 1;
                continue;
            }
            let image = images
                .next()
                .context("image placeholder has no matching image")?;
            let [t, h, w] = image.grid_thw;
            ensure!(
                t == 1 && h > 0 && w > 0 && h.is_multiple_of(merge) && w.is_multiple_of(merge),
                "invalid still-image patch grid"
            );
            let patches = h.checked_mul(w).context("image grid overflow")?;
            ensure!(
                image.pixel_values.len() == patches
                    && image
                        .pixel_values
                        .iter()
                        .all(|r| r.len() == patch && r.iter().all(|x| x.is_finite())),
                "image grid and pixel values disagree"
            );
            let (mh, mw) = (h / merge, w / merge);
            let count = mh * mw;
            ensure!(
                tokens[i..].len() >= count && tokens[i..i + count].iter().all(|&id| id == sentinel),
                "image placeholder count does not match merged grid"
            );
            for row in 0..mh {
                for col in 0..mw {
                    for (axis, delta) in [0, row, col].into_iter().enumerate() {
                        positions[axis].push(pos + delta as u32);
                    }
                }
            }
            let pixels = Tensor::from_vec(
                image.pixel_values.into_iter().flatten().collect(),
                (patches, patch),
                &Device::Cpu,
            )?;
            spans.push(Span {
                start: i,
                grid: [h, w],
                pixels,
            });
            pos += mh.max(mw) as u32;
            i += count;
        }
        ensure!(images.next().is_none(), "more images than placeholders");
        Ok(Self { spans, positions })
    }

    pub fn rotary(&self, table: &Tensor, sections: [usize; 3]) -> candle_core::Result<Tensor> {
        let width = table.dim(1)?;
        // Qwen3.5 interleaves height and width at offsets 1 and 2 within frequency triples.
        let mut result = Tensor::zeros(
            (self.positions[0].len(), width),
            table.dtype(),
            table.device(),
        )?;
        for axis in 0..3 {
            let weights: Vec<_> = (0..width)
                .map(|i| {
                    let a = i % 3;
                    let chosen = if a != 0 && i / 3 < sections[a] { a } else { 0 };
                    f32::from(axis == chosen)
                })
                .collect();
            let ids = Tensor::new(self.positions[axis].as_slice(), table.device())?;
            let mask = Tensor::new(weights.as_slice(), table.device())?.to_dtype(table.dtype())?;
            result = (result + table.index_select(&ids, 0)?.broadcast_mul(&mask)?)?;
        }
        Ok(result)
    }
}

// The fused Candle LayerNorm forward lacks an input/weight backward on CPU.
fn normalize(norm: &LayerNorm, x: &Tensor) -> candle_core::Result<Tensor> {
    let y = x.to_dtype(DType::F32)?;
    let centered = y.broadcast_sub(&y.mean_keepdim(D::Minus1)?)?;
    let sd = (centered.sqr()?.mean_keepdim(D::Minus1)? + 1e-6)?.sqrt()?;
    let y = centered
        .broadcast_div(&sd)?
        .to_dtype(x.dtype())?
        .broadcast_mul(norm.weight())?;
    match norm.bias() {
        Some(b) => y.broadcast_add(b),
        None => Ok(y),
    }
}
struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    out: Linear,
    fc1: Linear,
    fc2: Linear,
}

pub struct Encoder {
    patch: Linear,
    pos: Embedding,
    blocks: Vec<Block>,
    norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    width: usize,
    heads: usize,
    merge: usize,
    side: usize,
    exact_gelu: bool,
}

impl Encoder {
    pub fn new(c: &Config, text_width: usize, vb: VarBuilder) -> Result<Self> {
        let (width, heads, merge) = (c.hidden_size, c.num_heads, c.spatial_merge_size);
        let side = c.num_position_embeddings.isqrt();
        ensure!(
            c.depth > 0
                && heads > 0
                && width > 0
                && width.is_multiple_of(heads)
                && (width / heads).is_multiple_of(4)
                && merge > 0
                && side > 0
                && side * side == c.num_position_embeddings
                && c.out_hidden_size == text_width,
            "invalid vision transformer dimensions"
        );
        ensure!(
            matches!(c.hidden_act.as_str(), "gelu" | "gelu_pytorch_tanh"),
            "unsupported vision activation {}",
            c.hidden_act
        );
        let p = vb.pp("patch_embed.proj");
        let kernel = p.get(
            (
                width,
                c.in_channels,
                c.temporal_patch_size,
                c.patch_size,
                c.patch_size,
            ),
            "weight",
        )?;
        let patch = Linear::new(kernel.flatten_from(1)?, Some(p.get(width, "bias")?));
        let pos = candle_nn::embedding(side * side, width, vb.pp("pos_embed"))?;
        let mut blocks = Vec::new();
        let norm = |vb| candle_nn::layer_norm(width, 1e-6, vb);
        for i in 0..c.depth {
            let b = vb.pp("blocks").pp(i);
            blocks.push(Block {
                norm1: norm(b.pp("norm1"))?,
                norm2: norm(b.pp("norm2"))?,
                qkv: candle_nn::linear(width, 3 * width, b.pp("attn.qkv"))?,
                out: candle_nn::linear(width, width, b.pp("attn.proj"))?,
                fc1: candle_nn::linear(width, c.intermediate_size, b.pp("mlp.linear_fc1"))?,
                fc2: candle_nn::linear(c.intermediate_size, width, b.pp("mlp.linear_fc2"))?,
            });
        }
        let merged = width * merge * merge;
        let m = vb.pp("merger");
        Ok(Self {
            patch,
            pos,
            blocks,
            norm: norm(m.pp("norm"))?,
            fc1: candle_nn::linear(merged, merged, m.pp("linear_fc1"))?,
            fc2: candle_nn::linear(merged, text_width, m.pp("linear_fc2"))?,
            width,
            heads,
            merge,
            side,
            exact_gelu: c.hidden_act == "gelu",
        })
    }

    pub fn forward(&self, span: &Span) -> candle_core::Result<Tensor> {
        let device = self.patch.weight().device();
        let dtype = self.patch.weight().dtype();
        let [h, w] = span.grid;
        let len = h * w;
        let dim = self.width / self.heads;
        let mut indices = Vec::with_capacity(len * 4);
        let mut coeffs = Vec::with_capacity(len * 4);
        let mut phase = Vec::with_capacity(len * dim / 2);
        let m = self.merge;
        for block in 0..len / (m * m) {
            for inner in 0..m * m {
                let row = block / (w / m) * m + inner / m;
                let col = block % (w / m) * m + inner % m;
                for coord in [row, col] {
                    for f in 0..dim / 4 {
                        phase.push(coord as f32 * 10000f32.powf(-((4 * f) as f32) / dim as f32));
                    }
                }
                let coordinate = |i, size: usize| {
                    (i * (self.side - 1)) as f32 / size.saturating_sub(1).max(1) as f32
                };
                let (y, x): (f32, f32) = (coordinate(row, h), coordinate(col, w));
                for (yy, wy) in [(y.floor(), 1. - y.fract()), (y.ceil(), y.fract())] {
                    for (xx, wx) in [(x.floor(), 1. - x.fract()), (x.ceil(), x.fract())] {
                        indices.push((yy as usize * self.side + xx as usize) as u32);
                        coeffs.push(wy * wx);
                    }
                }
            }
        }
        let pos = self
            .pos
            .forward(&Tensor::new(indices.as_slice(), device)?)?;
        let coeffs = Tensor::from_vec(coeffs, (len * 4, 1), device)?.to_dtype(dtype)?;
        let pos = pos
            .broadcast_mul(&coeffs)?
            .reshape((len, 4, self.width))?
            .sum(1)?;
        let phase = Tensor::from_vec(phase, (len, dim / 2), device)?;
        let (cos, sin) = (phase.cos()?, phase.sin()?);
        let mut x = (self
            .patch
            .forward(&span.pixels.to_device(device)?.to_dtype(dtype)?)?
            + pos)?;
        for b in &self.blocks {
            let qkv = b
                .qkv
                .forward(&normalize(&b.norm1, &x)?)?
                .reshape((len, 3, self.heads, dim))?;
            let heads = |n| {
                qkv.narrow(1, n, 1)?
                    .squeeze(1)?
                    .transpose(0, 1)?
                    .contiguous()
            };
            let rotate = |v: Tensor| {
                candle_nn::rotary_emb::rope_slow(
                    &v.to_dtype(DType::F32)?.unsqueeze(0)?,
                    &cos,
                    &sin,
                )?
                .squeeze(0)?
                .to_dtype(dtype)
            };
            let q = rotate(heads(0)?)?;
            let k = rotate(heads(1)?)?;
            let a = ops::softmax(
                &q.matmul(&k.t()?)?
                    .affine((dim as f64).sqrt().recip(), 0.)?
                    .to_dtype(DType::F32)?,
                D::Minus1,
            )?
            .to_dtype(dtype)?;
            let att = a
                .matmul(&heads(2)?)?
                .transpose(0, 1)?
                .reshape((len, self.width))?;
            x = (x + b.out.forward(&att)?)?;
            let act = b.fc1.forward(&normalize(&b.norm2, &x)?)?;
            let act = if self.exact_gelu {
                act.gelu_erf()?
            } else {
                act.gelu()?
            };
            x = (x + b.fc2.forward(&act)?)?;
        }
        let merged = normalize(&self.norm, &x)?.reshape((len / (m * m), self.width * m * m))?;
        self.fc2.forward(&self.fc1.forward(&merged)?.gelu_erf()?)
    }
}
