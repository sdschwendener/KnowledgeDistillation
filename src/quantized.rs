//! CPU LoRA for GGUF Llama. Matrix weights stay in their on-disk block types.
use crate::decoder::{Adapter, LowRank, causal_mask};
use anyhow::{Context, Result, ensure};
use candle_core::{
    CpuStorage, CustomOp1, D, Device, Layout, Shape, Tensor,
    quantized::{GgmlDType, QTensor, ggml_file::qtensor_from_ggml, gguf_file::Content},
};
use candle_nn::{Module, RmsNorm, ops};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, BufReader},
    path::Path,
    sync::Arc,
};

#[derive(Serialize, Deserialize)]
pub struct AdapterConfig {
    pub rank: usize,
    pub alpha: f64,
    pub base_sha256: String,
}

pub fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut BufReader::new(File::open(path)?), &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

#[derive(Clone)]
struct Matrix(Arc<QTensor>);

impl Matrix {
    fn rows(&self, offset: usize, count: usize) -> candle_core::Result<Tensor> {
        let (_, width) = self.0.shape().dims2()?;
        let kind = self.0.dtype();
        let stride = width / kind.block_size() * kind.type_size();
        let bytes = self.0.data()?;
        qtensor_from_ggml(
            kind,
            &bytes[offset * stride..(offset + count) * stride],
            vec![count, width],
            &Device::Cpu,
        )?
        .dequantize(&Device::Cpu)
    }
}

impl Module for Matrix {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        x.contiguous()?.apply_op1(self.clone())
    }
}

impl CustomOp1 for Matrix {
    fn name(&self) -> &'static str {
        "frozen-gguf-matmul"
    }
    fn cpu_fwd(&self, x: &CpuStorage, layout: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        self.0.cpu_fwd(x, layout)
    }
    fn bwd(
        &self,
        _input: &Tensor,
        _result: &Tensor,
        dy: &Tensor,
    ) -> candle_core::Result<Option<Tensor>> {
        // Straight-through input gradient dX = dY W. Dequantize bounded groups
        // of output rows so the optimizer never needs an expanded base matrix.
        let (out, width) = self.0.shape().dims2()?;
        let chunk = (1024 * 1024 / width).max(1);
        let mut dx = Tensor::zeros((dy.dim(0)?, width), dy.dtype(), dy.device())?;
        for offset in (0..out).step_by(chunk) {
            let count = (out - offset).min(chunk);
            dx = (dx
                + dy.narrow(1, offset, count)?
                    .matmul(&self.rows(offset, count)?)?)?;
        }
        Ok(Some(dx))
    }
}

struct Block {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    qa: Option<LowRank>,
    va: Option<LowRank>,
    pre: RmsNorm,
    post: RmsNorm,
}

pub struct Decoder {
    pub vocab: usize,
    embed: Matrix,
    blocks: Vec<Block>,
    norm: RmsNorm,
    output: Matrix,
    heads: usize,
    kv: usize,
    dim: usize,
    cos: Tensor,
    sin: Tensor,
}

impl Decoder {
    pub fn load(path: &Path, context: usize, adapter: Adapter<'_>) -> Result<Self> {
        let mut file = BufReader::new(File::open(path)?);
        let gg = Content::read(&mut file)?;
        let meta = |key: &str| {
            gg.metadata
                .get(key)
                .with_context(|| format!("missing GGUF metadata {key}"))
        };
        ensure!(
            meta("general.architecture")?.to_string()? == "llama",
            "GGUF LoRA currently supports the Llama decoder"
        );
        let number = |key: &str| -> Result<usize> { Ok(meta(key)?.to_u64()?.try_into()?) };
        let width = number("llama.embedding_length")?;
        let hidden = number("llama.feed_forward_length")?;
        let heads = number("llama.attention.head_count")?;
        let layers = number("llama.block_count")?;
        let kv = gg
            .metadata
            .get("llama.attention.head_count_kv")
            .map(|v| v.to_u32())
            .transpose()?
            .map(|n| n as usize)
            .unwrap_or(heads);
        let limit = number("llama.context_length")?;
        ensure!(
            width > 0
                && heads > 0
                && kv > 0
                && layers > 0
                && hidden > 0
                && width.is_multiple_of(heads)
                && heads.is_multiple_of(kv)
                && (1..=limit).contains(&context),
            "invalid GGUF dimensions or requested context"
        );
        let dim = width / heads;
        ensure!(dim.is_multiple_of(2), "expected even RoPE dimensions");
        for key in [
            "llama.rope.dimension_count",
            "llama.attention.key_length",
            "llama.attention.value_length",
        ] {
            if gg.metadata.contains_key(key) {
                ensure!(number(key)? == dim, "unsupported GGUF {key}");
            }
        }
        let scaling = gg
            .metadata
            .get("llama.rope.scaling.type")
            .map(|v| v.to_string())
            .transpose()?
            .map(String::as_str)
            .unwrap_or("none");
        ensure!(
            matches!(scaling, "none" | "linear" | "llama3"),
            "unsupported GGUF RoPE scaling {scaling}"
        );
        let theta = gg
            .metadata
            .get("llama.rope.freq_base")
            .map(|v| v.to_f32())
            .transpose()?
            .unwrap_or(10000.);
        let linear = if scaling == "linear" {
            meta("llama.rope.scaling.factor")?.to_f32()?
        } else {
            1.
        };
        ensure!(
            theta.is_finite() && theta > 0. && linear.is_finite() && linear > 0.,
            "invalid GGUF rotary scale"
        );
        let eps = meta("llama.attention.layer_norm_rms_epsilon")?.to_f32()? as f64;
        ensure!(eps.is_finite() && eps > 0., "invalid GGUF RMSNorm epsilon");
        ensure!(
            !gg.metadata.contains_key("llama.attention.sliding_window")
                && !gg.metadata.contains_key("llama.expert_count"),
            "unsupported GGUF attention or expert layout"
        );
        let cpu = &Device::Cpu;
        let mut freq = Tensor::new(
            (0..dim)
                .step_by(2)
                .map(|i| theta.powf(-(i as f32) / dim as f32) / linear)
                .collect::<Vec<_>>()
                .as_slice(),
            cpu,
        )?;
        if gg.tensor_infos.contains_key("rope_freqs.weight") {
            let factors = gg
                .tensor(&mut file, "rope_freqs.weight", cpu)?
                .dequantize(cpu)?;
            freq = (&freq / factors)?;
        } else {
            ensure!(
                scaling != "llama3",
                "missing GGUF Llama 3 frequency factors"
            );
        }
        let phase = Tensor::arange(0f32, context as f32, cpu)?
            .reshape((context, 1))?
            .matmul(&freq.unsqueeze(0)?)?;
        let vocab = gg
            .tensor_infos
            .get("token_embd.weight")
            .context("missing token embeddings")?
            .shape
            .dims2()?
            .0;
        ensure!(vocab > 1, "invalid GGUF vocabulary");
        let expected = |name: &str, shape: &[usize]| -> Result<()> {
            let info = gg
                .tensor_infos
                .get(name)
                .with_context(|| format!("missing GGUF tensor {name}"))?;
            ensure!(
                info.shape.dims() == shape,
                "GGUF {name}: expected {shape:?}, got {:?}",
                info.shape
            );
            ensure!(
                shape
                    .last()
                    .is_some_and(|n| n.is_multiple_of(info.ggml_dtype.block_size())),
                "misaligned GGUF rows in {name}"
            );
            ensure!(
                matches!(
                    info.ggml_dtype,
                    GgmlDType::F16
                        | GgmlDType::F32
                        | GgmlDType::Q4_0
                        | GgmlDType::Q8_0
                        | GgmlDType::Q4K
                        | GgmlDType::Q5K
                        | GgmlDType::Q6K
                ),
                "unsupported GGUF tensor type {:?} in {name}",
                info.ggml_dtype
            );
            Ok(())
        };
        let mut used = std::collections::HashSet::new();
        let mut tensor = |name: &str, shape: &[usize]| -> Result<QTensor> {
            expected(name, shape)?;
            used.insert(name.to_owned());
            Ok(gg.tensor(&mut file, name, cpu)?)
        };
        let embed = Matrix(Arc::new(tensor("token_embd.weight", &[vocab, width])?));
        let output = if gg.tensor_infos.contains_key("output.weight") {
            Matrix(Arc::new(tensor("output.weight", &[vocab, width])?))
        } else {
            embed.clone()
        };
        let norm = RmsNorm::new(
            tensor("output_norm.weight", &[width])?.dequantize(cpu)?,
            eps,
        );
        let mut blocks = Vec::new();
        for i in 0..layers {
            let mut load = |n: &str, shape: &[usize]| tensor(&format!("blk.{i}.{n}.weight"), shape);
            let pre = RmsNorm::new(load("attn_norm", &[width])?.dequantize(cpu)?, eps);
            let post = RmsNorm::new(load("ffn_norm", &[width])?.dequantize(cpu)?, eps);
            let mut matrix =
                |n, o, k| -> Result<Matrix> { Ok(Matrix(Arc::new(load(n, &[o, k])?))) };
            let adapter_at = |name: &str| {
                adapter
                    .as_ref()
                    .map(|(vb, r, a)| (vb.pp(i).pp(name), *r, *a))
            };
            blocks.push(Block {
                q: matrix("attn_q", width, width)?,
                k: matrix("attn_k", kv * dim, width)?,
                v: matrix("attn_v", kv * dim, width)?,
                out: matrix("attn_output", width, width)?,
                gate: matrix("ffn_gate", hidden, width)?,
                up: matrix("ffn_up", hidden, width)?,
                down: matrix("ffn_down", width, hidden)?,
                qa: LowRank::new(width, width, adapter_at("attn_q"))?,
                va: LowRank::new(width, kv * dim, adapter_at("attn_v"))?,
                pre,
                post,
            });
        }
        for name in gg.tensor_infos.keys() {
            ensure!(
                used.contains(name) || name == "rope_freqs.weight",
                "unrecognized tensor in GGUF Llama checkpoint: {name}"
            );
        }
        Ok(Self {
            vocab,
            embed,
            blocks,
            output,
            norm,
            heads,
            kv,
            dim,
            cos: phase.cos()?,
            sin: phase.sin()?,
        })
    }

    pub fn forward(&self, ids: &Tensor) -> candle_core::Result<Tensor> {
        let len = ids.dim(0)?;
        let mask = causal_mask(len, None, ids.device())?;
        let rows = ids
            .to_vec1::<u32>()?
            .into_iter()
            .map(|i| self.embed.rows(i as usize, 1))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let mut x = Tensor::cat(&rows, 0)?;
        let split = |x: Tensor, h| {
            x.reshape((1, len, h, self.dim))?
                .transpose(1, 2)?
                .contiguous()
        };
        let repeat = |x: Tensor| {
            x.unsqueeze(2)?
                .broadcast_as((1, self.kv, self.heads / self.kv, len, self.dim))?
                .contiguous()?
                .reshape((1, self.heads, len, self.dim))
        };
        let rotate = |x: &Tensor| candle_nn::rotary_emb::rope_i_slow(x, &self.cos, &self.sin);
        for b in &self.blocks {
            let z = b.pre.forward_diff(&x)?;
            let project = |m: &Matrix, a: &Option<LowRank>| {
                let y = m.forward(&z)?;
                match a {
                    Some(a) => a.add(&z, &y),
                    None => Ok(y),
                }
            };
            let q = rotate(&split(project(&b.q, &b.qa)?, self.heads)?)?;
            let k = repeat(rotate(&split(b.k.forward(&z)?, self.kv)?)?)?;
            let v = repeat(split(project(&b.v, &b.va)?, self.kv)?)?;
            let scores = q
                .matmul(&k.t()?)?
                .affine((self.dim as f64).sqrt().recip(), 0.)?
                .broadcast_add(&mask)?;
            let att = ops::softmax(&scores, D::Minus1)?
                .matmul(&v)?
                .transpose(1, 2)?
                .reshape((len, self.heads * self.dim))?;
            x = (x + b.out.forward(&att)?)?;
            let z = b.post.forward_diff(&x)?;
            let gated = (ops::silu(&b.gate.forward(&z)?)? * b.up.forward(&z)?)?;
            x = (x + b.down.forward(&gated)?)?;
        }
        self.output.forward(&self.norm.forward_diff(&x)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Var};

    #[test]
    fn packed_weight_passes_the_dequantized_input_gradient() -> Result<()> {
        let cpu = &Device::Cpu;
        let w = Tensor::arange(0f32, 256., cpu)?
            .affine(0.01, -1.)?
            .reshape((4, 64))?;
        let matrix = Matrix(Arc::new(QTensor::quantize(&w, GgmlDType::Q4_0)?));
        let x = Var::ones((2, 64), DType::F32, cpu)?;
        let dy = Tensor::arange(0f32, 8., cpu)?.reshape((2, 4))?;
        let loss = (matrix.forward(&x)? * &dy)?.sum_all()?;
        let gradients = loss.backward()?;
        let actual = gradients.get(&x).context("missing input gradient")?;
        let expected = dy.matmul(&matrix.0.dequantize(cpu)?)?;
        assert!((actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()? < 1e-6);
        Ok(())
    }
}
