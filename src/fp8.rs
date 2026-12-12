//! Import DeepSeek block-scaled E4M3FN weights into the floating-point MLA backend.
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor, safetensors::Load};
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::{collections::HashMap, path::Path};

#[derive(Deserialize)]
pub struct Config {
    quant_method: String,
    fmt: Option<String>,
    activation_scheme: Option<String>,
    weight_block_size: [usize; 2],
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.quant_method == "fp8"
                && self
                    .activation_scheme
                    .as_deref()
                    .is_none_or(|s| s == "dynamic")
                && self.fmt.as_deref().is_none_or(|s| s == "e4m3")
                && self.weight_block_size.iter().all(|&n| n > 0),
            "expected block-scaled E4M3 FP8 checkpoint"
        );
        Ok(())
    }

    pub fn read_shard(
        &self,
        path: &Path,
        names: &mut Vec<String>,
    ) -> Result<HashMap<String, Tensor>> {
        let bytes = std::fs::read(path)?;
        let archive = SafeTensors::deserialize(&bytes)?;
        archive
            .tensors()
            .into_iter()
            .map(|(name, view)| {
                let tensor = if view.dtype() == Dtype::F8_E4M3 {
                    names.push(name.clone());
                    Tensor::from_slice(view.data(), view.shape(), &Device::Cpu)?
                } else {
                    view.load(&Device::Cpu)?
                };
                Ok((name, tensor))
            })
            .collect()
    }

    pub fn expand(&self, weights: &mut HashMap<String, Tensor>, names: Vec<String>) -> Result<()> {
        ensure!(!names.is_empty(), "FP8 config with no E4M3 tensors");
        let [bh, bw] = self.weight_block_size;
        // E4M3FN uses a finite top exponent except for the all-ones mantissa.
        let table: [f32; 256] = std::array::from_fn(|i| {
            let sign = if i & 128 != 0 { -1. } else { 1. };
            let exp = (i >> 3) & 15;
            let m = i & 7;
            sign * match (exp, m) {
                (15, 7) => f32::NAN,
                (0, _) => m as f32 / 512.,
                _ => (1. + m as f32 / 8.) * 2f32.powi(exp as i32 - 7),
            }
        });
        for name in names {
            let raw = weights.remove(&name).context("missing FP8 weight")?;
            let scale = weights
                .remove(&format!("{name}_scale_inv"))
                .with_context(|| format!("missing FP8 block scales for {name}"))?;
            ensure!(
                matches!(
                    scale.dtype(),
                    candle_core::DType::F32 | candle_core::DType::BF16 | candle_core::DType::F16
                ),
                "expected floating-point inverse block scales for {name}"
            );
            let dims = raw.dims();
            ensure!(
                dims.len() >= 2 && dims.iter().all(|&n| n > 0),
                "invalid FP8 dimensions for {name}"
            );
            let (rows, cols) = (dims[dims.len() - 2], dims[dims.len() - 1]);
            let (br, bc) = (rows.div_ceil(bh), cols.div_ceil(bw));
            let mut expected = dims.to_vec();
            expected[dims.len() - 2..].copy_from_slice(&[br, bc]);
            ensure!(scale.dims() == expected, "invalid scale shape for {name}");
            let scales = scale
                .to_dtype(candle_core::DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            ensure!(
                scales.iter().all(|s| s.is_finite() && *s >= 0.),
                "invalid block scale for {name}"
            );
            let data = raw.flatten_all()?.to_vec1::<u8>()?;
            let mut values = Vec::with_capacity(data.len());
            for (i, row) in data.chunks_exact(cols).enumerate() {
                let block = (i / rows * br + (i % rows) / bh) * bc;
                for (j, chunk) in row.chunks(bw).enumerate() {
                    values.extend(chunk.iter().map(|&v| table[v as usize] * scales[block + j]));
                }
            }
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "non-finite dequantized weights for {name}"
            );
            weights.insert(name, Tensor::from_vec(values, dims, &Device::Cpu)?);
        }
        Ok(())
    }
}
