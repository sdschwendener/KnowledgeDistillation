mod decoder;
mod deepseek;
mod fp8;
mod gguf;
mod model;
mod pretrained;
mod quantized;
mod qwen35;
mod vision;

use anyhow::{Context, Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use clap::{Parser, Subcommand};
use model::{Config, Student};
use serde::Deserialize;
use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(about = "Distill next-token teacher logits into a Rust causal transformer")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Train(Train),
    /// Generate JSONL text with a llama.cpp GGUF teacher.
    GenerateText(gguf::Generate),
    /// Cache raw next-token logits from a local HF or Llama GGUF teacher.
    CacheTeacher(pretrained::Cache),
    /// Export a Hugging Face checkpoint with the llama.cpp converter.
    ExportGguf {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        converter: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Distill into a locally available Hugging Face SafeTensors student.
    TrainHf(pretrained::Train),
    /// Train LoRA adapters on a frozen GGUF Llama student using token-ID records.
    TrainGguf(pretrained::Train),
    /// Print next-token logits from a GGUF Llama base and optional adapter directory.
    PredictGguf {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        adapter: Option<PathBuf>,
        #[arg(required = true, value_delimiter = ',')]
        tokens: Vec<u32>,
    },
    /// Print next-token logits from a locally available Hugging Face student.
    PredictHf {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_enum)]
        dtype: Option<pretrained::Precision>,
        #[arg(long)]
        cuda: bool,
        #[arg(required = true, value_delimiter = ',')]
        tokens: Vec<u32>,
    },
    /// Print next-token logits for one prepared Qwen3.5 image record.
    PredictImage {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        record: PathBuf,
        #[arg(long)]
        cuda: bool,
    },
    /// Print the next-token logits for an input prefix.
    Predict {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(required = true, value_delimiter = ',')]
        tokens: Vec<u32>,
    },
}

#[derive(clap::Args)]
struct Train {
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    output: PathBuf,
    /// Initialize from base weights of a compatible checkpoint.
    #[arg(long)]
    base: Option<PathBuf>,
    #[arg(long)]
    vocab: usize,
    #[arg(long, default_value_t = 32)]
    width: usize,
    #[arg(long, default_value_t = 128)]
    context: usize,
    #[arg(long)]
    lora_rank: Option<usize>,
    #[arg(long, default_value_t = 8.)]
    lora_alpha: f64,
    #[arg(long, default_value_t = 10)]
    epochs: usize,
    #[arg(long, default_value_t = 0.003)]
    learning_rate: f64,
    #[arg(long, default_value_t = 2.)]
    temperature: f64,
    /// Weight of the supervised cross-entropy term.
    #[arg(long, default_value_t = 0.5)]
    hard_weight: f64,
}

#[derive(Deserialize)]
struct Example {
    tokens: Vec<u32>,
    teacher_logits: Vec<Vec<f32>>,
}

fn check_ids(ids: &[u32], vocab: usize, context: usize) -> Result<()> {
    ensure!(
        !ids.is_empty() && ids.len() <= context,
        "expected 1 to {context} input tokens"
    );
    ensure!(
        ids.iter().all(|&id| (id as usize) < vocab),
        "token ID outside vocabulary"
    );
    Ok(())
}

fn read_examples(path: &Path, config: Config) -> Result<Vec<(Tensor, Tensor, Tensor)>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    BufReader::new(file)
        .lines()
        .enumerate()
        .filter_map(|(index, line)| match line {
            Ok(line) if line.trim().is_empty() => None,
            line => Some((index, line)),
        })
        .map(|(index, line)| {
            let parse = || -> Result<_> {
                let example: Example = serde_json::from_str(&line?)?;
                ensure!(example.tokens.len() >= 2, "expected at least two tokens");
                let (targets, inputs) = example.tokens.split_last().unwrap();
                check_ids(inputs, config.vocab, config.context)?;
                ensure!(
                    (*targets as usize) < config.vocab,
                    "target token ID outside vocabulary"
                );
                ensure!(
                    example.teacher_logits.len() == inputs.len()
                        && example
                            .teacher_logits
                            .iter()
                            .all(|row| row.len() == config.vocab
                                && row.iter().all(|value| value.is_finite())),
                    "expected one finite vocabulary-sized logit row per next-token target"
                );
                let device = &Device::Cpu;
                let shape = (inputs.len(), config.vocab);
                Ok((
                    Tensor::new(inputs, device)?,
                    Tensor::new(&example.tokens[1..], device)?,
                    Tensor::from_vec(
                        example.teacher_logits.into_iter().flatten().collect(),
                        shape,
                        device,
                    )?,
                ))
            };
            parse().with_context(|| format!("{}:{}", path.display(), index + 1))
        })
        .collect()
}

fn valid_scale(value: f64) -> bool {
    let value = value as f32;
    value.is_finite() && value > 0.
}

fn loss(
    student: &Tensor,
    teacher: &Tensor,
    teacher_ids: Option<&Tensor>,
    targets: &Tensor,
    temperature: f64,
    hard: f64,
) -> Result<Tensor> {
    if hard == 1. {
        return Ok(candle_nn::loss::cross_entropy(student, targets)?);
    }
    let student_log =
        candle_nn::ops::log_softmax(&student.affine(1. / temperature, 0.)?, D::Minus1)?;
    // The student still competes with the entire vocabulary for top-k targets.
    let student_log = match teacher_ids {
        Some(ids) => student_log.gather(ids, D::Minus1)?,
        None => student_log,
    };
    let teacher_log =
        candle_nn::ops::log_softmax(&teacher.affine(1. / temperature, 0.)?, D::Minus1)?;
    let kl = (teacher_log.exp()? * (teacher_log - student_log)?)?
        .sum(D::Minus1)?
        .mean_all()?;
    let soft = kl.affine((1. - hard) * temperature * temperature, 0.)?;
    if hard == 0. {
        return Ok(soft);
    }
    let supervised = candle_nn::loss::cross_entropy(student, targets)?.affine(hard, 0.)?;
    Ok((soft + supervised)?)
}

fn config_at(dir: &Path) -> Result<Config> {
    let path = dir.join("config.json");
    Ok(serde_json::from_reader(
        File::open(&path).with_context(|| format!("opening {}", path.display()))?,
    )?)
}

fn build(config: Config, base: &VarMap, adapters: &VarMap) -> Result<Student> {
    let builder = |vars| VarBuilder::from_varmap(vars, DType::F32, &Device::Cpu);
    Ok(Student::new(
        config,
        builder(base),
        config.rank.map(|_| builder(adapters)),
    )?)
}

fn check_weight(name: &str, weight: &Tensor) -> Result<()> {
    if weight.dtype().is_float() && weight.elem_count() > 0 {
        // Check the final stored precision, including any overflow during LoRA merge.
        let chunks = weight.elem_count().div_ceil(1024 * 1024);
        for part in weight.detach().flatten_all()?.chunk(chunks, 0)? {
            let finite = part
                .abs()?
                .lt(f64::INFINITY)?
                .min_all()?
                .to_scalar::<u8>()?;
            ensure!(finite == 1, "non-finite checkpoint weight {name}");
        }
    }
    Ok(())
}

fn save_vars(vars: &VarMap, path: PathBuf) -> Result<()> {
    for (name, var) in vars.data().lock().unwrap().iter() {
        check_weight(name, var)?;
    }
    Ok(vars.save(path)?)
}

fn save_checkpoint(output: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let name = output.file_name().context("invalid output directory")?;
    let staging = output.with_file_name(format!(
        ".{}.{}.tmp",
        name.to_string_lossy(),
        std::process::id()
    ));
    fs::create_dir(&staging).with_context(|| format!("creating {}", staging.display()))?;
    let result = write(&staging).and_then(|()| {
        ensure!(!output.try_exists()?, "output directory already exists");
        Ok(fs::rename(&staging, output)?)
    });
    if result.is_err() {
        let _ = fs::remove_dir_all(staging);
    }
    result
}

fn train(args: Train) -> Result<()> {
    let config = Config {
        vocab: args.vocab,
        width: args.width,
        context: args.context,
        rank: args.lora_rank,
        alpha: args.lora_alpha,
    };
    ensure!(
        config.vocab >= 2
            && config.width >= 2
            && config.width <= usize::MAX / 4
            && (1..=u32::MAX as usize).contains(&config.context),
        "invalid model dimensions"
    );
    ensure!(
        config
            .rank
            .is_none_or(|rank| (1..=config.width).contains(&rank)),
        "LoRA rank must be between 1 and model width"
    );
    ensure!(
        valid_scale(config.alpha / config.rank.unwrap_or(1) as f64),
        "LoRA scale must be finite and positive in F32"
    );
    ensure!(
        args.epochs > 0 && valid_scale(args.learning_rate),
        "epochs and learning rate must be positive and finite"
    );
    ensure!(
        args.temperature > 0. && valid_scale(args.temperature.powi(2)),
        "invalid temperature"
    );
    ensure!(
        (0. ..=1.).contains(&args.hard_weight),
        "hard weight must be between 0 and 1"
    );
    ensure!(
        config.rank.is_none() || args.base.is_some(),
        "LoRA requires --base with compatible student weights"
    );
    ensure!(
        !args.output.try_exists()?,
        "output checkpoint directory already exists"
    );

    let examples = read_examples(&args.data, config)?;
    ensure!(!examples.is_empty(), "dataset is empty");
    let mut base = VarMap::new();
    let adapters = VarMap::new();
    let student = build(config, &base, &adapters)?;
    if let Some(path) = args.base {
        let source = config_at(&path)?;
        ensure!(
            source.vocab == config.vocab
                && source.width == config.width
                && source.context == config.context,
            "base checkpoint dimensions do not match"
        );
        base.load(path.join("base.safetensors"))?;
    }
    let vars = if config.rank.is_some() {
        adapters.all_vars()
    } else {
        base.all_vars()
    };
    let mut optimizer = AdamW::new(
        vars,
        ParamsAdamW {
            lr: args.learning_rate,
            ..Default::default()
        },
    )?;
    for epoch in 1..=args.epochs {
        let mut total = 0_f64;
        for (inputs, targets, teacher) in &examples {
            let loss = loss(
                &student.forward(inputs)?,
                teacher,
                None,
                targets,
                args.temperature,
                args.hard_weight,
            )?;
            let value = loss.to_scalar::<f32>()?;
            ensure!(value.is_finite(), "non-finite loss in epoch {epoch}");
            optimizer.backward_step(&loss)?;
            total += f64::from(value);
        }
        println!("epoch {epoch}: loss {:.6}", total / examples.len() as f64);
    }

    save_checkpoint(&args.output, |dir| {
        save_vars(&base, dir.join("base.safetensors"))?;
        if config.rank.is_some() {
            save_vars(&adapters, dir.join("adapter.safetensors"))?;
        }
        serde_json::to_writer_pretty(File::create(dir.join("config.json"))?, &config)?;
        Ok(())
    })
}

fn predict(checkpoint: &Path, tokens: &[u32]) -> Result<()> {
    let config = config_at(checkpoint)?;
    check_ids(tokens, config.vocab, config.context)?;
    let mut base = VarMap::new();
    let mut adapters = VarMap::new();
    let student = build(config, &base, &adapters)?;
    base.load(checkpoint.join("base.safetensors"))?;
    if config.rank.is_some() {
        adapters.load(checkpoint.join("adapter.safetensors"))?;
    }
    let inputs = Tensor::new(tokens, &Device::Cpu)?;
    let logits = student
        .forward(&inputs)?
        .get(tokens.len() - 1)?
        .to_vec1::<f32>()?;
    ensure!(
        logits.iter().all(|value| value.is_finite()),
        "prediction contains non-finite logits"
    );
    println!("{}", serde_json::to_string(&logits)?);
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Train(args) => train(args),
        Command::GenerateText(args) => gguf::generate(args),
        Command::CacheTeacher(args) => pretrained::cache_teacher(args),
        Command::ExportGguf {
            model,
            converter,
            output,
        } => gguf::export(&model, &converter, &output),
        Command::TrainGguf(args) => pretrained::train_gguf(args),
        Command::PredictGguf {
            model,
            adapter,
            tokens,
        } => pretrained::predict_gguf(&model, adapter.as_deref(), &tokens),
        Command::TrainHf(args) => pretrained::train(args),
        Command::PredictHf {
            model,
            tokens,
            dtype,
            cuda,
        } => pretrained::predict(&model, &tokens, dtype, cuda),
        Command::PredictImage {
            model,
            record,
            cuda,
        } => pretrained::predict_image(&model, &record, cuda),
        Command::Predict { checkpoint, tokens } => predict(&checkpoint, &tokens),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_non_finite_checkpoint_weights() -> Result<()> {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let weight = Tensor::new(&[1., value, 2.], &Device::Cpu)?;
            assert!(check_weight("projection", &weight).is_err());
        }
        Ok(())
    }

    #[test]
    fn soft_loss_is_zero_for_matching_logits() -> Result<()> {
        let logits = Tensor::new(&[[1_f32, -1., 0.], [-1., 0., 1.]], &Device::Cpu)?;
        let targets = Tensor::new(&[0_u32, 2], &Device::Cpu)?;
        let matching = loss(&logits, &logits, None, &targets, 2., 0.)?.to_scalar::<f32>()?;
        let mismatched =
            loss(&logits.neg()?, &logits, None, &targets, 2., 0.)?.to_scalar::<f32>()?;
        assert!(matching.abs() < 1e-6);
        assert!(mismatched > 0.1);
        Ok(())
    }

    #[test]
    fn future_tokens_do_not_affect_prefix_logits() -> Result<()> {
        let config = Config {
            vocab: 4,
            width: 8,
            context: 8,
            rank: None,
            alpha: 8.,
        };
        let student = build(config, &VarMap::new(), &VarMap::new())?;
        let prefix = Tensor::new(&[0_u32, 1], &Device::Cpu)?;
        let sequence = Tensor::new(&[0_u32, 1, 2, 3], &Device::Cpu)?;
        let difference =
            (student.forward(&prefix)? - student.forward(&sequence)?.narrow(0, 0, 2)?)?;
        assert!(difference.abs()?.max_all()?.to_scalar::<f32>()? < 1e-5);
        Ok(())
    }

    #[test]
    fn lora_step_changes_predictions_and_keeps_base_weights_fixed() -> Result<()> {
        let config = Config {
            vocab: 4,
            width: 8,
            context: 8,
            rank: Some(2),
            alpha: 4.,
        };
        let base = VarMap::new();
        let adapters = VarMap::new();
        let student = build(config, &base, &adapters)?;
        let vars = base.all_vars();
        let before: Vec<_> = vars
            .iter()
            .map(|var| var.copy())
            .collect::<candle_core::Result<_>>()?;
        let inputs = Tensor::new(&[0_u32, 1], &Device::Cpu)?;
        let targets = Tensor::new(&[1_u32, 2], &Device::Cpu)?;
        let initial = student.forward(&inputs)?;
        let mut optimizer = AdamW::new_lr(adapters.all_vars(), 0.01)?;
        optimizer.backward_step(&candle_nn::loss::cross_entropy(&initial, &targets)?)?;
        let difference = (initial - student.forward(&inputs)?)?;
        assert!(difference.abs()?.max_all()?.to_scalar::<f32>()? > 1e-5);
        for (initial, current) in before.iter().zip(vars.iter()) {
            assert_eq!(
                (initial - current.as_tensor())?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?,
                0.
            );
        }
        Ok(())
    }
}
