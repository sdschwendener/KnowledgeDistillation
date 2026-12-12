use crate::quantized;
use crate::{check_ids, decoder, deepseek, loss, qwen35, vision};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor, safetensors};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap},
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Component, Path, PathBuf},
};
use tokenizers::Tokenizer;

#[derive(clap::Args)]
pub struct Train {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    data: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 128)]
    context: usize,
    #[arg(long, default_value_t = 1)]
    epochs: usize,
    #[arg(long, default_value_t = 0.0001)]
    learning_rate: f64,
    #[arg(long)]
    lora_rank: Option<usize>,
    #[arg(long, default_value_t = 8.)]
    lora_alpha: f64,
    #[arg(long, default_value_t = 2.)]
    temperature: f64,
    #[arg(long, default_value_t = 0.5)]
    hard_weight: f64,
    #[arg(long)]
    cuda: bool,
    /// Qwen3.5 weight precision. Defaults to BF16 on CUDA for LoRA and F32 otherwise.
    #[arg(long, value_enum)]
    dtype: Option<Precision>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum Precision {
    F32,
    Bf16,
}

enum Config {
    Dense(Box<decoder::Config>),
    Deepseek(Box<deepseek::Config>),
    Qwen35(Box<qwen35::Config>),
}

impl Config {
    fn fp8(&self) -> Option<&crate::fp8::Config> {
        match self {
            Self::Deepseek(c) => c.quantization_config.as_ref(),
            _ => None,
        }
    }
    fn vocab(&self) -> usize {
        match self {
            Self::Dense(config) => config.vocab_size,
            Self::Deepseek(c) => c.vocab_size,
            Self::Qwen35(text) => text.vocab_size,
        }
    }

    fn context(&self) -> usize {
        match self {
            Self::Dense(config) => config.max_position_embeddings,
            Self::Deepseek(c) => c.max_position_embeddings,
            Self::Qwen35(text) => text.max_position_embeddings,
        }
    }

    fn dtype(&self, precision: Option<Precision>, cuda: bool, default_bf16: bool) -> Result<DType> {
        let qwen = matches!(self, Self::Qwen35(_));
        match precision {
            Some(Precision::Bf16) => {
                ensure!(
                    qwen && cuda,
                    "BF16 compute requires Qwen3.5 and --cuda; CPU can load BF16 checkpoints with F32 compute"
                );
                Ok(DType::BF16)
            }
            Some(Precision::F32) => Ok(DType::F32),
            None if qwen && default_bf16 => Ok(DType::BF16),
            None => Ok(DType::F32),
        }
    }
}

enum Student {
    Dense(Box<decoder::Decoder>),
    Deepseek(Box<deepseek::Decoder>),
    Qwen35(Box<qwen35::Decoder>),
}

impl Student {
    fn new(
        config: &Config,
        base: VarBuilder,
        adapters: decoder::Adapter<'_>,
        context: usize,
        weights: &HashMap<String, Tensor>,
        with_images: bool,
    ) -> Result<Self> {
        Ok(match config {
            Config::Deepseek(c) => Self::Deepseek(Box::new(deepseek::Decoder::new(
                c, base, adapters, context, weights,
            )?)),
            Config::Dense(config) => Self::Dense(Box::new(decoder::Decoder::new(
                config, base, adapters, context,
            )?)),
            Config::Qwen35(text) => Self::Qwen35(Box::new(qwen35::Decoder::new(
                text,
                qwen_prefix(config, weights)?.context("missing Qwen3.5 checkpoint prefix")?,
                with_images,
                base,
                adapters,
                context,
            )?)),
        })
    }

    fn forward(&self, ids: &Tensor, image: Option<&vision::Input>) -> candle_core::Result<Tensor> {
        match self {
            Self::Dense(model) => model.forward(ids),
            Self::Deepseek(model) => model.forward(ids),
            Self::Qwen35(model) => model.forward(ids, image),
        }
    }

    fn merge_adapters(&self, weights: &mut HashMap<String, Tensor>) -> Result<()> {
        match self {
            Self::Dense(model) => model.merge_adapters(weights),
            Self::Deepseek(model) => model.merge(weights),
            Self::Qwen35(model) => model.merge_adapters(weights),
        }
    }
}

#[derive(Deserialize)]
struct WeightIndex {
    weight_map: HashMap<String, String>,
}

fn read_config(model: &Path) -> Result<Config> {
    let path = model.join("config.json");
    let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let mut value: serde_json::Value =
        serde_json::from_reader(file).with_context(|| format!("reading {}", path.display()))?;
    let result = (|| -> Result<_> {
        Ok(match value["model_type"].as_str() {
            Some("deepseek_v3" | "kimi_k2") => {
                let c: Box<deepseek::Config> = serde_json::from_value(value)?;
                if let Some(fp8) = &c.quantization_config {
                    fp8.validate()?;
                }
                Config::Deepseek(c)
            }
            Some("qwen3_5") => {
                // Transformers applies the outer flag when tying the LM head of a wrapped model.
                let tied = value["tie_word_embeddings"].as_bool().unwrap_or(false);
                let mut text: qwen35::Config = serde_json::from_value(value["text_config"].take())
                    .context("invalid Qwen3.5 text_config")?;
                text.tie_word_embeddings = tied;
                text.image_token_id = serde_json::from_value(value["image_token_id"].clone())?;
                text.vision = serde_json::from_value(value["vision_config"].take())?;
                Config::Qwen35(Box::new(text))
            }
            Some("qwen3_5_text") => Config::Qwen35(serde_json::from_value(value)?),
            _ => Config::Dense(serde_json::from_value(value)?),
        })
    })();
    result.with_context(|| format!("loading configuration from {}", path.display()))
}

fn qwen_prefix(config: &Config, weights: &HashMap<String, Tensor>) -> Result<Option<&'static str>> {
    if !matches!(config, Config::Qwen35(_)) {
        return Ok(None);
    }
    // Transformers releases can save even a standalone text config with the wrapped key names.
    match (
        weights.contains_key("model.embed_tokens.weight"),
        weights.contains_key("model.language_model.embed_tokens.weight"),
    ) {
        (true, false) => Ok(Some("model")),
        (false, true) => Ok(Some("model.language_model")),
        _ => anyhow::bail!("expected exactly one Qwen3.5 text embedding namespace"),
    }
}

fn read_weights(model: &Path, config: &Config) -> Result<HashMap<String, Tensor>> {
    let mut fp8_names = Vec::new();
    let mut read_shard = |path: &Path| -> Result<HashMap<String, Tensor>> {
        match config.fp8() {
            Some(f) => f.read_shard(path, &mut fp8_names),
            None => Ok(safetensors::load(path, &Device::Cpu)?),
        }
    };
    let mut weights = read_shards(model, &mut read_shard)?;
    if let Some(f) = config.fp8() {
        f.expand(&mut weights, fp8_names)?;
    }
    Ok(weights)
}

fn read_shards(
    model: &Path,
    read_shard: &mut impl FnMut(&Path) -> Result<HashMap<String, Tensor>>,
) -> Result<HashMap<String, Tensor>> {
    let index = model.join("model.safetensors.index.json");
    if !index.try_exists()? {
        return read_shard(&model.join("model.safetensors"));
    }
    let index: WeightIndex = serde_json::from_reader(File::open(index)?)?;
    let shards: BTreeSet<_> = index.weight_map.values().collect();
    ensure!(!shards.is_empty(), "checkpoint index contains no weights");
    let mut weights = HashMap::new();
    for shard in shards {
        let path = Path::new(shard);
        ensure!(
            matches!(
                path.components().collect::<Vec<_>>().as_slice(),
                [Component::Normal(_)]
            ),
            "invalid checkpoint shard path: {shard}"
        );
        for (name, tensor) in read_shard(&model.join(path))? {
            ensure!(
                index.weight_map.get(&name) == Some(shard),
                "unexpected tensor {name} in {shard}"
            );
            ensure!(
                weights.insert(name, tensor).is_none(),
                "duplicate tensor in checkpoint index"
            );
        }
    }
    ensure!(
        weights.len() == index.weight_map.len(),
        "checkpoint is missing indexed weights"
    );
    Ok(weights)
}

#[derive(Deserialize)]
struct Record {
    text: Option<String>,
    tokens: Option<Vec<u32>>,
    teacher_logits: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    images: Vec<vision::Image>,
}

struct Example {
    inputs: Tensor,
    targets: Tensor,
    teacher: Option<Tensor>,
    image: Option<vision::Input>,
    loss_rows: Option<Tensor>,
}

fn image_input(
    images: Vec<vision::Image>,
    tokens: &[u32],
    config: Option<&qwen35::Config>,
) -> Result<Option<vision::Input>> {
    let sentinel = config.and_then(|c| c.image_token_id);
    if images.is_empty() {
        ensure!(
            !sentinel.is_some_and(|id| tokens.contains(&id)),
            "image token requires matching image patches"
        );
        return Ok(None);
    }
    let sentinel = sentinel
        .context("image inputs require a wrapped Qwen3.5 checkpoint with image_token_id")?;
    let vision = config
        .and_then(|c| c.vision.as_ref())
        .context("missing vision configuration")?;
    Ok(Some(vision::Input::new(images, tokens, sentinel, vision)?))
}

fn read_examples(
    args: &Train,
    vocab: usize,
    device: &Device,
    config: Option<&qwen35::Config>,
) -> Result<Vec<Example>> {
    let mut tokenizer = None;
    let file = File::open(&args.data)?;
    let mut examples = Vec::new();
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let example = (|| -> Result<_> {
            let record: Record = serde_json::from_str(&line)?;
            let tokens = match (record.tokens, record.text) {
                (Some(tokens), None) => tokens,
                (None, Some(text)) => {
                    ensure!(
                        record.images.is_empty(),
                        "prepared images require token IDs"
                    );
                    ensure!(!args.model.is_file(), "GGUF training requires token IDs");
                    if tokenizer.is_none() {
                        let mut loaded = Tokenizer::from_file(args.model.join("tokenizer.json"))
                            .map_err(anyhow::Error::msg)?;
                        loaded.with_padding(None);
                        loaded.with_truncation(None).map_err(anyhow::Error::msg)?;
                        tokenizer = Some(loaded);
                    }
                    let encoded = tokenizer
                        .as_ref()
                        .unwrap()
                        .encode(text, true)
                        .map_err(anyhow::Error::msg)?;
                    encoded.get_ids().to_vec()
                }
                _ => anyhow::bail!("supply exactly one of tokens or text"),
            };
            ensure!(tokens.len() >= 2, "expected at least two tokens");
            let length = tokens.len() - 1;
            check_ids(&tokens[..length], vocab, args.context)?;
            ensure!(
                (tokens[length] as usize) < vocab,
                "target token outside vocabulary"
            );
            let teacher = record
                .teacher_logits
                .map(|rows| -> Result<_> {
                    ensure!(
                        rows.len() == length
                            && rows
                                .iter()
                                .all(|row| row.len() == vocab && row.iter().all(|x| x.is_finite())),
                        "invalid teacher logit shape or value"
                    );
                    Ok(Tensor::from_vec(
                        rows.into_iter().flatten().collect(),
                        (length, vocab),
                        device,
                    )?)
                })
                .transpose()?;
            let image = image_input(record.images, &tokens[..length], config)?;
            let sentinel = config.and_then(|c| c.image_token_id);
            ensure!(
                sentinel != Some(tokens[length]),
                "a training sequence cannot end inside an image"
            );
            let loss_rows = if image.is_some() {
                let ids: Vec<_> = tokens[1..]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &id)| (Some(id) != sentinel).then_some(i as u32))
                    .collect();
                ensure!(!ids.is_empty(), "image record has no text targets");
                Some(Tensor::new(ids.as_slice(), device)?)
            } else {
                None
            };
            Ok(Example {
                image,
                loss_rows,
                inputs: Tensor::new(&tokens[..length], device)?,
                targets: Tensor::new(&tokens[1..], device)?,
                teacher,
            })
        })()
        .with_context(|| format!("{}:{}", args.data.display(), index + 1))?;
        examples.push(example);
    }
    ensure!(!examples.is_empty(), "dataset is empty");
    Ok(examples)
}

fn validate(args: &Train) -> Result<()> {
    ensure!(
        args.epochs > 0 && args.learning_rate.is_finite() && args.learning_rate > 0.,
        "invalid epochs or learning rate"
    );
    ensure!(
        args.lora_rank != Some(0) && args.lora_alpha.is_finite() && args.lora_alpha > 0.,
        "invalid LoRA rank or alpha"
    );
    ensure!(
        args.temperature > 0.
            && args.temperature.powi(2).is_finite()
            && (0. ..=1.).contains(&args.hard_weight),
        "invalid temperature or hard weight"
    );
    ensure!(
        !args.output.try_exists()?,
        "output directory already exists"
    );
    Ok(())
}

pub fn train(args: Train) -> Result<()> {
    validate(&args)?;
    let config = read_config(&args.model)?;
    ensure!(
        (1..=config.context()).contains(&args.context),
        "context exceeds checkpoint limit"
    );
    let dtype = config.dtype(args.dtype, args.cuda, args.cuda && args.lora_rank.is_some())?;
    ensure!(
        dtype == DType::F32 || args.lora_rank.is_some(),
        "full fine-tuning requires F32"
    );
    let device = execution_device(args.cuda)?;
    let qwen = match &config {
        Config::Qwen35(c) => Some(c.as_ref()),
        _ => None,
    };
    let examples = read_examples(&args, config.vocab(), &Device::Cpu, qwen)?;
    // Load on the host. A wrapped checkpoint also contains vision and MTP tensors
    // that are carried through export without using accelerator memory.
    let mut weights = read_weights(&args.model, &config)?;
    let base_vars = VarMap::new();
    let adapters = VarMap::new();
    let vars = |map| VarBuilder::from_varmap(map, DType::F32, &device);
    let frozen = args.lora_rank.is_some();
    let base = if frozen {
        VarBuilder::from_tensors(weights.clone(), dtype, &device)
    } else {
        vars(&base_vars)
    };
    let student = Student::new(
        &config,
        base,
        args.lora_rank
            .map(|rank| (vars(&adapters), rank, args.lora_alpha)),
        args.context,
        &weights,
        examples.iter().any(|e| e.image.is_some()),
    )?;
    if !frozen {
        let store = base_vars.data().lock().unwrap();
        for (name, var) in store.iter() {
            let weight = weights
                .get(name)
                .with_context(|| format!("missing tensor {name}"))?;
            var.set(&weight.to_device(&device)?.to_dtype(DType::F32)?)?;
        }
    }
    let parameters = if frozen {
        adapters.all_vars()
    } else {
        base_vars.all_vars()
    };
    optimize(&args, &examples, parameters, &device, |ids, image| {
        student.forward(ids, image)
    })?;
    if frozen {
        student.merge_adapters(&mut weights)?;
    } else {
        for (name, var) in base_vars.data().lock().unwrap().iter() {
            weights.insert(
                name.clone(),
                var.as_tensor().detach().to_device(&Device::Cpu)?,
            );
        }
    }
    let tied = match &config {
        Config::Qwen35(c) => c.tie_word_embeddings,
        Config::Deepseek(c) => c.tie_word_embeddings,
        Config::Dense(c) => c.tied(),
    };
    if tied {
        // Avoid exporting a stale, redundant LM head from a tied checkpoint.
        weights.remove("lm_head.weight");
    }
    fs::create_dir(&args.output)?;
    let result = (|| -> Result<()> {
        ::safetensors::tensor::serialize_to_file(
            weights,
            &Some(HashMap::from([("format".to_owned(), "pt".to_owned())])),
            &args.output.join("model.safetensors"),
        )?;
        let cfg = args.model.join("config.json");
        let dest = args.output.join("config.json");
        if config.fp8().is_some() {
            let mut json: serde_json::Value = serde_json::from_reader(File::open(cfg)?)?;
            let object = json.as_object_mut().context("invalid checkpoint config")?;
            object.remove("quantization_config");
            object.remove("torch_dtype");
            object.insert("dtype".into(), "float32".into());
            serde_json::to_writer_pretty(File::create(dest)?, &json)?;
        } else {
            fs::copy(cfg, dest)?;
        }
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
            "tokenizer.model",
            "tiktoken.model",
            "vocab.json",
            "merges.txt",
            "chat_template.json",
            "chat_template.jinja",
            "preprocessor_config.json",
            "processor_config.json",
            "video_preprocessor_config.json",
        ] {
            let source = args.model.join(name);
            if source.is_file() {
                fs::copy(source, args.output.join(name))?;
            }
        }
        // Some publisher tokenizers and auto_map configurations refer to local
        // Python modules. Carry the files through without importing them.
        for entry in fs::read_dir(&args.model)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_file()
                && matches!(
                    path.extension().and_then(|s| s.to_str()),
                    Some("py" | "tiktoken")
                )
            {
                fs::copy(&path, args.output.join(entry.file_name()))?;
            }
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&args.output);
    }
    result
}

fn optimize(
    args: &Train,
    examples: &[Example],
    parameters: Vec<candle_core::Var>,
    device: &Device,
    forward: impl Fn(&Tensor, Option<&vision::Input>) -> candle_core::Result<Tensor>,
) -> Result<()> {
    let mut optimizer = AdamW::new(
        parameters,
        ParamsAdamW {
            lr: args.learning_rate,
            ..Default::default()
        },
    )?;
    for epoch in 1..=args.epochs {
        let mut total = 0.;
        for example in examples {
            let logits = forward(&example.inputs.to_device(device)?, example.image.as_ref())?;
            let select = |t: &Tensor| -> candle_core::Result<Tensor> {
                let t = t.to_device(device)?;
                match &example.loss_rows {
                    Some(rows) => t.index_select(&rows.to_device(device)?, 0),
                    None => Ok(t),
                }
            };
            let logits = select(&logits)?;
            let targets = select(&example.targets)?;
            let objective = match &example.teacher {
                Some(teacher) => loss(
                    &logits,
                    &select(teacher)?,
                    &targets,
                    args.temperature,
                    args.hard_weight,
                )?,
                None => candle_nn::loss::cross_entropy(&logits, &targets)?,
            };
            let value = objective.to_scalar::<f32>()?;
            ensure!(value.is_finite(), "non-finite loss in epoch {epoch}");
            optimizer.backward_step(&objective)?;
            total += f64::from(value);
        }
        println!("epoch {epoch}: loss {:.6}", total / examples.len() as f64);
    }
    Ok(())
}

fn execution_device(cuda: bool) -> Result<Device> {
    if cuda {
        Device::new_cuda(0).context("CUDA requires a CUDA-enabled build and an available device")
    } else {
        Ok(Device::Cpu)
    }
}

pub fn predict(
    model: &Path,
    tokens: &[u32],
    precision: Option<Precision>,
    cuda: bool,
) -> Result<()> {
    prediction(model, tokens, Vec::new(), precision, cuda)
}

pub fn predict_image(model: &Path, record: &Path, cuda: bool) -> Result<()> {
    let record: Record = serde_json::from_reader(File::open(record)?)?;
    ensure!(
        !record.images.is_empty() && record.text.is_none(),
        "expected one tokenized image record"
    );
    prediction(
        model,
        &record.tokens.context("missing image record tokens")?,
        record.images,
        None,
        cuda,
    )
}

fn prediction(
    model: &Path,
    tokens: &[u32],
    images: Vec<vision::Image>,
    precision: Option<Precision>,
    cuda: bool,
) -> Result<()> {
    let config = read_config(model)?;
    check_ids(tokens, config.vocab(), config.context())?;
    let dtype = config.dtype(precision, cuda, cuda)?;
    let device = execution_device(cuda)?;
    let weights = read_weights(model, &config)?;

    let base = VarBuilder::from_tensors(weights.clone(), dtype, &device);
    let image = image_input(
        images,
        tokens,
        match &config {
            Config::Qwen35(c) => Some(c.as_ref()),
            _ => None,
        },
    )?;
    let student = Student::new(&config, base, None, tokens.len(), &weights, image.is_some())?;
    let logits = student
        .forward(&Tensor::new(tokens, &device)?, image.as_ref())?
        .get(tokens.len() - 1)?
        .to_vec1::<f32>()?;
    ensure!(
        logits.iter().all(|x| x.is_finite()),
        "non-finite prediction"
    );
    println!("{}", serde_json::to_string(&logits)?);
    Ok(())
}

pub fn train_gguf(args: Train) -> Result<()> {
    validate(&args)?;
    ensure!(
        !args.cuda && !matches!(args.dtype, Some(Precision::Bf16)),
        "GGUF LoRA uses F32 activations on CPU"
    );
    let rank = args
        .lora_rank
        .context("GGUF training requires --lora-rank")?;
    let adapters = VarMap::new();
    let device = &Device::Cpu;
    let vb = VarBuilder::from_varmap(&adapters, DType::F32, device);
    let model =
        quantized::Decoder::load(&args.model, args.context, Some((vb, rank, args.lora_alpha)))?;
    let examples = read_examples(&args, model.vocab, device, None)?;
    let config = quantized::AdapterConfig {
        rank,
        alpha: args.lora_alpha,
        base_sha256: quantized::digest(&args.model)?,
    };
    optimize(&args, &examples, adapters.all_vars(), device, |ids, _| {
        model.forward(ids)
    })?;
    fs::create_dir(&args.output)?;
    let result = (|| -> Result<()> {
        adapters.save(args.output.join("adapter.safetensors"))?;
        serde_json::to_writer_pretty(
            File::create(args.output.join("adapter_config.json"))?,
            &config,
        )?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&args.output);
    }
    result
}

pub fn predict_gguf(path: &Path, adapter: Option<&Path>, tokens: &[u32]) -> Result<()> {
    let device = &Device::Cpu;
    let adapter = adapter
        .map(|dir| -> Result<_> {
            let c: quantized::AdapterConfig =
                serde_json::from_reader(File::open(dir.join("adapter_config.json"))?)?;
            ensure!(
                c.rank > 0
                    && c.alpha > 0.
                    && c.alpha.is_finite()
                    && c.base_sha256 == quantized::digest(path)?,
                "invalid adapter or GGUF base SHA-256 mismatch"
            );
            let w = safetensors::load(dir.join("adapter.safetensors"), device)?;
            Ok((
                VarBuilder::from_tensors(w, DType::F32, device),
                c.rank,
                c.alpha,
            ))
        })
        .transpose()?;
    let model = quantized::Decoder::load(path, tokens.len(), adapter)?;
    check_ids(tokens, model.vocab, tokens.len())?;
    let logits = model
        .forward(&Tensor::new(tokens, device)?)?
        .get(tokens.len() - 1)?
        .to_vec1::<f32>()?;
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite prediction"
    );
    println!("{}", serde_json::to_string(&logits)?);
    Ok(())
}
