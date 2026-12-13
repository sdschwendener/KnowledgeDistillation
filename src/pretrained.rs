use crate::quantized;
use crate::{check_ids, decoder, deepseek, loss, qwen35, valid_scale, vision};
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor, safetensors};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Component, Path, PathBuf},
};
use tokenizers::Tokenizer;

#[derive(clap::Args)]
pub struct Train {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    data: PathBuf,
    /// Report held-out next-token cross-entropy before training and after each epoch.
    #[arg(long)]
    validation_data: Option<PathBuf>,
    /// Verify the teacher's tokenizer.json token-to-ID mapping against the student.
    #[arg(long)]
    teacher_tokenizer: Option<PathBuf>,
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
    /// Cross-entropy weight. Defaults to 0.5 with teacher logits and 1 without.
    #[arg(long)]
    hard_weight: Option<f64>,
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
    fn qwen(&self) -> Option<&qwen35::Config> {
        match self {
            Self::Qwen35(c) => Some(c),
            _ => None,
        }
    }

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
    prompt_bytes: Option<usize>,
    loss_start: Option<usize>,
    teacher_logits: Option<Vec<Vec<f32>>>,
    teacher_token_ids: Option<Vec<Vec<u32>>>,
    #[serde(default)]
    images: Vec<vision::Image>,
}

struct Example {
    tokens: Vec<u32>,
    loss_start: usize,
    teacher: Option<(Tensor, Option<Tensor>)>,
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
    model: &Path,
    context: usize,
    data: &Path,
    vocab: usize,
    config: Option<&qwen35::Config>,
    mut process: impl FnMut(Example) -> Result<()>,
) -> Result<()> {
    let device = &Device::Cpu;
    let mut tokenizer = None;
    let file = File::open(data).with_context(|| format!("opening {}", data.display()))?;
    let mut empty = true;
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        (|| -> Result<_> {
            let record: Record = serde_json::from_str(&line)?;
            drop(line);
            ensure!(
                record.teacher_token_ids.is_none() || record.teacher_logits.is_some(),
                "teacher_token_ids requires teacher_logits"
            );
            ensure!(
                record.prompt_bytes.is_none()
                    || (record.text.is_some() && record.loss_start.is_none()),
                "prompt_bytes requires text and cannot be combined with loss_start"
            );
            let mut first_target = record.loss_start.unwrap_or(1);
            let tokens = match (record.tokens, record.text) {
                (Some(tokens), None) => tokens,
                (None, Some(text)) => {
                    ensure!(
                        record.images.is_empty(),
                        "prepared images require token IDs"
                    );
                    ensure!(!model.is_file(), "GGUF requires token IDs");
                    if tokenizer.is_none() {
                        let mut loaded = Tokenizer::from_file(model.join("tokenizer.json"))
                            .map_err(anyhow::Error::msg)?;
                        loaded.with_padding(None);
                        loaded.with_truncation(None).map_err(anyhow::Error::msg)?;
                        tokenizer = Some(loaded);
                    }
                    let encoded = tokenizer
                        .as_ref()
                        .unwrap()
                        .encode(text.as_str(), true)
                        .map_err(anyhow::Error::msg)?;
                    if let Some(boundary) = record.prompt_bytes {
                        ensure!(
                            text.is_char_boundary(boundary),
                            "invalid prompt byte boundary"
                        );
                        // Tokenize once so subwords spanning the boundary keep their original IDs.
                        first_target = encoded
                            .get_offsets()
                            .iter()
                            .position(|&(_, end)| end > boundary)
                            .context("no completion tokens")?
                            .max(1);
                    }
                    encoded.get_ids().to_vec()
                }
                _ => anyhow::bail!("supply exactly one of tokens or text"),
            };
            ensure!(tokens.len() >= 2, "expected at least two tokens");
            let length = tokens.len() - 1;
            ensure!(
                (1..=length).contains(&first_target),
                "loss_start must be between 1 and {length}"
            );
            check_ids(&tokens[..length], vocab, context)?;
            ensure!(
                (tokens[length] as usize) < vocab,
                "target token outside vocabulary"
            );
            let teacher = record
                .teacher_logits
                .map(|rows| -> Result<_> {
                    let mut width = vocab;
                    let mut ids = None;
                    if let Some(indices) = record.teacher_token_ids {
                        width = indices.first().map_or(0, Vec::len);
                        ensure!(
                            (1..=vocab).contains(&width) && indices.len() == length,
                            "invalid teacher_token_ids shape"
                        );
                        let mut seen = HashSet::with_capacity(width);
                        for row in &indices {
                            seen.clear();
                            ensure!(
                                row.len() == width
                                    && row
                                        .iter()
                                        .all(|&id| (id as usize) < vocab && seen.insert(id)),
                                "expected distinct, in-range teacher token IDs per row"
                            );
                        }
                        ids = Some(Tensor::new(indices, device)?);
                    }
                    ensure!(
                        rows.len() == length
                            && rows
                                .iter()
                                .all(|row| row.len() == width && row.iter().all(|x| x.is_finite())),
                        "invalid teacher logit shape or value"
                    );
                    Ok((Tensor::new(rows, device)?, ids))
                })
                .transpose()?;
            let image = image_input(record.images, &tokens[..length], config)?;
            let sentinel = config.and_then(|c| c.image_token_id);
            ensure!(
                sentinel != Some(tokens[length]),
                "a training sequence cannot end inside an image"
            );
            let loss_rows = if image.is_some() || first_target > 1 {
                let ids: Vec<_> = tokens[1..]
                    .iter()
                    .enumerate()
                    .skip(first_target - 1)
                    .filter_map(|(i, &id)| (Some(id) != sentinel).then_some(i as u32))
                    .collect();
                ensure!(!ids.is_empty(), "record has no text targets");
                Some(Tensor::new(ids.as_slice(), device)?)
            } else {
                None
            };
            Ok(Example {
                image,
                loss_rows,
                tokens,
                loss_start: first_target,
                teacher,
            })
        })()
        .and_then(&mut process)
        .with_context(|| format!("{}:{}", data.display(), index + 1))?;
        empty = false;
    }
    ensure!(!empty, "empty dataset: {}", data.display());
    Ok(())
}

#[derive(clap::Args)]
pub struct Cache {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    data: PathBuf,
    /// New directory for teacher.jsonl and the HF tokenizer when available.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 128)]
    context: usize,
    /// Retain only the highest-scoring K tokens per target. Defaults to all logits.
    #[arg(long)]
    top_k: Option<usize>,
}

#[derive(serde::Serialize)]
struct Cached {
    tokens: Vec<u32>,
    loss_start: usize,
    teacher_logits: Vec<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    teacher_token_ids: Option<Vec<Vec<u32>>>,
}

pub fn cache_teacher(args: Cache) -> Result<()> {
    ensure!(
        !args.output.try_exists()?,
        "output directory already exists"
    );
    let cpu = &Device::Cpu;
    let cache = |vocab, qwen, forward: &dyn Fn(&Tensor) -> candle_core::Result<Tensor>| {
        ensure!(
            args.top_k.is_none_or(|k| (1..=vocab).contains(&k)),
            "top-k must be between 1 and {vocab}"
        );
        crate::save_checkpoint(&args.output, |dir| {
            let mut out = BufWriter::new(File::create(dir.join("teacher.jsonl"))?);
            let tokenizer = args.model.join("tokenizer.json");
            if tokenizer.is_file() {
                fs::copy(tokenizer, dir.join("tokenizer.json"))?;
            }
            let write = |example: Example| -> Result<()> {
                ensure!(
                    example.image.is_none() && example.teacher.is_none(),
                    "cache input requires text or tokens without images or teacher logits"
                );
                let tokens = example.tokens;
                let inputs = Tensor::new(&tokens[..tokens.len() - 1], cpu)?;
                let logits = forward(&inputs)?;
                crate::check_weight("teacher logits", &logits)?;
                let (scores, ids) = match args.top_k {
                    Some(k) => {
                        let ids = logits
                            .arg_sort_last_dim(false)?
                            .narrow(1, 0, k)?
                            .contiguous()?;
                        (logits.gather(&ids, 1)?, Some(ids.to_vec2()?))
                    }
                    None => (logits, None),
                };
                let row = Cached {
                    tokens,
                    loss_start: example.loss_start,
                    teacher_logits: scores.to_vec2()?,
                    teacher_token_ids: ids,
                };
                serde_json::to_writer(&mut out, &row)?;
                Ok(writeln!(out)?)
            };
            read_examples(&args.model, args.context, &args.data, vocab, qwen, write)?;
            Ok(out.flush()?)
        })
    };
    if args.model.is_file() {
        let model = quantized::Decoder::load(&args.model, args.context, None)?;
        return cache(model.vocab, None, &|ids| model.forward(ids));
    }
    let config = read_config(&args.model)?;
    let weights = read_weights(&args.model, &config)?;
    let base = VarBuilder::from_tensors(weights.clone(), DType::F32, cpu);
    let model = Student::new(&config, base, None, args.context, &weights, false)?;
    cache(config.vocab(), config.qwen(), &|ids| {
        model.forward(ids, None)
    })
}

fn validate(args: &Train) -> Result<()> {
    ensure!(
        args.epochs > 0 && valid_scale(args.learning_rate),
        "invalid epochs or learning rate"
    );
    ensure!(
        args.lora_rank != Some(0)
            && valid_scale(args.lora_alpha / args.lora_rank.unwrap_or(1) as f64),
        "invalid LoRA rank or alpha"
    );
    ensure!(
        args.temperature > 0.
            && valid_scale(args.temperature.powi(2))
            && args.hard_weight.is_none_or(|w| (0. ..=1.).contains(&w)),
        "invalid temperature or hard weight"
    );
    ensure!(
        !args.output.try_exists()?,
        "output directory already exists"
    );
    if let Some(path) = &args.teacher_tokenizer {
        let load = |path: &Path| Tokenizer::from_file(path).map_err(anyhow::Error::msg);
        let teacher = load(path)?.get_vocab(true);
        let student = if args.model.is_dir() {
            load(&args.model.join("tokenizer.json"))?.get_vocab(true)
        } else {
            let mut file = BufReader::new(File::open(&args.model)?);
            let gguf = candle_core::quantized::gguf_file::Content::read(&mut file)?;
            gguf.metadata
                .get("tokenizer.ggml.tokens")
                .context("missing GGUF tokenizer vocabulary")?
                .to_vec()?
                .iter()
                .enumerate()
                .map(|(id, token)| Ok((token.to_string()?.clone(), id as u32)))
                .collect::<candle_core::Result<HashMap<_, _>>>()?
        };
        ensure!(teacher == student, "teacher and student token IDs differ");
    }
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
    let qwen = config.qwen();
    // A mixed dataset needs the vision tower even if its first record is text.
    let mut with_images = false;
    if qwen.is_some_and(|c| c.vision.is_some()) {
        for data in std::iter::once(&args.data).chain(&args.validation_data) {
            read_examples(
                &args.model,
                args.context,
                data,
                config.vocab(),
                qwen,
                |example| {
                    with_images |= example.image.is_some();
                    Ok(())
                },
            )?;
        }
    }
    // Keep unused vision and MTP weights on the host for export.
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
        with_images,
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
    optimize(
        &args,
        config.vocab(),
        qwen,
        parameters,
        &device,
        |ids, image| student.forward(ids, image),
    )?;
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
    crate::save_checkpoint(&args.output, |dir| {
        for (name, weight) in &weights {
            crate::check_weight(name, weight)?;
        }
        ::safetensors::tensor::serialize_to_file(
            weights,
            &Some(HashMap::from([("format".to_owned(), "pt".to_owned())])),
            &dir.join("model.safetensors"),
        )?;
        let cfg = args.model.join("config.json");
        let dest = dir.join("config.json");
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
                fs::copy(source, dir.join(name))?;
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
                fs::copy(&path, dir.join(entry.file_name()))?;
            }
        }
        Ok(())
    })
}

fn optimize(
    args: &Train,
    vocab: usize,
    config: Option<&qwen35::Config>,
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
    let mut pass = |data: &Path, training: bool| -> Result<f64> {
        let mut total = 0.;
        let mut count = 0;
        read_examples(&args.model, args.context, data, vocab, config, |example| {
            ensure!(
                !training || example.teacher.is_some() || args.hard_weight.is_none_or(|w| w == 1.),
                "--hard-weight below 1 requires teacher_logits on every training record"
            );
            let inputs = &example.tokens[..example.tokens.len() - 1];
            let logits = forward(&Tensor::new(inputs, device)?, example.image.as_ref())?;
            let select = |t: &Tensor| -> candle_core::Result<Tensor> {
                let t = t.to_device(device)?;
                match &example.loss_rows {
                    Some(rows) => t.index_select(&rows.to_device(device)?, 0),
                    None => Ok(t),
                }
            };
            let logits = select(&logits)?;
            let targets = select(&Tensor::new(&example.tokens[1..], device)?)?;
            let objective = match &example.teacher {
                Some((teacher, ids)) if training && args.hard_weight != Some(1.) => loss(
                    &logits,
                    &select(teacher)?,
                    ids.as_ref().map(select).transpose()?.as_ref(),
                    &targets,
                    args.temperature,
                    args.hard_weight.unwrap_or(0.5),
                )?,
                _ => candle_nn::loss::cross_entropy(&logits, &targets)?,
            };
            let value = objective.to_scalar::<f32>()?;
            ensure!(value.is_finite(), "non-finite loss");
            if training {
                optimizer.backward_step(&objective)?;
            }
            let weight = if training { 1 } else { targets.elem_count() };
            total += f64::from(value) * weight as f64;
            count += weight;
            Ok(())
        })?;
        Ok(total / count as f64)
    };
    for epoch in 0..=args.epochs {
        if epoch > 0 {
            println!("epoch {epoch}: loss {:.6}", pass(&args.data, true)?);
        }
        if let Some(data) = &args.validation_data {
            println!("epoch {epoch}: validation CE {:.6}", pass(data, false)?);
        }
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
    let image = image_input(images, tokens, config.qwen())?;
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
    let config = quantized::AdapterConfig {
        rank,
        alpha: args.lora_alpha,
        base_sha256: quantized::digest(&args.model)?,
    };
    optimize(
        &args,
        model.vocab,
        None,
        adapters.all_vars(),
        device,
        |ids, _| model.forward(ids),
    )?;
    crate::save_checkpoint(&args.output, |dir| {
        crate::save_vars(&adapters, dir.join("adapter.safetensors"))?;
        serde_json::to_writer_pretty(File::create(dir.join("adapter_config.json"))?, &config)?;
        Ok(())
    })
}

pub fn predict_gguf(path: &Path, adapter: Option<&Path>, tokens: &[u32]) -> Result<()> {
    let device = &Device::Cpu;
    let adapter = adapter
        .map(|dir| -> Result<_> {
            let c: quantized::AdapterConfig =
                serde_json::from_reader(File::open(dir.join("adapter_config.json"))?)?;
            ensure!(
                c.rank > 0
                    && valid_scale(c.alpha / c.rank as f64)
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
