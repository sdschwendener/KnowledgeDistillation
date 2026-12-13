//! llama.cpp interoperability through its completion server and upstream converter.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(clap::Args)]
pub struct Generate {
    /// llama.cpp server running the GGUF teacher.
    #[arg(long, default_value = "http://127.0.0.1:3000")]
    server: String,
    /// JSONL with one {"prompt":"..."} per line.
    #[arg(long)]
    prompts: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Mark the prompt as context so train-hf learns only from the completion.
    #[arg(long)]
    response_only: bool,
}

#[derive(Deserialize)]
struct Prompt {
    prompt: String,
}

#[derive(Deserialize)]
struct Completion {
    content: String,
}

#[derive(Serialize)]
struct Text {
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_bytes: Option<usize>,
    text: String,
}

pub fn generate(args: Generate) -> Result<()> {
    ensure!(
        (1..=i32::MAX as usize).contains(&args.max_tokens),
        "invalid generation token limit"
    );
    let endpoint = format!("{}/completion", args.server.trim_end_matches('/'));
    let input = fs::File::open(&args.prompts)?;
    let out = fs::File::options()
        .write(true)
        .create_new(true)
        .open(&args.output)?;
    let result = (|| -> Result<()> {
        let mut out = std::io::BufWriter::new(out);
        let mut count = 0;
        for (index, line) in BufReader::new(input).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let prompt: Prompt = serde_json::from_str(&line)
                .with_context(|| format!("invalid prompt on line {}", index + 1))?;
            ensure!(
                !prompt.prompt.trim().is_empty(),
                "empty prompt on line {}",
                index + 1
            );
            let body = serde_json::json!({
                "prompt": prompt.prompt,
                "n_predict": args.max_tokens,
                "stream": false,
                "temperature": 0,
            });
            let mut child = Command::new("curl")
                .args([
                    "--silent",
                    "--show-error",
                    "--fail",
                    "--max-time",
                    "300",
                    "--header",
                    "Content-Type: application/json",
                    "--data-binary",
                    "@-",
                    "--",
                ])
                .arg(&endpoint)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .context("starting curl for llama.cpp completion")?;
            let write = child
                .stdin
                .take()
                .unwrap()
                .write_all(body.to_string().as_bytes());
            let response = child.wait_with_output()?;
            ensure!(
                response.status.success(),
                "llama.cpp completion request failed on line {}",
                index + 1
            );
            write?;
            let completion: Completion = serde_json::from_slice(&response.stdout)?;
            ensure!(
                !completion.content.trim().is_empty(),
                "teacher returned an empty completion on line {}",
                index + 1
            );
            serde_json::to_writer(
                &mut out,
                &Text {
                    prompt_bytes: args.response_only.then_some(prompt.prompt.len()),
                    text: prompt.prompt + &completion.content,
                },
            )?;
            writeln!(out)?;
            count += 1;
        }
        ensure!(count > 0, "prompt dataset is empty");
        out.flush()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&args.output);
    }
    result
}

pub fn export(model: &Path, converter: &Path, output: &Path) -> Result<()> {
    ensure!(!output.try_exists()?, "output file already exists");
    ensure!(model.join("config.json").is_file(), "missing model config");
    let status = Command::new("python3")
        .arg(converter)
        .arg(model)
        .arg("--outfile")
        .arg(output)
        .args(["--outtype", "f16"])
        .status()
        .context("starting llama.cpp converter")?;
    ensure!(status.success(), "llama.cpp converter failed with {status}");
    let mut magic = [0; 4];
    std::io::Read::read_exact(&mut fs::File::open(output)?, &mut magic)?;
    ensure!(
        &magic == b"GGUF",
        "converter output is missing the GGUF header"
    );
    Ok(())
}
