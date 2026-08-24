# CSV Bench — LLM Benchmarking Tool

Benchmark large language models using CSV question banks. Automatically calls LLM API to answer questions one by one and judge correctness. Supports resume from checkpoint, random sampling, and re-judgment.

All dataset types (prompts, column detection, answer extraction regex, comparison mode) are driven by `config.yaml`. Adding new question types only requires modifying the config file — no code changes needed.

Many LLM evaluations take substantial time, demand expert panel adjudication, and lack resume-on-failure support, resulting in wasted effort. In restricted offline environments, this project uses simple Python scripts to export open-source datasets into CSV format, enabling a quick and lightweight offline evaluation of model logic and intelligence (primarily via multiple-choice and fill-in-the-blank questions).   
```python
import os

os.environ["HF_ENDPOINT"] = "https://huggingface.co"

from datasets import load_dataset

dataset_name = "MathArena/aime_2026"

ds = load_dataset(dataset_name)

for split, data in ds.items():
    output_file = f"aime_2026.csv"
    data.to_csv(output_file, index=False)
    print(f"{output_file} ({len(data)} lines)")

```

For basic usage, simply configure the question and answer columns in config.yaml, then run the test.      
  
## Build

```bash
go build -o csv_bench main.go
```

## Tested Datasets

| File | Type | Questions | Answer Format |
|------|------|-----------|---------------|
| `AIME_2026.csv` | Math (math) | ~30 | Number |
| `mmlu_pro.csv` | Multiple choice (choice) | ~14623 | Letter A-Z (auto by option count) |
| `SuperGPQA.csv` | Multiple choice (choice) | ~42k | Letter A-Z (auto by option count) |
| `CRUXEval.csv` | Code reasoning (fillin) | ~800 | Python literal |

Dataset type is auto-detected by `filename_pattern` in `config.yaml`, or explicitly specified with `-t`.

## Quick Start

```bash
# Randomly pick 3 questions for testing
./csv_bench -dataset AIME_2026.csv -api-key sk-xxx -random 60

# Run all questions sequentially
./csv_bench -dataset mmlu_pro.csv -api-key sk-xxx

# Use custom API (OpenAI v1 compatible)
./csv_bench -dataset AIME_2026.csv -api-key sk-xxx \
    -base-url http://localhost:8080/v1 -model qwen-max -random 60

# Resume from previous results
./csv_bench -dataset AIME_2026.csv -api-key sk-xxx \
    -base-url http://localhost:8080/v1 -model qwen-max -random 60 -append qwen-max.txt
```

## Command Line Arguments

### Dataset

| Argument | Description | Default |
|----------|-------------|---------|
| `-dataset` | CSV question bank file path | (required, except in rejudge mode) |
| `-offset` | Start CSV row or question IDs (1-indexed, header = row 1), supports: single `1`, list `50,51,53`, range `127-133`, mixed `50,127-133,33` | `1` |
| `-count` | Process only N questions (used with single offset, 0 = all) | `0` |
| `-random N` | Randomly pick N questions (lower priority than offset list) | `0` |
| `-append <file>` | Append mode: use `<file>` as the results file (read + write). Reads success records from it, skips successful questions, retries failed ones, rewrites the file sorted on completion. Requires dataset/model/base_url to match the file's existing records | (empty) |
| `-t` | Test type: `aime/math`, `mmlu/choice`, `fillin`, leave empty for auto-detect | auto |

> **Priority**: offset list > random > single offset + count > all

`-offset` accepts a single CSV row number, comma-separated list, ranges, or any mix: `5`, `50,51,53`, `127-133`, `50,127-133,33`. Values are 1-indexed (header = row 1, first data row = row 2). Malformed parts do not abort the run; they are skipped with a warning:

| Input | Behavior |
|-------|----------|
| `5-3` (reversed range) | Warning, range ignored |
| `0` or negative value | **Error, exit** — offsets are 1-indexed CSV row numbers, minimum is 1 |
| `abc` / `12-` (non-numeric) | Warning, part ignored |

### Re-judge

| Argument | Description |
|----------|-------------|
| `-rejudge <file>` | Re-extract and re-judge answers in a results file **in place** (local only, no API call, no `-api-key` needed). Dedups by `question_id` (last record wins) and rewrites the file sorted. Dataset type is inferred from the records' `dataset` field |

> `-rejudge` mode does not need `-dataset` or `-api-key`; it reads and rewrites the given results file directly.

### API

| Argument | Description | Default |
|----------|-------------|---------|
| `-api-key` | OpenAI-compatible API key | `$OPENAI_API_KEY` if set, else required |
| `-api-key-file` | Read the API key from a file (one line); overrides `-api-key` and `$OPENAI_API_KEY`. Useful in sensitive environments so the key does not appear in `ps` output | (empty) |
| `-base-url` | API base URL | `$OPENAI_BASE_URL` if set, else `https://api.openai.com/v1` |
| `-model` | Model name | `gpt-4o` |
| `-temp` | Temperature (empty = use model default) | (empty) |
| `-max-tokens` | Max output tokens (0 = server default) | `0` |
| `-timeout` | API timeout in seconds (0 = no limit) | `0` |
| `-d N` | Debug level: 0=off, 1=print API request/response JSON | `0` |

### Output

| Argument | Description | Default |
|----------|-------------|---------|
| `-o <path>` | Results file path. A directory (ends with `/` or exists as a dir) keeps the default filename inside it; a full file path is used as-is | `<dataset>_<model>_<timestamp>.txt` in current directory |
| `-config`, `-f` | Config file path (`-f` overrides `-config` if both set) | `config.yaml` |

> **Default behavior**: In `-dataset` mode (without `-append`), the results file is cleared at the start of each run (ensures accurate statistics). Default file name: `<dataset_basename>_<model>_<timestamp>.txt`, e.g. `AIME_2026_gpt-4o_1723456789.txt`. Use `-append <file>` to read and reuse success records from an existing results file (the given file is then used as the results file).

## Usage Scenarios

### 1. Random Sampling

```bash
./csv_bench -dataset mmlu_pro.csv -api-key sk-xxx -random 10 -temp 0
```

### 2. Run All Questions Sequentially

```bash
./csv_bench -dataset AIME_2026.csv -api-key sk-xxx
```

### 3. Specify Question Indices (List + Range)

```bash
# Only CSV rows 5, 10, 15-20
./csv_bench -dataset CRUXEval.csv -api-key sk-xxx -offset "5,10,15-20"
```

### 4. Resume from Checkpoint (-append)

`-append <file>` uses `<file>` as the results file (read + write). It reads success records from it, skips successful questions, and retries failed ones. A record counts as successful when its `model_answer` is non-empty — even if regex extraction failed (`correct` null); such records are NOT re-run (use `-rejudge` to fix them locally). Each new result is written to the file immediately after the API call returns, so a crash loses at most the in-flight question. After testing completes, the file is rewritten sorted by `question_id`.

**Fill mode (-count / -random):** actual test count = target - already succeeded

```bash
# First run: randomly pick 30 questions (results go to mmlu_pro_gpt-4o_<ts>.txt)
./csv_bench -dataset mmlu_pro.csv -api-key sk-xxx -random 30

# Resume after interruption: pass the previous results file; 10 succeeded, auto-test 20 more to reach 30
./csv_bench -dataset mmlu_pro.csv -api-key sk-xxx -random 30 -append mmlu_pro_gpt-4o_1723456789.txt

# Count mode works the same: 5 succeeded, test 25 more to reach 30
./csv_bench -dataset AIME_2026.csv -api-key sk-xxx -count 30 -append aime.txt
```

**Explicit question mode (-offset list/range):** complete all offset-specified questions, skipping already successful ones

```bash
# Specify CSV rows 5, 10, 15-20; if 5 and 10 already succeeded, only test the rest
./csv_bench -dataset CRUXEval.csv -api-key sk-xxx -offset "5,10,15-20" -append crux.txt
```

> On resume, every record in the file is validated to have the same `dataset`, `model`, and `base_url` as the current flags — a mismatch (e.g. resuming with a different `-model`) exits with an error identifying the offending record. 

### 5. Save Results Separately for Different Models

```bash
# gpt-4o results
./csv_bench -dataset AIME_2026.csv -api-key sk-xxx -model gpt-4o -o gpt4o.txt

# qwen results (does not overwrite the above)
./csv_bench -dataset AIME_2026.csv -api-key sk-xxx -model qwen-max -o qwen.txt
```

### 6. Re-judge Results Locally (-rejudge)

`-rejudge <file>` re-extracts and re-judges all records in a results file **locally** — no API call, no `-api-key` needed. Use it after fixing an extraction regex or compare mode in `config.yaml`:

```bash
./csv_bench -rejudge AIME_2026_gpt-4o_1723456789.txt
```

Records are deduped by `question_id` (last record wins) and the file is rewritten sorted. The dataset type is inferred from the records' `dataset` field.

> Note: API failures (empty `model_answer`) cannot be fixed by `-rejudge` — re-run those questions with `-append <file>` to retry them via the API.

## Results File Format

One formatted JSON per question, with separator lines for readability:

```
--- Record question_id=1 ---
{
  "dataset": "AIME_2026.csv",
  "question_id": 1,
  "problem": "Patrick started walking...",
  "correct_answer": "277",
  "model_answer": "Let me solve this step by step...\n\nAnswer: 277",
  "extracted_answer": "277",
  "model": "gpt-4o",
  "temperature": 0.7,
  "base_url": "https://api.openai.com/v1",
  "correct": true,
  "retry_count": 0,
  "timestamp": "2025-08-12T16:30:00+08:00"
}

--- Record question_id=2 ---
{
  ...
}
```

Field descriptions:

| Field | Description |
|-------|-------------|
| `question_id` | Real CSV row number of the question (header = row 1, 1-indexed). Stable even if the CSV contains blank rows. Records whose `question_id` does not match any question in the current CSV are kept in the file but not counted as completed (a warning is printed). |
| `problem` | Original problem text |
| `correct_answer` | Expected answer (multiple answer columns joined by "; "; any match counts as correct) |
| `model` / `base_url` | Model name and API base URL used (validated on `-append` resume) |
| `temperature` | Temperature used (omitted if not set; warning only on resume mismatch) |
| `max_tokens` | Max tokens used (warning only on resume mismatch) |
| `model_answer` | Full model response (empty if all API retries failed). If the provider returns a reasoning/thinking trace (`reasoning_content` / `reasoning` / `thinking`), it is prepended to `content` so the answer marker can be extracted from reasoning too |
| `extracted_answer` | Answer extracted by regex |
| `correct` | Judgment result (true/false, null if unextractable) |
| `retry_count` | Retry count (0 = succeeded on first try; 3 = all attempts failed) |
| `error` | API error message (if any) |
| `timestamp` | Completion time |

A summary is printed automatically after testing:

```
================== Summary (AIME_2026.csv) ==================
Total:    82
Correct:  45
Wrong:    30
Unchecked: 7 (extraction failed; not judged, but still in the total below)
Accuracy: 54.9% (= correct / total; wrong and unchecked both lower it)
Results file: AIME_2026_gpt-4o_1723456789.txt
==============================================
```

## Resume (-append) Consistency Checks

On resume, **every** record in the results file is validated (not just the first one): all records must have the same `dataset`, `model`, and `base_url` as the current `-dataset` / `-model` / `-base-url`. A mismatch exits with an error identifying the offending record. This catches files that accidentally mix records from different models or datasets.

`-temp` / `-max-tokens` differences are warnings only (they affect newly run questions, not completed ones). No check is performed on the test type (`-t`): the results file records the dataset CSV name, which pins down the question bank; re-running with a different `-t` simply re-extracts/re-judges with that type.

## Configuration System (config.yaml)

All dataset type behaviors are driven by `config.yaml`. The program loads this file on startup and matches the appropriate type based on `-t` or filename.

### Field Descriptions

| Field | Required | Description |
|-------|----------|-------------|
| `filename_pattern` | No | Filename substring match rule (for auto-detection), multiple separated by `\|`; leave empty `""` as fallback default. If no pattern matches and no empty-pattern fallback exists, the program exits with an error — use `-t <type>` to specify explicitly |
| `problem_columns` | **Yes** | Problem column name candidates, matched top-to-bottom by priority |
| `answer_columns` | **Yes** | Answer column name candidates, matched top-to-bottom by priority; these columns are removed from data sent to LLM (to prevent answer leakage) |
| `option_columns` | No | Option column name candidates, only needed for multiple choice; leave empty or `[]` for no options |
| `prompt` | **Yes** | Prompt template with two `%s` placeholders: first = CSV header (without answer columns), second = CSV data row (without answer columns). Choice-type prompts may add a third `%s` for the option label range (e.g. "A through D", generated from the actual option count) |
| `prompt_no_options` | No | Alternative prompt when CSV has no options column; `prompt` is always used when options exist |
| `extract_regex` | **Yes** | Go regex to extract answer from model output; must contain one capture group `(...)` |
| `compare_mode` | **Yes** | Comparison mode: `exact` (exact match) / `case_insensitive` (ignore case) / `normalized` (remove ALL whitespace including newlines + unify quotes, then match) |

### Adding a New Dataset Type

Example: adding a new type called `mybench`:

**1. Prepare a CSV file** with a header row, e.g.:
```
question,answer
"What is 2+2?","4"
```

**2. Add definition under `datasets` in `config.yaml`:**

```yaml
  mybench:
    filename_pattern: "mybench|my_bench"          # for auto-detection, leave empty as fallback
    problem_columns:
      - "question"
    answer_columns:
      - "answer"
    option_columns: []                              # no options column
    prompt: |
      Answer the following question.
      CSV headers: %s
      Data: %s
      Output your answer in this format:
      >>>FINAL_ANSWER<<<: <your_answer>
    extract_regex: ">>>FINAL_ANSWER<<<:\\s*(.+)"  # extract entire line
    compare_mode: "exact"                           # exact match
```

**3. Run:**

```bash
# Auto-detect (filename contains mybench)
./csv_bench -dataset mybench.csv -api-key sk-xxx

# Or explicitly specify type
./csv_bench -dataset mybench.csv -api-key sk-xxx -t mybench
```

> **No code changes or recompilation needed.** Only adding new comparison modes (e.g. semantic matching) requires code changes.

### Comparison of Built-in Types

(Values as configured in the default `config.yaml`; edit the config to change them.)

| Field | math | choice | fillin |
|-------|------|--------|------|
| `filename_pattern` | `"aime"` | `"mmlu\|gpqa"` | `"cruxeval"` |
| `problem_columns` first | `problem` | `problem` | `code` |
| `answer_columns` first | `answer` | `answer_letter` | `output` |
| `option_columns` | (none) | `options`, `choices`, etc. | `[]` |
| `prompt_no_options` | no | yes | no |
| `extract_regex` | numbers only (incl. negatives/decimals) | single letter A-Z | marker to next blank line or EOF (multi-line safe) |
| `compare_mode` | `exact` | `case_insensitive` | `normalized` |

> All built-in prompts ask the model to answer with a `>>>FINAL_ANSWER<<<: <answer>` marker; extraction regexes are anchored on that marker. The choice prompt takes an extra `%s` placeholder (option label range, e.g. "A through D", generated from the actual option count).

## API Compatibility

Compatible with OpenAI v1 `/chat/completions` format, supporting:

- OpenAI (GPT-4o, o1, etc.)
- Azure OpenAI
- vLLM / Ollama / LM Studio and other local deployments
- Any OpenAI-compatible API (SiliconFlow, Together, etc.)

Just specify the address with `-base-url`.

### Environment Variables

To avoid passing credentials on the command line (where they are visible in `ps` output), environment variables are supported:

| Variable | Used by | Notes |
|----------|---------|-------|
| `OPENAI_API_KEY` | `-api-key` default | Skipped if `-api-key-file` is given (or an explicit non-empty `-api-key`) |
| `OPENAI_BASE_URL` | `-base-url` default | Skipped if `-base-url` is given explicitly; falls back to `https://api.openai.com/v1` |

Precedence: command-line flag > environment variable > built-in default. For file-based keys:

```bash
printf 'sk-xxx' > ~/.csv_bench_key && chmod 600 ~/.csv_bench_key
./csv_bench -dataset AIME_2026.csv -api-key-file ~/.csv_bench_key -random 10
```

## Notes

- Questions are processed sequentially; API has no timeout by default (set with `-timeout`)
- Failed API calls auto-retry up to 3 times with increasing delay: 2s, 4s, 6s
- In non `-append` mode, the results file is cleared at the start of each run for accurate statistics
- In `-append <file>` mode, success records are read and reused from `<file>`; each new result is written immediately, and the file is rewritten sorted by `question_id` on completion (failed records are dropped)
- Ctrl+C interruption loses only the in-flight question (results are flushed after every API call); use `-append <file>` next time to resume
- Corrupted or truncated records in a results file (e.g. process killed mid-write) are discarded with a warning; their questions are re-run on resume
