<div align="center">

# Personal Telegram AI

Personalize **Qwen3-4B** with 4-bit QLoRA, local retrieval and blind style comparisons.

![Python 3.11](https://img.shields.io/badge/Python%203.11-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-D84427?logo=pytorch&logoColor=white) ![4-bit QLoRA](https://img.shields.io/badge/4--bit%20QLoRA-7047B5) ![aiogram](https://img.shields.io/badge/aiogram-168AC2?logo=telegram&logoColor=white)

[Example](#example) · [Evaluation](#evaluation) · [Training](#training) · [Tests](#tests) · [Privacy](#privacy)

</div>

---

The adapter learns **how to write** from past replies. A local search index supplies **what to say** about people and events. The bot can look up new information without another training run.

## Example

A single Telegram message can require more than one tool. For example, send `Где живёшь и сколько будет 2+2?` (“Where do you live, and what is 2 + 2?”). The [bot](bot.py) searches personal notes and evaluates the arithmetic before generating the reply.

```mermaid
flowchart LR
    A[Message] --> B{Router}
    B --> C[Local search]
    B --> D[Calendar]
    B --> E[Calculator]
    C --> F[Qwen3 + adapter]
    D --> F
    E --> F
    F --> G[Reply]
```

[Local search](src/personal_ai/retrieval.py) combines multilingual embeddings with SQLite BM25. This lets a paraphrase match by meaning while an exact name, date or code can still match by keyword.

## Evaluation

Each candidate runs against the base model on the same prompts. The [evaluation code](src/personal_ai/evaluation.py) records why an adapter passed or failed. These are acceptance thresholds for a run.

| Check | Requirement |
|:---|:---|
| Context, reasoning and instructions | Match or beat the base model in each category |
| Tool use and retrieval grounding | At least 80% in each category |
| Blind style comparison | Complete every rating and win at least 60% |
| Training integrity | Complete run, matching dataset hash and verified peak VRAM below 12 GiB |

The bot refuses an unaccepted adapter by default. Private exports, human ratings and model checkpoints stay outside the repository.

## Training

The [dataset builder](src/personal_ai/data.py) splits whole sessions by date. The [training collator](src/personal_ai/training.py) masks the prompt and earlier turns so only the final reply contributes to the loss.


<details>
<summary><strong>QLoRA configuration and target modules</strong></summary>

### Memory-efficient fine-tuning

The base model is loaded in 4-bit NF4 with double quantization and BF16 compute. LoRA adapters are attached to attention and MLP projections:

```text
q_proj, k_proj, v_proj, o_proj,
gate_proj, up_proj, down_proj
```

Default adapter settings:

```yaml
rank: 16
alpha: 32
dropout: 0.05
learning_rate: 0.0002
micro_batch_size: 1
gradient_accumulation_steps: 16
sequence_length: 1024
```

</details>

### Windows and NVIDIA CUDA

Use Python 3.11, Git and a compatible NVIDIA GPU. Read the [Windows training guide](WINDOWS_TRAINING.md) and obtain permission to use the messages before preparing an export.

```powershell
git clone https://github.com/RODIONOLIINYK/llm-copy-of-myself.git
cd llm-copy-of-myself
```


<details>
<summary><strong>Prepare a local export, install dependencies and run the training pipeline</strong></summary>

### 1. Prepare private data

Replace `DataExport` with your export directory.

```powershell
New-Item -ItemType Directory -Force private_data
Copy-Item .\DataExport\result.json .\private_data\result.json
Copy-Item .\.env.example .\.env
Copy-Item .\config.example.yaml .\config.yaml
Copy-Item .\private_data\relationships.example.json .\private_data\relationships.json
```

Keep the original export. Before processing, set the correct `owner_from_id` and
paths in `config.yaml`, set `BOT_TOKEN` in `.env`, complete
`private_data/relationships.json`, verify free disk space, and obtain consent for
messages used in training. Put identity/story notes not present in Telegram under
`private_data/knowledge/`. Media files are not required.

### 2. Install and verify CUDA

Configure calendar credentials before running the authorization command.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-windows-cuda.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
personal-ai authorize-calendar
```

### 3. Process, smoke-test, and train

```powershell
python clean_telegram_export.py
personal-ai prepare-data
personal-ai build-rag
personal-ai train --smoke --fresh
personal-ai train
personal-ai evaluate
```

Review the cleaning statistics and `data/processed/manifest.json` before training.
Use `personal-ai train --fresh` for a new run or `--resume last` to resume.

</details>

## Tests

With the training environment active, run the checks from the repository root.

```powershell
python -m pip install -e ".[dev]"
pytest
ruff check .
```

The test suite covers dataset determinism, session isolation, prompt truncation, target-only loss masking, checkpoint selection, generation settings, adapter-dataset matching, evaluation behavior, and bot media handling.


<details>
<summary><strong>Runtime behavior, commands and model dependencies</strong></summary>

### Telegram bot behavior

The bot:

- loads the quantized base model and adapter once;
- loads and keeps the multilingual RAG embedding model resident;
- serializes GPU generation through an async queue;
- keeps bounded per-chat history;
- deterministically routes identity and people questions to personal-memory RAG;
- routes recent activity, plans, events, and availability to Google Calendar;
- routes arithmetic to the calculator, including arithmetic inside mixed questions;
- executes all required tools before asking the model for its styled final answer;
- stores tool calls and results in the same conversation turn for grounded follow-ups;
- includes the current date, weekday, timezone, and week boundaries in live context;
- logs every tool call and returned result to the console;
- batches rapidly arriving messages;
- converts unsupported media into stable text placeholders;
- conditions responses on the selected relationship type;
- stores lightweight state in SQLite;
- refuses an unaccepted adapter unless explicitly overridden.

Tool routing is enforced by live runtime code, not only by the system prompt. For
example, `Расскажи о себе` always searches personal memory, `Что делал на этой
неделе?` reads Calendar events from Monday through the current time, and a mixed
question such as `Где живёшь и сколько будет 2+2?` runs both RAG and the calculator
before producing one answer. This enforcement is currently limited to live chat and
does not alter training examples.

Supported commands:

```text
/start
/style
/delete
/about
```

### Technology stack

| Layer | Technologies |
|---|---|
| Language | Python 3.11 |
| Model | Qwen/Qwen3-4B-Instruct-2507 |
| Training | PyTorch, Transformers, TRL, PEFT, Accelerate |
| Quantization | bitsandbytes, 4-bit NF4, double quantization, BF16 |
| Data | Hugging Face Datasets, JSONL, YAML, Jinja2 |
| Validation | Pydantic |
| CLI | Typer |
| Bot | aiogram |
| Storage | SQLite FTS5 plus dense embedding vectors |
| Quality | pytest, Ruff |

</details>

## Privacy

Inference runs locally. Telegram carries messages, and calendar lookups use Google APIs. The runtime logs tool responses, so treat the console and its logs as private.

Telegram exports can contain credentials, phone numbers, locations, private conversations, and information about third parties.

Never commit:

- raw Telegram exports;
- generated datasets;
- adapters or checkpoints;
- evaluation samples;
- SQLite databases;
- `.env` or `config.yaml`;
- Google OAuth credentials or tokens under `private_data/`;
- private relationship mappings.

Obtain appropriate consent before training on another person's messages. The bot should identify itself as an AI representation and should never be presented as the real person.

## License

No open-source license has been selected yet. Until a license is added, the source code remains available for viewing but is not automatically licensed for reuse.
