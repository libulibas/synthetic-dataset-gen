# synthetic-dataset-gen

Generates **JSONL fine-tuning datasets** from a plain-English domain
description. Batches generation, deduplicates, validates every line as JSON,
and writes a train/eval split.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # add ANTHROPIC_API_KEY
```

## Usage

CLI:

```bash
python generate.py "customer support for a SaaS billing product" -n 100 -f chat -o billing
# -> billing.train.jsonl, billing.eval.jsonl
```

Library:

```python
from generate import generate

generate("medical triage Q&A", total=200, fmt="instruction", out_prefix="triage")
```

## Formats

| `fmt` | Record shape |
|-------|--------------|
| `instruction` | `{"instruction": "...", "input": "", "output": "..."}` |
| `chat` | `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}` |

## Notes

- Generation is batched (25 at a time) and deduplicated across batches.
- Invalid/non-JSON lines from the model are silently dropped.
- `eval_frac` controls the held-out split (default 15%).

Model: `claude-sonnet-4-20250514`.

## License

MIT
