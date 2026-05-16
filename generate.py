"""synthetic-dataset-gen — JSONL fine-tuning datasets from a plain-English
domain description.

Generates diverse records in batches, deduplicates, validates JSON, and writes
a train/eval split. Supports instruction and chat formats.
"""
import argparse
import json
import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
MODEL = "claude-sonnet-4-20250514"
_client = None


def client() -> Anthropic:
    global _client
    if _client is None:
        _client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


SHAPES = {
    "instruction": '{"instruction": "...", "input": "", "output": "..."}',
    "chat": ('{"messages": [{"role": "user", "content": "..."},'
             '{"role": "assistant", "content": "..."}]}'),
}


def _batch(domain: str, n: int, fmt: str, seen: set) -> list[dict]:
    raw = client().messages.create(
        model=MODEL, max_tokens=4000,
        system="You generate high-quality, diverse synthetic ML datasets. "
               "Output JSONL only — one JSON object per line, no prose.",
        messages=[{"role": "user", "content":
                   f"Domain: {domain}\nGenerate {n} varied, realistic records. "
                   f"Each line must be valid JSON of shape {SHAPES[fmt]}. "
                   f"Avoid repeating earlier examples."}],
    )
    text = "".join(b.text for b in raw.content if b.type == "text")
    out = []
    for line in text.splitlines():
        line = line.strip().strip("`").strip(",")
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = json.dumps(obj, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(obj)
    return out


def generate(domain: str, total: int = 100, fmt: str = "instruction",
             out_prefix: str = "dataset", eval_frac: float = 0.15) -> dict:
    if fmt not in SHAPES:
        raise ValueError("fmt must be 'instruction' or 'chat'")
    records: list[dict] = []
    seen: set = set()
    while len(records) < total:
        got = _batch(domain, min(25, total - len(records)), fmt, seen)
        if not got:
            break
        records.extend(got)
        print(f"  generated {len(records)}/{total}")
    records = records[:total]
    split = max(1, int(len(records) * (1 - eval_frac)))
    files = {}
    for name, rows in (("train", records[:split]), ("eval", records[split:])):
        path = f"{out_prefix}.{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files[name] = (path, len(rows))
    return files


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domain", help="plain-English domain description")
    p.add_argument("-n", "--total", type=int, default=50)
    p.add_argument("-f", "--fmt", default="instruction",
                   choices=["instruction", "chat"])
    p.add_argument("-o", "--out", default="dataset")
    a = p.parse_args()
    print(generate(a.domain, a.total, a.fmt, a.out))
