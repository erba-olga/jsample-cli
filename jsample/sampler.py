"""Reading, sampling, splitting, and balance reporting for JSONL datasets."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path


class JsonlError(ValueError):
    """Raised when a line of a JSONL file cannot be used as a record."""


def read_jsonl(path: Path) -> list[dict]:
    """Return every JSON object in *path*, skipping blank lines."""
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise JsonlError(f"{path}:{lineno}: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise JsonlError(f"{path}:{lineno}: expected a JSON object")
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict]) -> int:
    """Write *records* to *path* and return how many lines were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return len(records)


def sample_records(records: list[dict], n: int, seed: int) -> list[dict]:
    """Take *n* records using a deterministic shuffle seeded with *seed*."""
    if n < 0:
        raise ValueError("sample size must be non-negative")
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    return shuffled[:n]


def split_records(records: list[dict], ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Split *records* into a train part of size *ratio* and the remaining eval part."""
    if not 0.0 < ratio < 1.0:
        raise ValueError("split ratio must be between 0 and 1")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    cut = int(round(len(shuffled) * ratio))
    return shuffled[:cut], shuffled[cut:]


def label_balance(records: list[dict], label_key: str = "label") -> tuple[Counter, int]:
    """Count label values in *records* and report how many records lack the field."""
    counts: Counter = Counter()
    missing = 0
    for record in records:
        value = record.get(label_key)
        if value is None:
            missing += 1
            continue
        counts[str(value)] += 1
    return counts, missing


def format_balance(counts: Counter, missing: int, total: int) -> list[str]:
    """Render the balance report as printable lines, most frequent label first."""
    lines = []
    width = max((len(name) for name in counts), default=0)
    for name in sorted(counts, key=lambda key: (-counts[key], key)):
        share = counts[name] / total * 100 if total else 0.0
        lines.append(f"  {name:<{width}}  {counts[name]:>6}  {share:5.1f}%")
    lines.append(f"missing label: {missing}")
    return lines
