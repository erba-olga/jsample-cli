"""Command line entry point for the JSONL sampler."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jsample.sampler import (
    JsonlError,
    format_balance,
    label_balance,
    read_jsonl,
    sample_records,
    split_records,
    write_jsonl,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jsample",
        description="Sample a JSONL dataset with a fixed seed and report label balance.",
    )
    parser.add_argument("source", type=Path, help="input JSONL file")
    parser.add_argument("--n", type=int, default=500, help="number of records to sample")
    parser.add_argument("--seed", type=int, default=0, help="seed for the sampling RNG")
    parser.add_argument(
        "--split",
        type=float,
        default=None,
        metavar="RATIO",
        help="also split the sample into train/eval at this ratio",
    )
    parser.add_argument("--label-key", default="label", help="field used for the balance report")
    parser.add_argument("--out-dir", type=Path, default=Path("sample"), help="output directory")
    return parser


def run(args: argparse.Namespace) -> int:
    if args.n < 0:
        print("error: --n must be non-negative", file=sys.stderr)
        return 2
    if args.split is not None and not 0.0 < args.split < 1.0:
        print("error: --split must be between 0 and 1", file=sys.stderr)
        return 2

    try:
        records = read_jsonl(args.source)
    except FileNotFoundError:
        print(f"error: {args.source} does not exist", file=sys.stderr)
        return 1
    except JsonlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"read {len(records)} records from {args.source}")
    if not records:
        print("nothing to sample", file=sys.stderr)
        return 1

    sample = sample_records(records, args.n, args.seed)
    print(f"sampled {len(sample)} records (seed {args.seed})")

    sample_path = args.out_dir / "sample.jsonl"
    write_jsonl(sample_path, sample)
    print(f"wrote {sample_path} ({len(sample)})")

    if args.split is not None:
        train, evaluation = split_records(sample, args.split, args.seed)
        write_jsonl(args.out_dir / "train.jsonl", train)
        write_jsonl(args.out_dir / "eval.jsonl", evaluation)
        print(f"wrote {args.out_dir / 'train.jsonl'} ({len(train)})")
        print(f"wrote {args.out_dir / 'eval.jsonl'} ({len(evaluation)})")

    counts, missing = label_balance(sample, args.label_key)
    print()
    print(f"label balance for {sample_path}")
    for line in format_balance(counts, missing, len(sample)):
        print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
