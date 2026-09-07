# jsample-cli

`jsample-cli` draws a reproducible sample from a JSONL dataset, optionally splits
that sample into train and eval files, and prints the label balance so you can see
what the sample actually contains.

## Quick start

```console
$ python -m jsample.cli data.jsonl --n 500 --seed 42 --split 0.8 --out-dir sample/
read 4820 records from data.jsonl
sampled 500 records (seed 42)
wrote sample/sample.jsonl (500)
wrote sample/train.jsonl (400)
wrote sample/eval.jsonl (100)

label balance for sample/sample.jsonl
  positive     264   52.8%
  negative     181   36.2%
  neutral       55   11.0%
missing label: 0
```

The same seed and the same input file always produce the same sample, so a run can
be repeated on another machine or pasted into a report later.

## How it works

- `read_jsonl` walks the input line by line, skips blank lines, and rejects any line
  that is not a JSON object, reporting the file and the line number.
- `sample_records` shuffles with `random.Random(seed)` and keeps the first `n`
  records. If the file holds fewer than `n` records, every record is returned.
- `split_records` shuffles the sample with the same seed and cuts it at the requested
  ratio, rounding to the nearest record.
- `label_balance` counts the values of one field and reports how many records do not
  carry that field at all.

## Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `source` | required | input JSONL file |
| `--n` | `500` | number of records to sample |
| `--seed` | `0` | seed for the sampling and split RNG |
| `--split` | unset | train/eval ratio, for example `0.8` |
| `--label-key` | `label` | field used for the balance report |
| `--out-dir` | `sample` | directory for the written files |

Exit codes: `0` on success, `1` when the input is missing or malformed, `2` when a
flag value is out of range.

## Output files

`sample.jsonl` always holds the sampled records. When `--split` is given,
`train.jsonl` and `eval.jsonl` are written next to it, and together they contain
exactly the sampled records with none dropped.

## Project layout

```
jsample/
  __init__.py
  cli.py        argument parsing, file writing, console report
  sampler.py    reading, sampling, splitting, balance counting
tests/
  test_cli.py
  test_sampler.py
```

## Development and tests

```console
$ python -m unittest discover -s tests -v
```

The package uses the standard library only, so there is nothing to install beyond
Python 3.10 or newer.

## Caveats

- Records are held in memory, which is fine for a few hundred thousand lines but not
  for files that do not fit in RAM.
- The balance report counts the sampled records, not the full input file.
- License: MIT, see `LICENSE`.
