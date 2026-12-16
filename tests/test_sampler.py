import tempfile
import unittest
from collections import Counter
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


def make_records(count: int) -> list[dict]:
    return [
        {"id": index, "label": "even" if index % 2 == 0 else "odd"}
        for index in range(count)
    ]


class ReadWriteTest(unittest.TestCase):
    def test_roundtrip_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text('{"id": 1}\n\n{"id": 2}\n', encoding="utf-8")
            records = read_jsonl(path)
            self.assertEqual(records, [{"id": 1}, {"id": 2}])

            target = Path(tmp) / "out" / "copy.jsonl"
            written = write_jsonl(target, records)
            self.assertEqual(written, 2)
            self.assertEqual(read_jsonl(target), records)

    def test_invalid_line_reports_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.jsonl"
            path.write_text('{"id": 1}\nnot json\n', encoding="utf-8")
            with self.assertRaises(JsonlError) as ctx:
                read_jsonl(path)
            self.assertIn(":2:", str(ctx.exception))

    def test_non_object_line_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "list.jsonl"
            path.write_text("[1, 2, 3]\n", encoding="utf-8")
            with self.assertRaises(JsonlError):
                read_jsonl(path)


class SampleTest(unittest.TestCase):
    def test_same_seed_same_sample(self):
        records = make_records(50)
        first = sample_records(records, 10, 42)
        second = sample_records(records, 10, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)

    def test_sample_larger_than_input_returns_all(self):
        records = make_records(5)
        drawn = sample_records(records, 20, 7)
        self.assertEqual(sorted(drawn, key=lambda record: record["id"]), records)

    def test_negative_size_is_rejected(self):
        with self.assertRaises(ValueError):
            sample_records(make_records(3), -1, 0)

    def test_split_keeps_every_record_once(self):
        records = make_records(40)
        train, evaluation = split_records(records, 0.75, 11)
        self.assertEqual(len(train), 30)
        self.assertEqual(len(evaluation), 10)
        ids = [record["id"] for record in train + evaluation]
        self.assertEqual(sorted(ids), list(range(40)))

    def test_split_ratio_bounds(self):
        with self.assertRaises(ValueError):
            split_records(make_records(4), 1.5, 0)


class BalanceTest(unittest.TestCase):
    def test_counts_and_missing(self):
        records = [{"label": "a"}, {"label": "a"}, {"label": "b"}, {"id": 3}]
        counts, missing = label_balance(records)
        self.assertEqual(counts["a"], 2)
        self.assertEqual(counts["b"], 1)
        self.assertEqual(missing, 1)

    def test_custom_label_key(self):
        counts, missing = label_balance([{"topic": "x"}], label_key="topic")
        self.assertEqual(counts["x"], 1)
        self.assertEqual(missing, 0)

    def test_format_is_stable(self):
        counts, missing = label_balance([{"label": "a"}, {"label": "b"}, {"label": "b"}])
        lines = format_balance(counts, missing, 3)
        self.assertEqual(lines[0].split()[0], "b")
        self.assertEqual(lines[-1], "missing label: 0")

    def test_empty_counts_only_reports_missing(self):
        lines = format_balance(Counter(), 2, 2)
        self.assertEqual(lines, ["missing label: 2"])


if __name__ == "__main__":
    unittest.main()
