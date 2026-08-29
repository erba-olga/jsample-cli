import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from jsample.cli import main


def write_dataset(path: Path, count: int) -> None:
    lines = [f'{{"id": {index}, "label": "{index % 2}"}}' for index in range(count)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class CliTest(unittest.TestCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_sampling_writes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            write_dataset(source, 20)
            out_dir = Path(tmp) / "out"
            code, out, _ = self.run_cli(
                [str(source), "--n", "8", "--seed", "42", "--out-dir", str(out_dir)]
            )
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "sample.jsonl").exists())
            self.assertIn("label balance", out)

    def test_split_writes_train_and_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            write_dataset(source, 20)
            out_dir = Path(tmp) / "out"
            code, _, _ = self.run_cli(
                [str(source), "--n", "10", "--split", "0.8", "--out-dir", str(out_dir)]
            )
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "train.jsonl").exists())
            self.assertTrue((out_dir / "eval.jsonl").exists())

    def test_invalid_size_exits_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            write_dataset(source, 3)
            code, _, err = self.run_cli([str(source), "--n", "-1"])
            self.assertEqual(code, 2)
            self.assertIn("--n", err)

    def test_missing_file_exits_one(self):
        code, _, err = self.run_cli(["/tmp/does-not-exist-jsample.jsonl"])
        self.assertEqual(code, 1)
        self.assertIn("does not exist", err)


if __name__ == "__main__":
    unittest.main()
