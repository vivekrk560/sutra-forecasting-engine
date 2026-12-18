import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sutra_forecasting.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_outputs_and_overwrite():
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        data = folder / "input.csv"
        data.write_text("series_id,period,actual\n001,2020-01-01,3\n001,2020-02-01,4\n")
        output = folder / "results"
        args = [
            "run",
            "--input",
            str(data),
            "--output-dir",
            str(output),
            "--config",
            str(ROOT / "examples" / "monthly_config.json"),
            "--horizon",
            "2",
            "--cutoff",
            "2020-04-01",
        ]
        assert main(args) == 0
        assert len(list(output.iterdir())) == 9
        summary = json.loads((output / "run_summary.json").read_text())
        assert summary["series_count"] == 1
        assert summary["stale_series"] == 1
        assert summary["config"]["horizon"] == 2
        assert len(summary["source_sha256"]) == 64
        assert "001,STALE" in (output / "validation.csv").read_text()
        try:
            main(args)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("existing output should require --overwrite")
        before = {path.name: path.read_bytes() for path in output.glob("*.csv")}
        assert main([*args, "--overwrite"]) == 0
        assert before == {path.name: path.read_bytes() for path in output.glob("*.csv")}


def test_cli_rejects_bad_config():
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        config = folder / "config.json"
        config.write_text("[]")
        try:
            main(
                [
                    "run",
                    "--input",
                    str(config),
                    "--output-dir",
                    str(folder),
                    "--config",
                    str(config),
                ]
            )
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError("a JSON array is not a valid config")
