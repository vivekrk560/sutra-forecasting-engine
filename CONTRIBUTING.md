# Contributing

Create a Python 3.11 or 3.12 virtual environment. Install the development extras
and run checks from the repository root.

```sh
python -m pip install -c constraints.txt -e ".[dev]"
ruff check .
ruff format --check .
mypy
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=85
python -m build
```

Use synthetic fixtures and hand-derived assertions where possible. Protect chronological
boundaries with tests that change later observations and compare earlier predictions.
Describe actual test results and remaining limitations when proposing a change.
