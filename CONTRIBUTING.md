# Contributing

## Development setup

```bash
git clone https://github.com/Abhiraj/cuda-thinfilm.git
cd cuda-thinfilm
pip install -e ".[dev]"
pip install ruff mypy
```

## Quality checks

Run the test suite and static checks before opening a pull request:

```bash
ruff check .
mypy src/cuda_thinfilm
pytest
```
