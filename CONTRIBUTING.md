# Contributing to eda-graphs

Thanks for helping make ML-for-EDA easier!

## Setup
```bash
git clone https://github.com/sanjana314/eda-graphs
cd eda-graphs
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## Good places to start
- Parse a DEF section listed in ROADMAP.md, adding a small fixture to `tests/data/`
- Add a new feature-map channel in `maps.py`
- Improve docs or add a notebook using an open PDK design (nangate45, sky130, asap7)

## Rules
- **Only open or synthetic design data in tests.** Never commit proprietary PDK files or customer designs. The fixtures in `tests/data/` are hand-written toys.
- Add tests for every behaviour change.
- One logical change per PR.
