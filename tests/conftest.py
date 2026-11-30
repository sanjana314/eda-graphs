from pathlib import Path

import pytest

from eda_graphs import read_def, read_lef

DATA = Path(__file__).parent / "data"


@pytest.fixture
def data_dir():
    return DATA


@pytest.fixture
def lib():
    return read_lef(DATA / "tiny.lef")


@pytest.fixture
def design():
    return read_def(DATA / "tiny.def")
