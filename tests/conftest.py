import pytest

from sanad.config import root
from sanad.data import warehouse


@pytest.fixture(scope="session")
def sample_file():
    return str(root() / "data" / "sample" / "loans_sample.parquet")


@pytest.fixture(scope="session")
def con(sample_file):
    """In-memory warehouse built from the 3% sample committed with the repository."""
    c = warehouse.connect(file=":memory:")
    warehouse.build(c, sample_file)
    yield c
    c.close()
