import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rag.stage4_embed import Embedder

ROOT = Path(__file__).resolve().parent.parent


class OfflineEmbedder(Embedder):
    """Never touches the network/model download: forces the deterministic hash fallback."""
    def _local(self):
        raise OSError("offline test")


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("corpus")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_synthetic_corpus.py"), str(d)], check=True, capture_output=True)
    return d


@pytest.fixture
def state(tmp_path):
    yield tmp_path / "state"
    shutil.rmtree(tmp_path, ignore_errors=True)
