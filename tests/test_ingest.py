import chromadb
import pytest

from policypilot.ingest import __main__ as ingest_cli
from policypilot.ingest.chunking import read_chunks
from policypilot.ingest.pipeline import MissingAPIKeyError, ingest


def test_missing_key_exits_nonzero_and_leaves_indexes_unchanged(tmp_settings, monkeypatch, capsys):
    s = tmp_settings.model_copy(update={"openai_api_key": None})
    s.chunks_path.parent.mkdir(parents=True)
    s.chunks_path.write_text("existing\n")
    s.chroma_dir.mkdir()
    (s.chroma_dir / "marker").write_text("existing")

    with pytest.raises(MissingAPIKeyError):
        ingest(s)
    monkeypatch.setattr(ingest_cli, "get_settings", lambda: s)
    assert ingest_cli.main() == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err

    assert s.chunks_path.read_text() == "existing\n"
    assert [p.name for p in s.chroma_dir.iterdir()] == ["marker"]


@pytest.mark.integration
def test_ingest_builds_both_indexes(tmp_settings):
    report = ingest(tmp_settings)
    chunks = read_chunks(tmp_settings.chunks_path)
    assert report.documents == 10 and report.chunks == len(chunks) > 0

    def count() -> int:
        client = chromadb.PersistentClient(path=str(tmp_settings.chroma_dir))
        return client.get_collection(tmp_settings.chroma_collection).count()

    assert count() == len(chunks)
    # Re-ingesting replaces the collection instead of appending to it.
    ingest(tmp_settings, preload_model=False)
    assert count() == len(chunks)
