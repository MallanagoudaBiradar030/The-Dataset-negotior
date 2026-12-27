import asyncio

from app.models.schemas import Dataset, DatasetSource, SearchRequest
from app.services import dataset_search


def test_registry_exposes_exactly_three_supported_sources():
    assert set(dataset_search.PROVIDERS) == {
        DatasetSource.HUGGINGFACE,
        DatasetSource.OPENML,
        DatasetSource.UCI,
    }


def test_partial_metadata_is_scored_instead_of_discarded(monkeypatch):
    async def provider(query, limit):
        return [Dataset(
            id="hf:owner/partial", name="Partial metadata example",
            source=DatasetSource.HUGGINGFACE,
            description="Example dataset for regression",
            url="https://huggingface.co/datasets/owner/partial",
            task_types=["regression"],
            features=["feature_a"],
        )]

    monkeypatch.setattr(dataset_search, "PROVIDERS", {
        DatasetSource.HUGGINGFACE: provider,
    })
    request = SearchRequest(
        description="regression prediction using feature_a",
        sources=[DatasetSource.HUGGINGFACE],
    )
    _, results, statuses = asyncio.run(dataset_search.search(request))
    assert statuses["Hugging Face"] == "ok (1 datasets)"
    assert len(results) == 1
    assert results[0].quality["score"] < 100
    assert results[0].score >= 0
