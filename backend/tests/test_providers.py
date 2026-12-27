import asyncio

from app.models.schemas import DatasetSource, SearchRequest
from app.providers import huggingface, openml, uci
from app.services import dataset_search


def test_provider_registry_contains_exactly_three_sources():
    assert set(dataset_search.PROVIDERS) == {
        DatasetSource.HUGGINGFACE, DatasetSource.OPENML, DatasetSource.UCI
    }


def test_search_reports_provider_failures_independently(monkeypatch):
    async def broken(query, limit):
        raise RuntimeError("offline")

    async def empty(query, limit):
        return []

    monkeypatch.setattr(dataset_search, "PROVIDERS", {
        DatasetSource.HUGGINGFACE: broken,
        DatasetSource.OPENML: empty,
        DatasetSource.UCI: empty,
    })
    request = SearchRequest(description="air pollution", sources=[
        DatasetSource.HUGGINGFACE, DatasetSource.OPENML, DatasetSource.UCI
    ])
    _, results, status = asyncio.run(dataset_search.search(request))
    assert results == []
    assert status["Hugging Face"].startswith("unavailable")
    assert status["OpenML"] == "ok (0 datasets matched at provider)"
    assert status["UCI"] == "ok (0 datasets matched at provider)"


def test_huggingface_parser_uses_card_metadata(monkeypatch):
    class Response:
        def __init__(self, payload):
            self.payload = payload
        def raise_for_status(self):
            return None
        def json(self):
            return self.payload

    class Client:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return None
        async def get(self, url, **kwargs):
            if url == huggingface.API:
                return Response([{
                    "id": "owner/air-quality",
                    "tags": ["task_categories:tabular-regression", "region:us"],
                    "downloads": 123,
                    "lastModified": "2025-01-01",
                }])
            return Response({"cardData": {
                "description": "Air pollution measurements",
                "license": "mit",
                "dataset_info": {
                    "features": {"pm25": {"dtype": "float32"}, "pm10": {"dtype": "float32"}, "label": {"dtype": "float32"}},
                    "splits": {"train": {"num_examples": 500}},
                },
                "target": "label",
            }})

    monkeypatch.setattr(huggingface.httpx, "AsyncClient", Client)
    result = asyncio.run(huggingface.search("air pollution", 5))[0]
    assert result.id == "hf:owner/air-quality"
    assert result.features == ["pm25", "pm10", "label"]
    assert result.target == "label"
    assert result.rows == 500
    assert result.license == "mit"
    assert "regression" in result.task_types


def test_openml_parser_handles_single_dataset_object(monkeypatch):
    class Response:
        def __init__(self, payload):
            self.payload = payload
        def raise_for_status(self):
            pass
        def json(self):
            return self.payload

    class Client:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def get(self, url, **kwargs):
            if url.endswith("/data/list"):
                return Response({"data": {"dataset": {"did": "1", "name": "sample"}}})
            if "/data/features/" in url:
                return Response({"data_features": {"feature": [
                    {"name": "f1", "is_target": "false"},
                    {"name": "label", "is_target": "true", "data_type": "numeric"},
                ]}})
            if "/data/qualities/" in url:
                return Response({"data_qualities": {"NumberOfInstances": "120", "NumberOfFeatures": "2"}})
            return Response({"data_set_description": {
                "name": "Sample biology dataset", "description": "Gene expression measurements",
                "licence": "CC0", "tag": ["biology"], "default_target_attribute": "label",
                "status": "active",
            }})

    monkeypatch.setattr(openml.httpx, "AsyncClient", Client)
    results = asyncio.run(openml.search("gene expression", 5))
    assert results[0].id == "openml:1"
    assert results[0].features == ["f1"]
    assert results[0].target == "label"
    assert results[0].rows == 120
    assert results[0].domain == "biology"
