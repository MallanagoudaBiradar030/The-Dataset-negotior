import asyncio
from app.models.schemas import DatasetSource, SearchRequest
from app.providers import openml, uci
from app.services import dataset_search


def test_provider_registry_contains_only_complete_ml_catalogs():
    assert set(dataset_search.PROVIDERS) == {DatasetSource.HUGGINGFACE, DatasetSource.KAGGLE, DatasetSource.OPENML, DatasetSource.UCI}


def test_search_reports_provider_failures_independently(monkeypatch):
    async def broken(query, limit):
        raise RuntimeError("offline")
    async def empty(query, limit):
        return []
    monkeypatch.setattr(dataset_search, "PROVIDERS", {
        DatasetSource.OPENML: broken, DatasetSource.UCI: empty,
    })
    request = SearchRequest(description="air pollution", sources=[DatasetSource.OPENML, DatasetSource.UCI])
    _, results, status = asyncio.run(dataset_search.search(request))
    assert results == []
    assert status["OpenML"].startswith("unavailable")
    assert status["UCI"] == "ok (0 complete datasets)"


def test_incomplete_datasets_are_rejected():
    from app.models.schemas import Dataset
    from app.services.dataset_search import has_complete_metadata
    item = Dataset(
        id="openml:1", name="Example", source=DatasetSource.OPENML,
        description="Example dataset", url="https://openml.org/d/1",
        task_types=["classification"], domain="biology", features=["x"],
        target="label", target_type="nominal", data_type="Tabular",
        license="CC0", rows=100,
    )
    assert has_complete_metadata(item)
    assert not has_complete_metadata(item.model_copy(update={"license": ""}))


def test_openml_parser_handles_single_dataset_object(monkeypatch):
    class Response:
        def __init__(self, payload): self.payload = payload
        def raise_for_status(self): pass
        def json(self): return self.payload
    class Client:
        def __init__(self, **kwargs): self.calls = 0
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def get(self, url, **kwargs):
            if url.endswith("/data/list"):
                return Response({"data": {"dataset": {"did": "1", "name": "sample"}}})
            if "/data/features/" in url:
                return Response({"data_features": {"feature": [
                    {"name": "f1", "is_target": "false"},
                    {"name": "label", "is_target": "true", "data_type": "nominal"},
                ]}})
            if "/data/qualities/" in url:
                return Response({"data_qualities": {"NumberOfInstances": "120", "NumberOfFeatures": "2", "NumberOfClasses": "2"}})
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
