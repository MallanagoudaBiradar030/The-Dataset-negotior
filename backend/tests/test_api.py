import asyncio

import httpx

from app.main import app
from app.models.schemas import Dataset, DatasetSource
from app.api import routes


def request(method, url, json=None):
    async def send():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, url, json=json)

    return asyncio.run(send())


def test_health_endpoint():
    response = request("GET", "/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_task_understanding_endpoint():
    response = request(
        "POST",
        "/api/task/understand",
        json={"description": "Classify images of flowers"},
    )
    assert response.status_code == 200
    assert response.json()["task_type"] == "computer vision"


def test_dataset_lookup_uses_source_provider(monkeypatch):
    async def lookup(query, limit):
        return [Dataset(
            id="hf:owner/sample",
            name="Sample",
            source=DatasetSource.HUGGINGFACE,
            description="Verified dataset description.",
            url="https://huggingface.co/datasets/owner/sample",
            license="CC BY 4.0",
            data_format="csv",
            rows=10,
            feature_count=1,
            features=["text"],
            target="label",
            task_types=["classification"],
        )]

    monkeypatch.setitem(routes.PROVIDERS, "hf:", lookup)
    response = request("GET", "/api/datasets/hf:owner/sample")

    assert response.status_code == 200
    assert response.json()["id"] == "hf:owner/sample"


def test_download_rejects_unverified_dataset_id():
    dataset = {
        "id": "uci:1",
        "name": "Sample",
        "source": "UCI",
        "url": "https://archive.ics.uci.edu/dataset/1/sample",
        "download_url": "http://127.0.0.1/private",
    }

    response = request("POST", "/api/datasets/uci:1/download", json=dataset)

    assert response.status_code == 404
    assert "verified search" in response.json()["detail"]


def test_provider_status_reports_missing_kaggle_credentials(monkeypatch):
    monkeypatch.setattr(routes, "KAGGLE_USERNAME", None)
    monkeypatch.setattr(routes, "KAGGLE_KEY", None)
    response = request("GET", "/api/providers/status")
    assert response.status_code == 200
    providers = response.json()["providers"]
    assert providers["Kaggle"]["status"] == "credentials required"
    assert providers["OpenML"]["status"] == "connectivity is tested during search"


def test_compare_endpoint_accepts_verified_datasets_and_omits_optional_values():
    dataset = Dataset(
        id="uci:1",
        name="Sample",
        source=DatasetSource.UCI,
        description="Complete metadata for a sample dataset.",
        url="https://archive.ics.uci.edu/dataset/1/sample",
        license="CC BY 4.0",
        data_format="csv",
        rows=12,
        feature_count=1,
        features=["measurement"],
        target="label",
        task_types=["classification"],
    )
    from app.services.dataset_search import remember_verified_dataset

    remember_verified_dataset(dataset.model_copy(update={"metadata_verified": True}))
    response = request("POST", "/api/datasets/compare", json={"dataset_ids": [dataset.id]})
    assert response.status_code == 200
    compared = response.json()["datasets"][0]
    assert compared["feature_count"] == 1
    assert compared["download_available"] is False
    assert "size_bytes" not in compared


def test_compare_endpoint_rejects_incomplete_metadata():
    response = request("POST", "/api/datasets/compare", json={"dataset_ids": ["uci:unknown"]})
    assert response.status_code == 404


def test_search_history_endpoint_returns_recorded_queries(monkeypatch, tmp_path):
    monkeypatch.setenv("SEARCH_HISTORY_DB", str(tmp_path / "history.sqlite3"))
    from app.services.search_history import record

    record("predict air pollution")
    response = request("GET", "/api/search/history")
    assert response.status_code == 200
    assert response.json()["items"][0]["description"] == "predict air pollution"
