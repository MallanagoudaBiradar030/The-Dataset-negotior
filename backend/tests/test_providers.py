import asyncio

import pytest

from app.models.schemas import DatasetSource, SearchRequest
from app.providers import huggingface, kaggle, openml, uci
from app.services import dataset_search


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def fake_client(monkeypatch, provider, payload):
    class Client:
        def __init__(self, **kwargs):
            self.payload = payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, *args, **kwargs):
            return FakeResponse(self.payload)

    monkeypatch.setattr(provider.httpx, "AsyncClient", Client)


def test_huggingface_search_normalizes_live_api_metadata(monkeypatch):
    fake_client(monkeypatch, huggingface, [{
        "id": "owner/sample",
        "cardData": {
            "description": "Sample text data",
            "task_categories": ["text-classification"],
            "features": [{"name": "text"}, {"name": "label"}],
            "license": "mit",
        },
        "downloads": 24,
    }])

    result = asyncio.run(huggingface.search("sample", 5))

    assert result[0].id == "hf:owner/sample"
    assert result[0].features == ["text", "label"]
    assert result[0].downloads == 24


def test_huggingface_string_feature_metadata_is_normalized(monkeypatch):
    fake_client(monkeypatch, huggingface, [{
        "id": "owner/sample",
        "cardData": {"features": "text"},
    }])

    result = asyncio.run(huggingface.search("sample", 5))

    assert result[0].features == ["text"]


def test_huggingface_mixed_feature_metadata_is_normalized(monkeypatch):
    fake_client(monkeypatch, huggingface, [{
        "id": "owner/sample",
        "cardData": {"features": [{"name": "text"}, "label"]},
    }])

    result = asyncio.run(huggingface.search("sample", 5))

    assert result[0].features == ["text", "label"]


def test_kaggle_search_requires_configured_credentials(monkeypatch):
    monkeypatch.setattr(kaggle, "KAGGLE_USERNAME", None)
    monkeypatch.setattr(kaggle, "KAGGLE_KEY", None)

    with pytest.raises(RuntimeError, match="requires"):
        asyncio.run(kaggle.search("sample", 5))


def test_kaggle_search_enriches_official_dataset_details(monkeypatch):
    monkeypatch.setattr(kaggle, "KAGGLE_USERNAME", "configured-user")
    monkeypatch.setattr(kaggle, "KAGGLE_KEY", "unit-test-value")

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, **kwargs):
            if url == kaggle.API_URL:
                return FakeResponse([{
                    "ref": "owner/sample",
                    "title": "Sample",
                    "subtitle": "Measurements for classification",
                    "licenseName": "CC BY 4.0",
                }])
            return FakeResponse({
                "title": "Verified sample",
                "description": "Measured values with verified columns.",
                "files": [{"name": "measurements.csv", "totalBytes": 2048}],
                "features": [{"name": "measurement"}, {"name": "label"}],
                "target": "label",
                "taskTypes": ["classification"],
                "totalRows": 50,
                "licenseName": "CC BY 4.0",
                "totalBytes": 2048,
            })

    monkeypatch.setattr(kaggle.httpx, "AsyncClient", Client)
    result = asyncio.run(kaggle.search("sample", 1))
    assert result[0].id == "kaggle:owner/sample"
    assert result[0].feature_count == 1
    assert result[0].features == ["measurement"]
    assert result[0].target == "label"
    assert result[0].rows == 50
    assert result[0].data_format == "csv"


def test_uci_search_normalizes_repository_api_response(monkeypatch):
    class Client:
        def __init__(self, **kwargs):
            self.responses = [
                {
                    "status": 200,
                    "data": [{"id": 53, "name": "Iris"}],
                },
                {
                    "status": 200,
                    "data": {
                        "name": "Iris",
                        "abstract": "Iris flower data",
                        "tasks": ["Classification"],
                        "characteristics": ["Tabular"],
                        "num_instances": 150,
                        "num_features": 4,
                        "variables": [
                            {"name": "sepal length", "role": "Feature"},
                            {"name": "class", "role": "Target", "type": "Categorical"},
                        ],
                        "data_url": "https://archive.ics.uci.edu/static/public/53/iris.zip",
                    },
                },
            ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, *args, **kwargs):
            return FakeResponse(self.responses.pop(0))

    monkeypatch.setattr(uci.httpx, "AsyncClient", Client)

    result = asyncio.run(uci.search("iris", 5))

    assert result[0].id == "uci:53"
    assert result[0].rows == 150
    assert result[0].target == "class"
    assert result[0].features == ["sepal length"]
    assert result[0].data_type == "Tabular"
    assert result[0].download_url.endswith("/iris.zip")
    assert result[0].url == "https://archive.ics.uci.edu/dataset/53"


def test_provider_failures_are_reported_independently(monkeypatch):
    async def broken(query, limit):
        raise RuntimeError("provider offline")

    async def available(query, limit):
        return []

    monkeypatch.setattr(dataset_search, "PROVIDERS", {
        DatasetSource.HUGGINGFACE: broken,
        DatasetSource.UCI: available,
    })
    request = SearchRequest(
        description="Find a classification dataset",
        sources=[DatasetSource.HUGGINGFACE, DatasetSource.UCI],
    )

    _, results, status = asyncio.run(dataset_search.search(request))

    assert results == []
    assert status[DatasetSource.HUGGINGFACE.value].startswith("unavailable")
    assert status[DatasetSource.UCI.value] == "tested successfully (0 raw results)"


def test_search_returns_at_most_five_ranked_recommendations(monkeypatch):
    from app.models.schemas import Dataset

    async def many_datasets(query, limit):
        return [
            Dataset(
                id=f"uci:{number}",
                name=f"Data {number}",
                source=DatasetSource.UCI,
                url=f"https://archive.ics.uci.edu/dataset/{number}/data",
                task_types=["Classification"],
                description="Verified classification dataset",
                license="CC BY 4.0",
                data_format="csv",
                feature_count=2,
                features=["feature_a", "feature_b"],
                target="label",
                target_type="categorical",
                rows=100,
            )
            for number in range(8)
        ]

    monkeypatch.setattr(dataset_search, "PROVIDERS", {DatasetSource.UCI: many_datasets})
    request = SearchRequest(
        description="classify data",
        sources=[DatasetSource.UCI],
    )

    _, results, _ = asyncio.run(dataset_search.search(request))

    assert len(results) == 5
    assert results == sorted(results, key=lambda item: (-item.score, item.dataset.name.lower()))


def test_openml_search_enriches_description_features_target_and_quality(monkeypatch):
    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, **kwargs):
            if url.startswith(f"{openml.API_URL}/data/list/"):
                return FakeResponse({"data": {"dataset": [{
                    "did": "61", "name": "iris", "format": "ARFF",
                    "NumberOfInstances": "150", "NumberOfFeatures": "5",
                }]}})
            if url.endswith("/data/61"):
                return FakeResponse({"data": {"data_set_description": {
                    "name": "iris", "description": "Iris flower measurements",
                    "default_target_attribute": "class", "licence": "CC BY 4.0",
                    "url": "https://www.openml.org/d/61", "file_id": "61",
                    "subject": "biology",
                }}})
            if url.endswith("/data/features/61"):
                return FakeResponse({"data_features": {"feature": [
                    {"name": "petal length", "data_type": "numeric", "is_target": "false"},
                    {"name": "class", "data_type": "nominal", "is_target": "true"},
                ]}})
            if url.endswith("/data/qualities/61"):
                return FakeResponse({"data_qualities": {"quality": [
                    {"name": "NumberOfInstances", "value": "150"},
                ]}})
            if url.endswith("/task/list/data.id/61"):
                return FakeResponse({"tasks": {"task": [{"task_type_id": "1"}]}})
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(openml.httpx, "AsyncClient", Client)

    result = asyncio.run(openml.search("iris", 5))

    assert len(result) == 1
    dataset = result[0]
    assert dataset.id == "openml:61"
    assert dataset.rows == 150
    assert dataset.feature_count == 1
    assert dataset.features == ["petal length"]
    assert dataset.target == "class"
    assert dataset.target_type == "categorical"
    assert dataset.task_types == ["classification"]
    assert dataset.download_url == "https://www.openml.org/data/v1/download/61"


def test_provider_get_retries_rate_limited_responses(monkeypatch):
    from app.providers.common import get_with_retries

    class Response:
        def __init__(self, status_code):
            self.status_code = status_code
            self.headers = {"retry-after": "0"}

    class Client:
        def __init__(self):
            self.calls = 0

        async def get(self, url, **kwargs):
            self.calls += 1
            return Response(429 if self.calls == 1 else 200)

    async def no_wait(_):
        return None

    monkeypatch.setattr("app.providers.common.asyncio.sleep", no_wait)
    client = Client()
    result = asyncio.run(get_with_retries(client, "https://provider.test"))
    assert result.status_code == 200
    assert client.calls == 2


def test_search_excludes_records_that_fail_metadata_eligibility(monkeypatch):
    async def incomplete(query, limit):
        return [Dataset(
            id="uci:incomplete",
            name="Incomplete",
            source=DatasetSource.UCI,
            url="https://archive.ics.uci.edu/dataset/1",
        )]

    monkeypatch.setattr(dataset_search, "PROVIDERS", {DatasetSource.UCI: incomplete})
    request = SearchRequest(
        description="classify images",
        sources=[DatasetSource.UCI],
    )
    _, results, _ = asyncio.run(dataset_search.search(request))
    assert results == []


def test_search_deduplicates_verified_records_across_providers(monkeypatch):
    from app.models.schemas import Dataset

    record = Dataset(
        id="openml:77",
        name="Verified data",
        source=DatasetSource.OPENML,
        description="A complete verified sample dataset.",
        url="https://www.openml.org/d/77",
        license="CC BY 4.0",
        data_format="ARFF",
        rows=20,
        feature_count=1,
        features=["measurement"],
        target="label",
        task_types=["classification"],
    )

    async def duplicate(query, limit):
        return [record]

    monkeypatch.setattr(dataset_search, "PROVIDERS", {
        DatasetSource.OPENML: duplicate,
        DatasetSource.UCI: duplicate,
    })
    request = SearchRequest(
        description="classify measurements",
        sources=[DatasetSource.OPENML, DatasetSource.UCI],
    )
    _, results, _ = asyncio.run(dataset_search.search(request))
    assert len(results) == 1
    assert results[0].dataset.metadata_verified is True

def test_huggingface_search_enriches_viewer_metadata(monkeypatch):
    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url, **kwargs):
            if url == huggingface.API_URL:
                return FakeResponse([{"id": "owner/air-quality", "downloads": 12}])
            if url.endswith("/info"):
                return FakeResponse({
                    "dataset_info": {
                        "default": {
                            "description": "Air quality measurements",
                            "features": {"pm25": {"dtype": "float32"}, "city": {"dtype": "string"}},
                        }
                    }
                })
            if url.endswith("/size"):
                return FakeResponse({"size": {"dataset": {"num_bytes": 2048}}})
            if url.endswith("/splits"):
                return FakeResponse({
                    "splits": [
                        {"split": "train", "num_examples": 100, "num_bytes": 1500},
                        {"split": "test", "num_examples": 20, "num_bytes": 548},
                    ]
                })
            if url.endswith("/tree/main"):
                return FakeResponse([{"path": "air-quality.csv"}])
            raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(huggingface.httpx, "AsyncClient", Client)

    result = asyncio.run(huggingface.search("air quality", 5))

    assert result[0].description == "Air quality measurements"
    assert result[0].features == ["pm25", "city"]
    assert result[0].rows == 120
    assert result[0].size_bytes == 2048
    assert result[0].data_type == "Tabular"
