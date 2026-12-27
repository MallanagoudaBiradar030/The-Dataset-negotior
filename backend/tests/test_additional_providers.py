import asyncio

from app.providers import data_gov, openml, zenodo


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def install_client(monkeypatch, provider, payload):
    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, *args, **kwargs):
            return Response(payload)

    monkeypatch.setattr(provider.httpx, "AsyncClient", Client)


def test_openml_search_maps_dataset_metadata(monkeypatch):
    install_client(monkeypatch, openml, {
        "data": {"dataset": [{
            "did": 61, "name": "Iris", "description": "Iris flower measurements",
            "NumberOfInstances": "150", "NumberOfFeatures": "5",
            "NumberOfClasses": "3", "format": "ARFF", "licence": "Public",
        }]}
    })
    result = asyncio.run(openml.search("iris", 5))
    assert result[0].id == "openml:61"
    assert result[0].rows == 150
    assert result[0].task_types == ["classification"]
    assert result[0].license == "Public"


def test_data_gov_search_maps_resources_and_tags(monkeypatch):
    install_client(monkeypatch, data_gov, {
        "success": True,
        "result": {"results": [{
            "id": "air-quality", "title": "Air Quality Data",
            "notes": "Daily air pollution observations",
            "license_title": "Public Domain",
            "tags": [{"name": "air quality"}, {"name": "pollution"}],
            "resources": [{"format": "CSV", "url": "https://example.gov/air.csv"}],
        }]}
    })
    result = asyncio.run(data_gov.search("air pollution", 5))
    assert result[0].id == "datagov:air-quality"
    assert result[0].data_type == "CSV"
    assert result[0].download_url.endswith("air.csv")
    assert "air quality" in result[0].domain


def test_zenodo_search_maps_record_files_and_license(monkeypatch):
    install_client(monkeypatch, zenodo, {
        "hits": {"hits": [{
            "id": 123, "links": {"html": "https://zenodo.org/records/123"},
            "metadata": {"title": "Urban Air Quality", "description": "PM2.5 readings",
                         "keywords": ["air quality", "PM2.5"],
                         "license": {"id": "cc-by-4.0"}, "publication_date": "2025-01-01"},
            "files": [{"size": 2048, "links": {"self": "https://zenodo.org/api/files/air.csv"}}],
        }]}
    })
    result = asyncio.run(zenodo.search("air quality", 5))
    assert result[0].id == "zenodo:123"
    assert result[0].size_bytes == 2048
    assert result[0].license == "cc-by-4.0"
    assert result[0].download_url.endswith("air.csv")
