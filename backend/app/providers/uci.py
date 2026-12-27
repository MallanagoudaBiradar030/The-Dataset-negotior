import asyncio
import httpx
from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_LIST_URL = "https://archive.ics.uci.edu/api/datasets/list"
API_DATASET_URL = "https://archive.ics.uci.edu/api/dataset"

def _domain(metadata):
    area = metadata.get("area")
    if isinstance(area, str) and area.strip():
        return area.strip()
    text = " ".join([str(metadata.get("name") or ""), str(metadata.get("abstract") or "")]).lower()
    for label, terms in {
        "environment": ("air", "pollution", "climate", "environment", "weather"),
        "healthcare": ("health", "medical", "disease", "patient"),
        "finance": ("finance", "bank", "credit", "stock"),
        "housing": ("house", "housing", "property"),
        "transportation": ("traffic", "transport", "vehicle"),
        "education": ("student", "education", "school"),
        "biology": ("biology", "gene", "species"),
    }.items():
        if any(term in text for term in terms):
            return label
    return ""

async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(API_LIST_URL, params={"search": query, "filter": "python"})
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("status") != 200:
            raise RuntimeError("UCI returned an unexpected search response")
        items = (payload.get("data") or [])[:limit]

        async def enrich(item):
            identifier = item.get("id") or item.get("uci_id")
            if not identifier:
                return None
            try:
                detail = await client.get(API_DATASET_URL, params={"id": identifier})
                detail.raise_for_status()
                detail_payload = detail.json()
            except (httpx.HTTPError, ValueError):
                return None
            if not isinstance(detail_payload, dict) or detail_payload.get("status") != 200:
                return None
            meta = detail_payload.get("data") or {}
            variables = meta.get("variables") or []
            features = [v.get("name") for v in variables
                        if isinstance(v, dict) and v.get("role") == "Feature" and v.get("name")]
            targets = [v for v in variables if isinstance(v, dict)
                       and v.get("role") == "Target" and v.get("name")]
            target = ", ".join(v["name"] for v in targets)
            target_types = {str(v.get("type") or "").lower() for v in targets if v.get("type")}
            target_type = next(iter(target_types)) if len(target_types) == 1 else ""
            tasks = meta.get("tasks") or []
            if isinstance(tasks, str):
                tasks = [tasks]
            tasks = [str(task).lower() for task in tasks if task]
            characteristics = meta.get("characteristics")
            if isinstance(characteristics, list):
                characteristics = ", ".join(str(v) for v in characteristics if v)
            elif characteristics is not None and not isinstance(characteristics, str):
                characteristics = str(characteristics)
            name = meta.get("name") or item.get("name") or ""
            description = meta.get("abstract") or meta.get("description") or ""
            license_name = meta.get("license") or ""
            domain = _domain(meta)
            rows = meta.get("num_instances")
            try:
                rows = int(rows)
            except (ValueError, TypeError):
                return None
            if not all([name, description, license_name, features, target, target_type,
                        characteristics, rows > 0, domain, tasks]):
                return None
            return Dataset(
                id=f"uci:{identifier}", name=name, source=DatasetSource.UCI,
                description=description,
                url=meta.get("repository_url") or f"https://archive.ics.uci.edu/dataset/{identifier}",
                task_types=tasks, domain=domain, features=features, target=target,
                target_type=target_type, data_type=characteristics,
                license=license_name, rows=rows, download_url=meta.get("data_url"),
                metadata={"uci_id": identifier, "num_features": meta.get("num_features"),
                          "dataset_doi": meta.get("dataset_doi")},
            )
        results = await asyncio.gather(*(enrich(item) for item in items))
    return [dataset for dataset in results if dataset is not None]
