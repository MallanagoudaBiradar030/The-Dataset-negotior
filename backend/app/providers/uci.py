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
    text = " ".join([
        str(metadata.get("name") or ""),
        str(metadata.get("abstract") or ""),
    ]).casefold()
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


def _target_type(value):
    value = str(value or "").casefold()
    if any(term in value for term in ("integer", "real", "continuous", "numeric", "float")):
        return "numeric"
    if any(term in value for term in ("categorical", "nominal", "string", "binary")):
        return "categorical"
    return value


async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(API_LIST_URL, params={"search": query, "filter": "python"})
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("status") != 200:
            raise RuntimeError("UCI returned an unexpected search response")
        items = payload.get("data") or []
        if isinstance(items, dict):
            items = [items]
        items = items[:limit]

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
            if isinstance(variables, dict):
                variables = [variables]
            features = [
                variable.get("name") for variable in variables
                if isinstance(variable, dict)
                and str(variable.get("role", "")).casefold() == "feature"
                and variable.get("name")
            ]
            targets = [
                variable for variable in variables
                if isinstance(variable, dict)
                and str(variable.get("role", "")).casefold() == "target"
                and variable.get("name")
            ]
            target = ", ".join(variable["name"] for variable in targets) or None
            target_types = {_target_type(variable.get("type")) for variable in targets if variable.get("type")}
            target_type = next(iter(target_types)) if len(target_types) == 1 else None
            raw_tasks = meta.get("tasks") or []
            if isinstance(raw_tasks, str):
                raw_tasks = [raw_tasks]
            tasks = [str(task).casefold() for task in raw_tasks if task]
            characteristics = meta.get("characteristics")
            if isinstance(characteristics, list):
                characteristics = ", ".join(str(value) for value in characteristics if value)
            name = meta.get("name") or item.get("name") or f"UCI dataset {identifier}"
            description = meta.get("abstract") or meta.get("description") or None
            license_name = meta.get("license") or None
            rows_value = meta.get("num_instances")
            try:
                rows = int(rows_value) if rows_value is not None else None
            except (ValueError, TypeError):
                rows = None
            domain = _domain(meta) or None
            return Dataset(
                id=f"uci:{identifier}", name=name, source=DatasetSource.UCI,
                description=description,
                url=meta.get("repository_url") or f"https://archive.ics.uci.edu/dataset/{identifier}",
                task_types=tasks, domain=domain, features=features, target=target,
                target_type=target_type, data_type="Tabular",
                license=license_name, rows=rows if rows and rows > 0 else None,
                download_url=meta.get("data_url"),
                metadata={"uci_id": identifier, "num_features": meta.get("num_features"),
                          "characteristics": characteristics, "dataset_doi": meta.get("dataset_doi")},
            )

        results = await asyncio.gather(*(enrich(item) for item in items))
    return [dataset for dataset in results if dataset is not None]
