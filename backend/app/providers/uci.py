import asyncio

import httpx

from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_LIST_URL = "https://archive.ics.uci.edu/api/datasets/list"
API_DATASET_URL = "https://archive.ics.uci.edu/api/dataset"


def _as_text(value):
    """Normalize UCI metadata fields that may be strings or arrays."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set)):
        values = [_as_text(item) for item in value]
        return ", ".join(item for item in values if item) or None
    if isinstance(value, dict):
        return ", ".join(f"{key}: {item}" for key, item in value.items()) or None
    return str(value)


async def search(query: str, limit: int) -> list[Dataset]:
    """Search UCI's current list endpoint, then enrich results with dataset metadata."""
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(
            API_LIST_URL,
            params={"search": query, "filter": "python"},
        )
        response.raise_for_status()
        payload = response.json()

        if not isinstance(payload, dict) or payload.get("status") != 200:
            message = payload.get("message", "UCI returned an unexpected response") if isinstance(payload, dict) else "UCI returned an unexpected response"
            raise RuntimeError(message)

        items = (payload.get("data") or [])[:limit]

        async def fetch_details(item: dict) -> Dataset | None:
            identifier = item.get("id") or item.get("uci_id")
            name = item.get("name")
            if not identifier or not name:
                return None

            detail_response = await client.get(API_DATASET_URL, params={"id": identifier})
            detail_response.raise_for_status()
            detail_payload = detail_response.json()
            if not isinstance(detail_payload, dict) or detail_payload.get("status") != 200:
                return None

            metadata = detail_payload.get("data") or {}
            variables = metadata.get("variables") or []
            features = [
                variable.get("name", "")
                for variable in variables
                if isinstance(variable, dict)
                and variable.get("role") == "Feature"
                and variable.get("name")
            ]
            targets = [
                variable for variable in variables
                if isinstance(variable, dict)
                and variable.get("role") == "Target"
                and variable.get("name")
            ]
            target = ", ".join(str(variable["name"]) for variable in targets) or None
            target_types = {variable.get("type") for variable in targets if variable.get("type")}
            target_type = next(iter(target_types)) if len(target_types) == 1 else None
            tasks = metadata.get("tasks") or []
            if isinstance(tasks, str):
                tasks = [tasks]

            return Dataset(
                id=f"uci:{identifier}",
                name=_as_text(metadata.get("name")) or name,
                source=DatasetSource.UCI,
                description=_as_text(metadata.get("abstract") or metadata.get("description")),
                url=_as_text(metadata.get("repository_url")) or f"https://archive.ics.uci.edu/dataset/{identifier}",
                task_types=[str(task) for task in tasks] if isinstance(tasks, list) else [str(tasks)],
                domain=_as_text(metadata.get("area")),
                features=features,
                target=target,
                target_type=_as_text(target_type),
                data_type=_as_text(metadata.get("characteristics")),
                license=_as_text(metadata.get("license")),
                rows=metadata.get("num_instances"),
                download_url=_as_text(metadata.get("data_url")),
                last_updated=_as_text(metadata.get("last_updated")),
                metadata={
                    "uci_id": identifier,
                    "num_features": metadata.get("num_features"),
                    "dataset_doi": metadata.get("dataset_doi"),
                },
            )

        results = await asyncio.gather(*(fetch_details(item) for item in items))
    return [dataset for dataset in results if dataset is not None]
