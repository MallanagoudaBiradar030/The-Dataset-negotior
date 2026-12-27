import asyncio

import httpx

from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_URL = "https://huggingface.co/api/datasets"
VIEWER_URL = "https://datasets-server.huggingface.co"


def _features(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [str(name) for name in value]
    if isinstance(value, list):
        return [
            str(item if isinstance(item, str) else item.get("name", ""))
            for item in value
            if isinstance(item, str) or isinstance(item, dict)
            if isinstance(item, str) or item.get("name")
        ]
    return []


def _first_dict(value) -> dict:
    if isinstance(value, dict):
        if "default" in value and isinstance(value["default"], dict):
            return value["default"]
        if value and all(isinstance(item, dict) for item in value.values()):
            return next(iter(value.values()))
        return value
    return {}


async def _optional_json(client: httpx.AsyncClient, endpoint: str, dataset_id: str) -> dict:
    try:
        response = await client.get(
            f"{VIEWER_URL}/{endpoint}",
            params={"dataset": dataset_id},
        )
        response.raise_for_status()
        payload = response.json()
        return payload if isinstance(payload, dict) else {}
    except (httpx.HTTPError, ValueError):
        # Viewer metadata is optional: retain the Hub search result if a
        # dataset is private, gated, unsupported, or not yet processed.
        return {}


async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(API_URL, params={"search": query, "limit": limit})
        response.raise_for_status()
        payload = response.json()

        async def enrich(item: dict) -> Dataset | None:
            identifier = item.get("id")
            if not identifier:
                return None

            info_payload, size_payload, splits_payload = await asyncio.gather(
                _optional_json(client, "info", identifier),
                _optional_json(client, "size", identifier),
                _optional_json(client, "splits", identifier),
            )
            card = item.get("cardData") or {}
            info = _first_dict(info_payload.get("dataset_info"))
            size = size_payload.get("size") or {}
            if isinstance(size, dict) and identifier in size:
                size = size[identifier]
            if not isinstance(size, dict):
                size = {}

            raw_features = card.get("features") or info.get("features") or {}
            features = _features(raw_features)
            splits = splits_payload.get("splits") or []
            row_counts = [
                split.get("num_examples")
                for split in splits
                if isinstance(split, dict) and isinstance(split.get("num_examples"), int)
            ]
            split_bytes = [
                split.get("num_bytes")
                for split in splits
                if isinstance(split, dict) and isinstance(split.get("num_bytes"), int)
            ]
            rows = sum(row_counts) if row_counts else None
            size_bytes = (
                size.get("dataset", {}).get("num_bytes")
                if isinstance(size.get("dataset"), dict)
                else None
            )
            if size_bytes is None:
                size_bytes = sum(split_bytes) if split_bytes else (
                    info.get("dataset_size") or info.get("download_size")
                )

            tags = item.get("tags") or []
            task_types = card.get("task_categories") or [
                tag.removeprefix("task_categories:").replace("-", " ")
                for tag in tags if tag.startswith("task_categories:")
            ]
            if isinstance(task_types, str):
                task_types = [task_types]
            license_name = card.get("license") or next(
                (tag.removeprefix("license:") for tag in tags if tag.startswith("license:")),
                None,
            )
            return Dataset(
                id=f"hf:{identifier}",
                name=identifier,
                source=DatasetSource.HUGGINGFACE,
                description=card.get("description") or info.get("description"),
                url=f"https://huggingface.co/datasets/{identifier}",
                task_types=task_types,
                domain=card.get("domain"),
                features=features,
                target=card.get("target"),
                data_type=card.get("data_type") or ("Tabular" if features else None),
                license=license_name,
                size_bytes=size_bytes if isinstance(size_bytes, int) else None,
                rows=rows,
                downloads=item.get("downloads"),
                last_updated=item.get("lastModified"),
                metadata={
                    "tags": tags,
                    "viewer_info_available": bool(info),
                    "viewer_splits_available": bool(splits),
                    "viewer_size_available": bool(size),
                },
            )

        datasets = await asyncio.gather(*(enrich(item) for item in payload[:limit]))
    return [dataset for dataset in datasets if dataset is not None]
