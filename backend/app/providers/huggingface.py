import asyncio
from pathlib import PurePosixPath

import httpx

from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource
from app.providers.common import gather_provider_records, get_with_retries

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
        response = await get_with_retries(
            client,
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


async def _optional_files(client: httpx.AsyncClient, dataset_id: str) -> list[str]:
    try:
        response = await get_with_retries(
            client,
            f"{API_URL}/{dataset_id}/tree/main",
            params={"recursive": "false"},
        )
        response.raise_for_status()
        payload = response.json()
        return [
            item["path"] for item in payload
            if isinstance(item, dict) and isinstance(item.get("path"), str)
        ] if isinstance(payload, list) else []
    except (httpx.HTTPError, ValueError):
        return []


async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(
        timeout=PROVIDER_TIMEOUT,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=12, max_keepalive_connections=6),
    ) as client:
        response = await get_with_retries(client, API_URL, params={"search": query, "limit": limit})
        response.raise_for_status()
        payload = response.json()

        async def enrich(item: dict) -> Dataset | None:
            identifier = item.get("id")
            if not identifier:
                return None

            info_payload, size_payload, splits_payload, hub_files = await asyncio.gather(
                _optional_json(client, "info", identifier),
                _optional_json(client, "size", identifier),
                _optional_json(client, "splits", identifier),
                _optional_files(client, identifier),
            )
            card = item.get("cardData") or {}
            if not isinstance(card, dict):
                card = {}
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
            if not isinstance(tags, list):
                tags = []
            tags = [tag for tag in tags if isinstance(tag, str)]
            task_types = card.get("task_categories") or [
                tag.removeprefix("task_categories:").replace("-", " ")
                for tag in tags if tag.startswith("task_categories:")
            ]
            if isinstance(task_types, str):
                task_types = [task_types]
            task_types = [str(task) for task in task_types if isinstance(task, str)]
            license_name = card.get("license") or next(
                (tag.removeprefix("license:") for tag in tags if tag.startswith("license:")),
                None,
            )
            if isinstance(raw_features, dict):
                feature_schema = raw_features
            elif isinstance(raw_features, list):
                feature_schema = {
                    item["name"]: item for item in raw_features
                    if isinstance(item, dict) and isinstance(item.get("name"), str)
                }
            else:
                feature_schema = {}
            target = (
                card.get("target") or card.get("target_column") or card.get("target_col")
                or info.get("target")
            )
            if not target and feature_schema:
                class_labels = [
                    name for name, spec in feature_schema.items()
                    if isinstance(spec, dict)
                    and str(spec.get("dtype", "")).casefold() == "classlabel"
                ]
                target = class_labels[0] if len(class_labels) == 1 else None
            features = [feature for feature in features if feature != target]
            target_status = (
                "supervised" if target else
                "unsupervised" if any(
                    term in " ".join(task_types).casefold()
                    for term in ("clustering", "unsupervised")
                ) else None
            )
            raw_formats = [
                tag.removeprefix("format:").casefold()
                for tag in tags if isinstance(tag, str) and tag.startswith("format:")
            ]
            format_names = sorted(set(raw_formats))
            file_names = card.get("data_files") or info.get("data_files") or hub_files
            if not isinstance(file_names, list):
                file_names = hub_files
            format_names.extend(
                PurePosixPath(path).suffix.lstrip(".").casefold()
                for entry in file_names
                for path in (
                    [entry] if isinstance(entry, str)
                    else [entry.get("path", entry.get("filename"))]
                    if isinstance(entry, dict) else []
                )
                if isinstance(path, str) and PurePosixPath(path).suffix
            )
            data_format = ", ".join(sorted(set(format_names))) or None
            return Dataset(
                id=f"hf:{identifier}",
                name=identifier,
                source=DatasetSource.HUGGINGFACE,
                description=card.get("description") or info.get("description"),
                url=f"https://huggingface.co/datasets/{identifier}",
                task_types=task_types,
                domain=card.get("domain"),
                features=features,
                feature_count=len(features) or None,
                target=target,
                target_status=target_status,
                target_type=(
                    str(feature_schema.get(target, {}).get("dtype"))
                    if target and isinstance(feature_schema.get(target), dict) else None
                ),
                data_type=card.get("data_type") or ("Tabular" if features else None),
                data_format=data_format,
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
                    "unsupervised_verified": target_status == "unsupervised",
                    "feature_schema_verified": bool(features),
                    "files": hub_files,
                },
            )

        if not isinstance(payload, list):
            raise RuntimeError("Hugging Face returned an unexpected search response.")
        return await gather_provider_records(
            (enrich(item) for item in payload[:limit] if isinstance(item, dict)),
            "Hugging Face",
        )
