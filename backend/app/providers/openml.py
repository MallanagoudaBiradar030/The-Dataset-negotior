import asyncio
from urllib.parse import quote

import httpx

from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource
from app.providers.common import gather_provider_records, get_with_retries

API_URL = "https://www.openml.org/api/v1/json"
TASK_NAMES = {
    "1": "classification",
    "2": "regression",
}


def _records(value) -> list[dict]:
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _feature_type(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.casefold()
    if any(term in normalized for term in ("nominal", "string", "categorical", "class")):
        return "categorical"
    if any(term in normalized for term in ("numeric", "real", "integer", "number")):
        return "numeric"
    return value


async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(
        timeout=PROVIDER_TIMEOUT,
        follow_redirects=True,
        limits=httpx.Limits(max_connections=12, max_keepalive_connections=6),
    ) as client:
        response = await get_with_retries(
            client,
            f"{API_URL}/data/list/data_name/{quote(query, safe='')}/limit/{limit}",
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise RuntimeError("OpenML returned an unexpected dataset list.")
        data = payload.get("data") or {}
        items = _records(data.get("dataset") if isinstance(data, dict) else None)

        async def enrich(item: dict) -> Dataset | None:
            identifier = item.get("did") or item.get("id")
            if not identifier:
                return None
            try:
                details_response, features_response = (
                    await asyncio.gather(
                        get_with_retries(client, f"{API_URL}/data/{identifier}"),
                        get_with_retries(client, f"{API_URL}/data/features/{identifier}"),
                    )
                )
                for detail_response in (details_response, features_response):
                    detail_response.raise_for_status()
                detail_payload = details_response.json()
                feature_payload = features_response.json()
            except (httpx.HTTPError, ValueError):
                return None
            try:
                qualities_response = await get_with_retries(
                    client, f"{API_URL}/data/qualities/{identifier}"
                )
                qualities_response.raise_for_status()
                quality_payload = qualities_response.json()
            except (httpx.HTTPError, ValueError):
                quality_payload = {}
            try:
                tasks_response = await get_with_retries(
                    client,
                    f"{API_URL}/task/list/data.id/{identifier}",
                )
                tasks_response.raise_for_status()
                task_payload = tasks_response.json()
            except (httpx.HTTPError, ValueError):
                task_payload = {}

            detail_data = detail_payload.get("data") if isinstance(detail_payload, dict) else {}
            details = detail_data.get("data_set_description") if isinstance(detail_data, dict) else {}
            details = details if isinstance(details, dict) else {}
            feature_data = feature_payload.get("data_features") if isinstance(feature_payload, dict) else {}
            feature_records = _records(feature_data.get("feature") if isinstance(feature_data, dict) else None)
            feature_names = [
                feature.get("name") for feature in feature_records
                if isinstance(feature.get("name"), str) and feature.get("name")
            ]
            target_candidates = [
                feature for feature in feature_records
                if str(feature.get("is_target", "")).casefold() in {"true", "1"}
            ]
            target = details.get("default_target_attribute") or (
                target_candidates[0].get("name") if len(target_candidates) == 1 else None
            )
            target_feature = next(
                (feature for feature in feature_records if feature.get("name") == target),
                {},
            )
            feature_names = [name for name in feature_names if name != target]

            quality_data = quality_payload.get("data_qualities") if isinstance(quality_payload, dict) else {}
            quality_records = _records(quality_data.get("quality")) if isinstance(quality_data, dict) else []
            qualities = {
                str(record.get("name")): record.get("value")
                for record in quality_records if record.get("name") and record.get("value") is not None
            }
            tasks_data = task_payload.get("tasks") if isinstance(task_payload, dict) else {}
            task_records = _records(tasks_data.get("task")) if isinstance(tasks_data, dict) else []
            task_types = []
            for record in task_records:
                type_id = str(record.get("task_type_id") or "")
                task_name = record.get("task_type")
                label = TASK_NAMES.get(type_id) or (str(task_name).casefold() if task_name else None)
                if label and label not in task_types:
                    task_types.append(label)
            target_type = _feature_type(
                target_feature.get("data_type") or target_feature.get("type")
            )
            if not task_types and target:
                if target_type == "categorical":
                    task_types.append("classification")
                elif target_type == "numeric":
                    task_types.append("regression")
            target_status = (
                "supervised" if target else
                "unsupervised" if any("cluster" in task.casefold() for task in task_types)
                else None
            )
            format_name = item.get("format") or details.get("format")
            file_id = details.get("file_id")
            rows = item.get("NumberOfInstances") or qualities.get("NumberOfInstances")
            try:
                rows = int(rows) if rows is not None else None
            except (TypeError, ValueError):
                return None
            try:
                size = int(details.get("original_data_bytes")) if details.get("original_data_bytes") else None
            except (TypeError, ValueError):
                size = None
            page_url = details.get("url") or f"https://www.openml.org/d/{identifier}"
            return Dataset(
                id=f"openml:{identifier}",
                name=str(details.get("name") or item.get("name") or ""),
                source=DatasetSource.OPENML,
                description=details.get("description"),
                url=str(page_url),
                task_types=task_types,
                domain=details.get("subject"),
                features=feature_names,
                feature_count=len(feature_names) or None,
                target=str(target) if target else None,
                target_type=target_type,
                target_status=target_status,
                data_type="Tabular",
                data_format=str(format_name) if format_name else None,
                license=details.get("licence") or details.get("license"),
                size_bytes=size,
                rows=rows,
                last_updated=details.get("upload_date") or item.get("upload_date"),
                download_url=(
                    f"https://www.openml.org/data/v1/download/{file_id}"
                    if file_id else None
                ),
                metadata={
                    "openml_id": str(identifier),
                    "qualities": qualities,
                    "feature_schema_verified": bool(feature_names),
                    "unsupervised_verified": target_status == "unsupervised",
                },
            )

        return await gather_provider_records(
            (enrich(item) for item in items),
            "OpenML",
        )
