from pathlib import PurePosixPath

import httpx

from app.config import KAGGLE_KEY, KAGGLE_USERNAME, PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource
from app.providers.common import gather_provider_records, get_with_retries

API_URL = "https://www.kaggle.com/api/v1/datasets/list"
DETAIL_URL = "https://www.kaggle.com/api/v1/datasets/view"


async def search(query: str, limit: int) -> list[Dataset]:
    if not KAGGLE_USERNAME or not KAGGLE_KEY:
        raise RuntimeError("Kaggle requires KAGGLE_USERNAME and KAGGLE_KEY configuration.")

    async with httpx.AsyncClient(
        timeout=PROVIDER_TIMEOUT,
        auth=(KAGGLE_USERNAME, KAGGLE_KEY),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
    ) as client:
        response = await get_with_retries(
            client,
            API_URL, params={"search": query, "pageSize": limit}
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError("Kaggle returned an unexpected dataset list.")

        async def enrich(item: dict) -> Dataset | None:
            ref = item.get("ref")
            if not ref:
                return None
            detail = {}
            try:
                detail_response = await get_with_retries(client, f"{DETAIL_URL}/{ref}")
                detail_response.raise_for_status()
                detail_payload = detail_response.json()
                if isinstance(detail_payload, dict):
                    detail = detail_payload
            except (httpx.HTTPError, ValueError):
                # The list response is still useful when detail access is denied.
                pass

            files = detail.get("files") or detail.get("datasetFiles") or []
            if not isinstance(files, list):
                files = []
            file_names = [
                file.get("name") or file.get("fileName")
                for file in files if isinstance(file, dict)
            ]
            file_names = [name for name in file_names if isinstance(name, str)]
            file_sizes = [
                file.get("totalBytes") or file.get("size")
                for file in files if isinstance(file, dict)
                if isinstance(file.get("totalBytes") or file.get("size"), int)
            ]
            total_bytes = detail.get("totalBytes") or item.get("totalBytes")
            if not total_bytes and file_sizes:
                total_bytes = sum(file_sizes)
            description = (
                detail.get("description") or detail.get("subtitle")
                or item.get("subtitle")
            )
            formats = sorted({
                PurePosixPath(name).suffix.lstrip(".").casefold()
                for name in file_names if PurePosixPath(name).suffix
            })
            raw_features = detail.get("features") or detail.get("columns") or []
            features = [
                feature if isinstance(feature, str) else feature.get("name")
                for feature in raw_features if isinstance(feature, (str, dict))
            ] if isinstance(raw_features, list) else []
            features = [feature for feature in features if isinstance(feature, str) and feature]
            task_types = detail.get("taskTypes") or item.get("taskTypes") or []
            categories = detail.get("tags") or item.get("tags") or []
            if not task_types and isinstance(categories, list):
                task_types = [str(category) for category in categories if isinstance(category, str)]
            target = detail.get("target") or detail.get("targetColumn")
            features = [feature for feature in features if feature != target]
            target_status = (
                "supervised" if target else
                "unsupervised" if any("cluster" in str(task).casefold() for task in task_types)
                else None
            )
            rows = detail.get("totalRows") or detail.get("rowCount")
            try:
                rows = int(rows) if rows is not None else None
                feature_count = len(features) or None
            except (TypeError, ValueError):
                rows = None
                feature_count = None
            return Dataset(
                id=f"kaggle:{ref}",
                name=detail.get("title") or item.get("title") or ref,
                source=DatasetSource.KAGGLE,
                description=description,
                url=f"https://www.kaggle.com/datasets/{ref}",
                task_types=task_types if isinstance(task_types, list) else [str(task_types)],
                domain=detail.get("category") or item.get("category"),
                data_type="Tabular" if any(
                    name.lower().endswith((".csv", ".tsv", ".parquet", ".xlsx"))
                    for name in file_names if name
                ) else None,
                features=features,
                feature_count=feature_count,
                target=target,
                target_status=target_status,
                data_format=", ".join(formats) or None,
                license=detail.get("licenseName") or item.get("licenseName"),
                size_bytes=total_bytes if isinstance(total_bytes, int) else None,
                rows=rows,
                downloads=detail.get("downloadCount") or item.get("downloadCount"),
                last_updated=detail.get("lastUpdated") or item.get("lastUpdated"),
                metadata={
                    "owner": detail.get("ownerName") or item.get("ownerName"),
                    "files": file_names,
                    "file_count": len(files),
                    "feature_schema_verified": bool(features),
                    "unsupervised_verified": target_status == "unsupervised",
                },
            )

        return await gather_provider_records(
            (enrich(item) for item in payload[:limit] if isinstance(item, dict)),
            "Kaggle",
        )
