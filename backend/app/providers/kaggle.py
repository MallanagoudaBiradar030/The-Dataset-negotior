import asyncio

import httpx

from app.config import KAGGLE_KEY, KAGGLE_USERNAME, PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_URL = "https://www.kaggle.com/api/v1/datasets/list"
DETAIL_URL = "https://www.kaggle.com/api/v1/datasets/view"


async def search(query: str, limit: int) -> list[Dataset]:
    if not KAGGLE_USERNAME or not KAGGLE_KEY:
        raise RuntimeError("Kaggle requires KAGGLE_USERNAME and KAGGLE_KEY configuration.")

    async with httpx.AsyncClient(
        timeout=PROVIDER_TIMEOUT,
        auth=(KAGGLE_USERNAME, KAGGLE_KEY),
        follow_redirects=True,
    ) as client:
        response = await client.get(
            API_URL, params={"search": query, "pageSize": limit}
        )
        response.raise_for_status()
        payload = response.json()

        async def enrich(item: dict) -> Dataset | None:
            ref = item.get("ref")
            if not ref:
                return None
            detail = {}
            try:
                detail_response = await client.get(f"{DETAIL_URL}/{ref}")
                detail_response.raise_for_status()
                detail_payload = detail_response.json()
                if isinstance(detail_payload, dict):
                    detail = detail_payload
            except (httpx.HTTPError, ValueError):
                # The list response is still useful when detail access is denied.
                pass

            files = detail.get("files") or detail.get("datasetFiles") or []
            file_names = [
                file.get("name") or file.get("fileName")
                for file in files if isinstance(file, dict)
            ]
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
            return Dataset(
                id=f"kaggle:{ref}",
                name=detail.get("title") or item.get("title") or ref,
                source=DatasetSource.KAGGLE,
                description=description,
                url=f"https://www.kaggle.com/datasets/{ref}",
                task_types=detail.get("taskTypes") or [],
                domain=detail.get("category") or item.get("category"),
                data_type="Tabular" if any(
                    name.lower().endswith((".csv", ".tsv", ".parquet", ".xlsx"))
                    for name in file_names if name
                ) else None,
                license=detail.get("licenseName") or item.get("licenseName"),
                size_bytes=total_bytes if isinstance(total_bytes, int) else None,
                downloads=detail.get("downloadCount") or item.get("downloadCount"),
                last_updated=detail.get("lastUpdated") or item.get("lastUpdated"),
                metadata={
                    "owner": detail.get("ownerName") or item.get("ownerName"),
                    "files": file_names,
                    "file_count": len(files),
                },
            )

        datasets = await asyncio.gather(*(enrich(item) for item in payload[:limit]))
    return [dataset for dataset in datasets if dataset is not None]
