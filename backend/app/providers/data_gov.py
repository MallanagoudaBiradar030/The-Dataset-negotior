import httpx
from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_URL = "https://catalog.data.gov/api/3/action/package_search"

async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(API_URL, params={"q": query, "rows": limit})
        response.raise_for_status()
        payload = response.json()
    if not payload.get("success"):
        raise RuntimeError("Data.gov catalog search was unsuccessful")
    results = []
    for item in (payload.get("result") or {}).get("results", [])[:limit]:
        identifier = item.get("id")
        if not identifier:
            continue
        resources = item.get("resources") or []
        resource = next((r for r in resources if isinstance(r, dict) and
                         str(r.get("format", "")).lower() in {"csv", "parquet", "json", "xlsx"}),
                        next((r for r in resources if isinstance(r, dict) and r.get("url")), {}))
        tags = [tag.get("name", "") for tag in item.get("tags", []) if isinstance(tag, dict)]
        results.append(Dataset(
            id=f"datagov:{identifier}", name=item.get("title") or identifier,
            source=DatasetSource.DATA_GOV, description=item.get("notes"),
            url=item.get("url") or f"https://catalog.data.gov/dataset/{identifier}",
            domain=", ".join(tags[:5]) or (item.get("organization") or {}).get("title"),
            data_type=resource.get("format") or None, license=item.get("license_title"),
            download_url=resource.get("url") or None,
            last_updated=item.get("metadata_modified") or item.get("metadata_created"),
            metadata={"resource_count": len(resources), "tags": tags,
                      "organization": (item.get("organization") or {}).get("title")},
        ))
    return results
