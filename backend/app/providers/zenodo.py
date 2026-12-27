import httpx
from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_URL = "https://zenodo.org/api/records"

async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(API_URL, params={"q": query, "size": limit, "type": "dataset"})
        response.raise_for_status()
        payload = response.json()
    results = []
    for item in ((payload.get("hits") or {}).get("hits") or [])[:limit]:
        metadata = item.get("metadata") or {}
        identifier = item.get("id")
        if not identifier:
            continue
        files = item.get("files") or []
        sizes = [f.get("size", 0) for f in files if isinstance(f, dict) and isinstance(f.get("size"), int)]
        download = next((f.get("links", {}).get("self") for f in files
                         if isinstance(f, dict) and f.get("links", {}).get("self")), None)
        license_info = metadata.get("license") or {}
        license_name = license_info if isinstance(license_info, str) else license_info.get("id") or license_info.get("title")
        keywords = metadata.get("keywords") or []
        results.append(Dataset(
            id=f"zenodo:{identifier}", name=metadata.get("title") or f"Zenodo record {identifier}",
            source=DatasetSource.ZENODO, description=metadata.get("description"),
            url=item.get("links", {}).get("html") or f"https://zenodo.org/records/{identifier}",
            domain=", ".join(keywords[:6]) if keywords else None, license=license_name,
            size_bytes=sum(sizes) or None, last_updated=metadata.get("publication_date") or item.get("updated"),
            download_url=download,
            metadata={"keywords": keywords, "file_count": len(files),
                      "access_right": metadata.get("access_right"), "doi": metadata.get("doi")},
        ))
    return results
