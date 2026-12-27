import httpx
from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_URL = "https://www.openml.org/api/v1/json/data/list"

async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(API_URL, params={"search": query, "limit": limit})
        response.raise_for_status()
        payload = response.json()
    data = payload.get("data") or {}
    items = data.get("dataset") or []
    if isinstance(items, dict):
        items = [items]
    results = []
    for item in items[:limit]:
        if not isinstance(item, dict) or not item.get("did"):
            continue
        identifier = str(item["did"])
        classes = item.get("NumberOfClasses")
        tasks = ["classification"] if classes not in (None, "", "0", 0, "1", 1) else []
        if classes in (None, "", "0", 0):
            tasks.append("regression")
        count = item.get("NumberOfInstances")
        results.append(Dataset(
            id=f"openml:{identifier}", name=item.get("name") or f"OpenML dataset {identifier}",
            source=DatasetSource.OPENML, description=item.get("description"),
            url=f"https://www.openml.org/d/{identifier}", task_types=tasks,
            data_type=item.get("format") or "Tabular", license=item.get("licence"),
            rows=int(count) if str(count or "").isdigit() else None,
            metadata={"openml_id": identifier, "num_features": item.get("NumberOfFeatures"),
                      "num_classes": classes, "version": item.get("version")},
        ))
    return results
