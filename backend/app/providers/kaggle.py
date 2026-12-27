import httpx

from app.config import KAGGLE_KEY, KAGGLE_USERNAME, PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_URL = "https://www.kaggle.com/api/v1/datasets/list"


def _domain(name: str, description: str) -> str:
    text = f"{name} {description}".lower()
    domains = {
        "environment": ("air", "pollution", "climate", "weather", "environment"),
        "healthcare": ("health", "medical", "disease", "patient"),
        "finance": ("finance", "bank", "credit", "stock"),
        "housing": ("house", "housing", "property"),
        "transportation": ("traffic", "transport", "vehicle"),
        "biology": ("biology", "gene", "species"),
        "education": ("student", "education", "school"),
    }
    return next((key for key, terms in domains.items() if any(term in text for term in terms)), "")


async def search(query: str, limit: int) -> list[Dataset]:
    if not KAGGLE_USERNAME or not KAGGLE_KEY:
        raise RuntimeError("Configure KAGGLE_USERNAME and KAGGLE_KEY to search Kaggle.")
    async with httpx.AsyncClient(
        timeout=PROVIDER_TIMEOUT, auth=(KAGGLE_USERNAME, KAGGLE_KEY), follow_redirects=True
    ) as client:
        response = await client.get(API_URL, params={"search": query, "pageSize": limit})
        response.raise_for_status()
        payload = response.json()

    datasets = []
    for item in payload if isinstance(payload, list) else []:
        ref = item.get("ref")
        if not ref:
            continue
        name = item.get("title") or ref
        description = item.get("subtitle") or ""
        # Kaggle's listing API does not provide the schema, target, or row count.
        # Those records are intentionally excluded by the shared metadata completeness gate.
        datasets.append(Dataset(
            id=f"kaggle:{ref}", name=name, source=DatasetSource.KAGGLE,
            description=description, url=f"https://www.kaggle.com/datasets/{ref}",
            domain=_domain(name, description), license=item.get("licenseName"),
            size_bytes=item.get("totalBytes"), downloads=item.get("downloadCount"),
            last_updated=item.get("lastUpdated"),
            metadata={"owner": item.get("ownerName"), "metadata_enrichment": "listing endpoint only"},
        ))
    return datasets
