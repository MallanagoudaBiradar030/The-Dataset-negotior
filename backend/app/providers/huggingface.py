import httpx

from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API_URL = "https://huggingface.co/api/datasets"


def _list(value) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return [str(key) for key in value]
    if isinstance(value, list):
        return [str(item.get("name") if isinstance(item, dict) else item).strip()
                for item in value if item]
    return []


def _domain(name: str, description: str, tags: list[str]) -> str:
    text = " ".join([name, description, *tags]).lower()
    domains = {
        "environment": ("air", "pollution", "climate", "weather", "environment"),
        "healthcare": ("health", "medical", "disease", "patient", "clinical"),
        "finance": ("finance", "bank", "credit", "stock"),
        "housing": ("house", "housing", "property", "real estate"),
        "transportation": ("traffic", "transport", "vehicle"),
        "biology": ("biology", "gene", "protein", "species"),
        "education": ("student", "education", "school"),
    }
    return next((key for key, terms in domains.items() if any(term in text for term in terms)), "")


async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(API_URL, params={"search": query, "limit": limit, "full": "true"})
        response.raise_for_status()
        payload = response.json()

    datasets = []
    for item in payload if isinstance(payload, list) else []:
        identifier = item.get("id")
        if not identifier:
            continue
        card = item.get("cardData") or {}
        tags = _list(item.get("tags"))
        description = card.get("description") or item.get("description") or ""
        features = _list(card.get("features"))
        task_types = _list(card.get("task_categories") or card.get("task_ids"))
        rows = card.get("rows") or card.get("num_rows") or item.get("rows")
        try:
            rows = int(rows) if rows is not None else None
        except (TypeError, ValueError):
            rows = None
        datasets.append(Dataset(
            id=f"hf:{identifier}", name=identifier, source=DatasetSource.HUGGINGFACE,
            description=description, url=f"https://huggingface.co/datasets/{identifier}",
            task_types=task_types, domain=card.get("domain") or _domain(identifier, description, tags),
            features=features, target=card.get("target") or card.get("target_column"),
            target_type=card.get("target_type"), data_type=card.get("data_type") or card.get("format"),
            license=card.get("license"), rows=rows, downloads=item.get("downloads"),
            last_updated=item.get("lastModified"),
            metadata={"tags": tags, "author": item.get("author")},
        ))
    return datasets
