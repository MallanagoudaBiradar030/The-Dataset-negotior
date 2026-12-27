import asyncio
import httpx
from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

BASE = "https://www.openml.org/api/v1/json"

def _one(payload, key):
    value = (payload.get(key) or {}) if isinstance(payload, dict) else {}
    if isinstance(value, list):
        return value[0] if value else {}
    return value if isinstance(value, dict) else {}

def _domain(name, description, tags):
    text = " ".join([name, description or "", *tags]).lower()
    for label, words in {
        "environment": ("air", "pollution", "climate", "environment", "weather"),
        "healthcare": ("health", "medical", "disease", "patient", "clinical"),
        "finance": ("finance", "bank", "credit", "stock", "financial"),
        "housing": ("house", "housing", "real estate", "property"),
        "transportation": ("traffic", "transport", "vehicle"),
        "retail": ("retail", "sales", "customer"),
        "education": ("student", "education", "school"),
        "biology": ("biology", "gene", "protein", "species"),
    }.items():
        if any(word in text for word in words):
            return label
    return next((tag for tag in tags if tag), "")

async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(f"{BASE}/data/list", params={"search": query, "limit": limit, "status": "active"})
        response.raise_for_status()
        payload = response.json()
        raw = _one(payload.get("data", {}), "dataset")
        items = raw if isinstance(raw, list) else ([raw] if raw else [])

        async def enrich(item):
            did = item.get("did")
            if not did:
                return None
            try:
                detail, features_payload, qualities_payload = await asyncio.gather(
                    client.get(f"{BASE}/data/{did}"),
                    client.get(f"{BASE}/data/features/{did}"),
                    client.get(f"{BASE}/data/qualities/{did}"),
                )
                for result in (detail, features_payload, qualities_payload):
                    result.raise_for_status()
                detail_data = _one(detail.json(), "data_set_description")
                feature_data = _one(features_payload.json(), "data_features")
                quality_data = _one(qualities_payload.json(), "data_qualities")
            except (httpx.HTTPError, ValueError):
                return None

            raw_features = feature_data.get("feature") or []
            if isinstance(raw_features, dict):
                raw_features = [raw_features]
            usable = [f for f in raw_features if isinstance(f, dict)]
            target_items = [f for f in usable if str(f.get("is_target", "false")).lower() == "true"]
            input_items = [f for f in usable if str(f.get("is_target", "false")).lower() != "true"
                           and str(f.get("is_ignore", "false")).lower() != "true"
                           and str(f.get("is_row_identifier", "false")).lower() != "true"]
            target = target_items[0] if target_items else None
            feature_names = [f.get("name") for f in input_items if f.get("name")]
            target_name = target.get("name") if target else detail_data.get("default_target_attribute")
            target_type = (target or {}).get("data_type") or (target or {}).get("type")
            target_type = str(target_type).lower() if target_type else ""
            tags = detail_data.get("tag") or []
            if isinstance(tags, str):
                tags = [tags]
            name = detail_data.get("name") or item.get("name") or ""
            description = detail_data.get("description") or ""
            license_name = detail_data.get("licence") or ""
            rows = quality_data.get("NumberOfInstances") or item.get("NumberOfInstances")
            num_features = quality_data.get("NumberOfFeatures") or item.get("NumberOfFeatures")
            num_classes = quality_data.get("NumberOfClasses") or item.get("NumberOfClasses")
            task = "classification" if str(num_classes or "").isdigit() and int(num_classes) > 1 else "regression"
            domain = _domain(name, description, tags)
            if not all([name, description, license_name, feature_names, target_name, target_type,
                        rows, num_features, domain, task]):
                return None
            try:
                rows = int(rows)
            except (ValueError, TypeError):
                return None
            if rows <= 0:
                return None
            return Dataset(
                id=f"openml:{did}", name=name, source=DatasetSource.OPENML,
                description=description, url=f"https://www.openml.org/d/{did}",
                task_types=[task], domain=domain, features=feature_names,
                target=str(target_name), target_type=target_type,
                data_type="Tabular", license=license_name, rows=rows,
                metadata={"openml_id": str(did), "num_features": num_features,
                          "num_classes": num_classes, "qualities": quality_data,
                          "version": detail_data.get("version")},
            )
        datasets = await asyncio.gather(*(enrich(item) for item in items[:limit]))
    return [dataset for dataset in datasets if dataset is not None]
