import re
import httpx

from app.config import PROVIDER_TIMEOUT
from app.models.schemas import Dataset, DatasetSource

API = "https://huggingface.co/api/datasets"
SERVER = "https://datasets-server.huggingface.co"


def _text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if item)
    return ""


def _domain(name, description, tags):
    text = " ".join([name, description, *tags]).casefold()
    mapping = {
        "environment": ("air", "pollution", "climate", "weather", "environment"),
        "healthcare": ("health", "medical", "disease", "patient", "clinical"),
        "finance": ("finance", "bank", "credit", "stock"),
        "housing": ("house", "housing", "property", "real estate"),
        "transportation": ("traffic", "transport", "vehicle"),
        "biology": ("biology", "gene", "protein", "species"),
        "education": ("student", "education", "school"),
    }
    return next((label for label, terms in mapping.items() if any(term in text for term in terms)), "")


def _task_types(tags, card):
    values = [str(tag).casefold().replace("_", " ") for tag in tags]
    templates = card.get("task_templates") or []
    for template in templates:
        if isinstance(template, dict):
            values.append(str(template.get("task") or "").casefold())
    tasks = []
    for tag in values:
        if "classification" in tag:
            tasks.append("classification")
        elif "regression" in tag:
            tasks.append("regression")
        elif "translation" in tag or "summarization" in tag or "text" in tag:
            tasks.append("natural language processing")
        elif "image" in tag or "object detection" in tag:
            tasks.append("computer vision")
        elif "time series" in tag or "forecast" in tag:
            tasks.append("time series forecasting")
    return list(dict.fromkeys(tasks))


async def search(query: str, limit: int) -> list[Dataset]:
    async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT, follow_redirects=True) as client:
        response = await client.get(API, params={"search": query, "limit": limit, "full": "true"})
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError("Hugging Face returned an unexpected dataset list.")
        records = payload[:limit]

        async def enrich(record):
            repo_id = record.get("id") or record.get("modelId")
            if not isinstance(repo_id, str) or "/" not in repo_id:
                return None
            try:
                detail_response = await client.get(f"{API}/{repo_id}")
                detail_response.raise_for_status()
                detail = detail_response.json()
            except (httpx.HTTPError, ValueError):
                detail = {}
            card = detail.get("cardData") or record.get("cardData") or {}
            if not isinstance(card, dict):
                card = {}
            tags = record.get("tags") or detail.get("tags") or []
            tags = [str(tag) for tag in tags if tag]
            name = repo_id
            description = _text(card.get("description") or card.get("task_categories") or card.get("pretty_name"))
            dataset_info = card.get("dataset_info") or {}
            if isinstance(dataset_info, list):
                dataset_info = dataset_info[0] if dataset_info else {}
            if not isinstance(dataset_info, dict):
                dataset_info = {}
            raw_features = dataset_info.get("features") or card.get("features") or {}
            if isinstance(raw_features, dict):
                features = list(raw_features.keys())
            elif isinstance(raw_features, list):
                features = [str(item.get("name") if isinstance(item, dict) else item)
                            for item in raw_features if item]
            else:
                features = []
            target = _text(card.get("target") or card.get("target_column") or card.get("label_column"))
            if not target and isinstance(card.get("task_templates"), list):
                target = next((_text(item.get("target_column"))
                               for item in card["task_templates"]
                               if isinstance(item, dict) and item.get("target_column")), "")
            target_type = ""
            if target and isinstance(raw_features, dict):
                feature_info = raw_features.get(target)
                if isinstance(feature_info, dict):
                    target_type = _text(feature_info.get("dtype") or feature_info.get("_type"))
                elif isinstance(feature_info, str):
                    target_type = feature_info
            splits = dataset_info.get("splits") or {}
            rows = None
            if isinstance(splits, dict):
                counts = [part.get("num_examples") for part in splits.values()
                          if isinstance(part, dict) and isinstance(part.get("num_examples"), int)]
                if counts:
                    rows = sum(counts)
            elif isinstance(splits, list):
                counts = [part.get("num_examples") for part in splits
                          if isinstance(part, dict) and isinstance(part.get("num_examples"), int)]
                if counts:
                    rows = sum(counts)
            license_name = _text(card.get("license"))
            if isinstance(card.get("licenses"), list) and not license_name:
                license_name = _text(card["licenses"])
            tasks = _task_types(tags, card)
            domain = _domain(name, description, tags)
            data_type = "Tabular" if features else (
                "Image" if any("image" in tag.casefold() for tag in tags) else
                "Text" if any("text" in tag.casefold() for tag in tags) else ""
            )
            downloads = record.get("downloads")
            return Dataset(
                id=f"hf:{repo_id}", name=name, source=DatasetSource.HUGGINGFACE,
                description=description, url=f"https://huggingface.co/datasets/{repo_id}",
                task_types=tasks, domain=domain, features=features,
                target=target, target_type=target_type, data_type=data_type,
                license=license_name, rows=rows, downloads=downloads if isinstance(downloads, int) else None,
                last_updated=record.get("lastModified"),
                metadata={"tags": tags, "likes": record.get("likes"), "repository_id": repo_id},
            )

        results = await __import__("asyncio").gather(*(enrich(record) for record in records))
    return [item for item in results if item is not None]
