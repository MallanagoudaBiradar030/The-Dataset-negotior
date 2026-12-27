import math
import re

from app.config import KAGGLE_KEY, KAGGLE_USERNAME, MAX_DOWNLOAD_BYTES
from app.models.schemas import (
    Dataset,
    DatasetRecommendation,
    ScoreFactors,
    TaskRequirements,
    WeightedContributions,
)
from app.services.compatibility import check
from app.services.quality_analysis import analyze
from app.services.semantic_similarity import similarity

WEIGHTS = {
    "task_relevance": 0.25,
    "semantic_similarity": 0.20,
    "feature_compatibility": 0.20,
    "metadata_quality": 0.15,
    "domain_relevance": 0.10,
    "usability": 0.10,
}

TASK_ALIASES = {
    "classification": {"classification", "classify", "text classification"},
    "regression": {"regression", "predictive modeling", "numeric prediction"},
    "clustering": {"clustering", "cluster analysis"},
    "time series forecasting": {"forecasting", "time series", "time-series forecasting"},
    "natural language processing": {"nlp", "text classification", "sentiment analysis"},
    "computer vision": {"image classification", "object detection", "computer vision"},
}
DOMAIN_ALIASES = {
    "housing": {"housing", "house", "property", "real estate"},
    "healthcare": {"health", "medical", "clinical", "patient", "disease", "biology"},
    "environment": {"environment", "air", "pollution", "climate", "weather"},
    "agriculture": {"agriculture", "crop", "farm", "yield", "soil"},
    "transportation": {"transportation", "traffic", "transport", "vehicle", "driving"},
    "finance": {"finance", "financial", "stock", "credit"},
    "retail": {"retail", "customer", "shopping", "sales"},
    "news": {"news", "misinformation", "media"},
}
SUPPORTED_FORMATS = {
    "arff", "csv", "json", "jsonl", "parquet", "tsv", "xlsx", "zip"
}


def _task_score(dataset: Dataset, requirements: TaskRequirements) -> float:
    if requirements.task_type == "unknown":
        return 50.0
    labels = " ".join(dataset.task_types).casefold().replace("-", " ")
    if requirements.task_type in labels:
        return 100.0
    aliases = TASK_ALIASES.get(requirements.task_type, set())
    if any(alias in labels for alias in aliases):
        return 90.0
    if dataset.target_status == "unsupervised" and requirements.task_type in {
        "clustering", "recommendation systems"
    }:
        return 100.0
    return 0.0


def _feature_score(dataset: Dataset, requirements: TaskRequirements) -> float:
    requested = {name.casefold().strip() for name in requirements.features if name.strip()}
    available = {name.casefold().strip() for name in dataset.features}
    if requested:
        return round(100 * len(requested & available) / len(requested), 2)
    return round(min(100.0, 40 + 10 * math.log2(max(dataset.feature_count or 1, 1))), 2)


def _domain_score(dataset: Dataset, requirements: TaskRequirements) -> float:
    if not requirements.domain:
        return 50.0
    requested_terms = DOMAIN_ALIASES.get(
        requirements.domain.casefold(), {requirements.domain.casefold()}
    )
    if dataset.domain:
        normalized_domain = dataset.domain.casefold()
        return 100.0 if any(term in normalized_domain for term in requested_terms) else 0.0
    dataset_text = " ".join(
        [dataset.name, dataset.description or "", *dataset.task_types]
    ).casefold()
    if any(term in dataset_text for term in requested_terms):
        return 100.0
    return 0.0


def _usability_score(dataset: Dataset) -> float:
    extensions = {
        extension.strip().casefold().lstrip(".")
        for extension in (dataset.data_format or "").split(",")
    }
    score = 45.0 if extensions & SUPPORTED_FORMATS else 20.0
    if dataset.download_url:
        score += 40
    elif dataset.source.value == "Kaggle":
        score += 25 if KAGGLE_USERNAME and KAGGLE_KEY else 5
    else:
        score += 10
    if dataset.size_bytes and dataset.size_bytes > 2 * 1024**3:
        score -= 15
    if dataset.size_bytes and dataset.size_bytes > MAX_DOWNLOAD_BYTES:
        score -= 10
    if dataset.license and any(
        term in dataset.license.casefold()
        for term in ("non-commercial", "noncommercial", "research only", "no derivatives")
    ):
        score -= 15
    if "gated" in dataset.metadata.get("tags", []):
        score -= 35
    return max(0.0, min(100.0, score))


def _dataset_text(dataset: Dataset) -> str:
    tags = dataset.metadata.get("tags", [])
    return " ".join(
        [
            dataset.name,
            dataset.description or "",
            dataset.domain or "",
            dataset.data_type or "",
            *dataset.task_types,
            *dataset.features,
            *(str(tag) for tag in tags if isinstance(tag, str)),
        ]
    )


def recommend(dataset: Dataset, requirements: TaskRequirements) -> DatasetRecommendation:
    compatibility = check(dataset, requirements)
    quality = analyze(dataset)
    factors = ScoreFactors(
        task_relevance=_task_score(dataset, requirements),
        semantic_similarity=similarity(requirements.description, _dataset_text(dataset)),
        feature_compatibility=_feature_score(dataset, requirements),
        metadata_quality=float(quality["score"]),
        domain_relevance=_domain_score(dataset, requirements),
        usability=_usability_score(dataset),
    )
    contributions = WeightedContributions(
        **{
            key: getattr(factors, key) * weight
            for key, weight in WEIGHTS.items()
        }
    )
    score = round(sum(getattr(contributions, key) for key in WEIGHTS), 4)
    matched = sorted(
        {name.casefold() for name in requirements.features}
        & {name.casefold() for name in dataset.features}
    )
    details = (
        f"Verified task labels: {', '.join(dataset.task_types)}. "
        f"Matched requested features: {', '.join(matched) if matched else 'none explicitly requested'}. "
        f"Metadata quality: {quality['score']}/100. "
        "Scores use provider metadata and do not assess dataset contents."
    )
    return DatasetRecommendation(
        dataset=dataset,
        score=score,
        factors=factors,
        weighted_contributions=contributions,
        compatibility=compatibility,
        quality=quality,
        explanation=details,
    )


def rank(
    datasets: list[Dataset], requirements: TaskRequirements
) -> list[DatasetRecommendation]:
    return sorted(
        (recommend(dataset, requirements) for dataset in datasets),
        key=lambda item: (-item.score, item.dataset.name.casefold()),
    )
