import re

from app.models.schemas import Dataset, DatasetRecommendation, ScoreFactors, TaskRequirements
from app.services.compatibility import check
from app.services.quality_analysis import analyze

# Every factor is measured on a 0-100 scale; weights sum to 1.0.
WEIGHTS = {
    "task_relevance": 0.30,
    "semantic_similarity": 0.25,
    "feature_compatibility": 0.20,
    "domain_relevance": 0.15,
    "metadata_completeness": 0.10,
}
SYNONYMS = {
    "house": {"home", "housing", "property", "real"},
    "price": {"cost", "value", "pricing"},
    "image": {"photo", "picture", "visual"},
    "text": {"language", "document", "sentence"},
    "prediction": {"predict", "forecast", "estimate"},
    "pollution": {"air", "airquality", "airpollution", "emissions", "pm25", "pm10"},
    "air": {"pollution", "airquality", "airpollution", "pm25", "pm10"},
    "quality": {"pollution", "airquality", "airpollution"},
    "environment": {"climate", "pollution", "emissions", "airquality"},
}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _semantic_score(dataset: Dataset, requirements: TaskRequirements) -> float:
    dataset_text = " ".join(
        [dataset.name, dataset.description or "", dataset.domain or "", dataset.data_type or "",
         *dataset.task_types, *dataset.features, *dataset.metadata.get("tags", [])]
    )
    requested = _tokens(requirements.description)
    # Ignore generic prompt words so they do not dilute the match score.
    requested -= {"need", "want", "dataset", "data", "project", "using", "for", "the", "and", "with"}
    expanded = requested | {
        synonym for token in requested for synonym in SYNONYMS.get(token, set())
    }
    available = _tokens(dataset_text)
    if not expanded:
        return 50.0
    return round(100 * len(expanded & available) / len(expanded), 1)


def _task_score(compatibility: dict, requirements: TaskRequirements) -> float:
    # An unspecified ML task is neutral, not a failed match.
    if requirements.task_type == "unknown":
        return 50.0
    if compatibility["status"] == "verified":
        return 100.0
    if compatibility["status"] == "inferred":
        return 75.0
    return 0.0


def _feature_score(dataset: Dataset, requirements: TaskRequirements, compatibility: dict) -> float:
    requested = {feature.casefold() for feature in requirements.features}
    available = {feature.casefold() for feature in dataset.features}
    if requested:
        return round(100 * len(requested & available) / len(requested), 1)
    if requirements.data_type:
        if dataset.data_type and requirements.data_type.casefold() == dataset.data_type.casefold():
            return 100.0
        if requirements.data_type.casefold() in " ".join(
            [dataset.name, dataset.description or "", *dataset.features]
        ).casefold():
            return 60.0
        return 0.0
    # No feature or format was requested. Give partial credit for documented features.
    return 50.0 if dataset.features else 25.0


def _domain_score(dataset: Dataset, requirements: TaskRequirements) -> float:
    if not requirements.domain:
        return 50.0
    searchable = " ".join(
        [dataset.domain or "", dataset.name, dataset.description or "", *dataset.metadata.get("tags", [])]
    ).casefold()
    domain_terms = {
        "environment": ("environment", "pollution", "air quality", "air pollution", "climate", "emission"),
        "housing": ("housing", "house", "property", "real estate"),
        "healthcare": ("health", "medical", "clinical", "patient", "disease"),
        "finance": ("finance", "financial", "stock", "credit"),
        "transportation": ("traffic", "transport", "vehicle", "driving"),
        "retail": ("retail", "customer", "shopping", "sales"),
    }
    terms = domain_terms.get(requirements.domain, (requirements.domain,))
    return 100.0 if any(term in searchable for term in terms) else 0.0


def recommend(dataset: Dataset, requirements: TaskRequirements) -> DatasetRecommendation:
    compatibility = check(dataset, requirements)
    quality = analyze(dataset)
    factors = ScoreFactors(
        task_relevance=_task_score(compatibility, requirements),
        semantic_similarity=_semantic_score(dataset, requirements),
        feature_compatibility=_feature_score(dataset, requirements, compatibility),
        domain_relevance=_domain_score(dataset, requirements),
        metadata_completeness=float(quality["score"]),
    )
    contributions = {
        key: getattr(factors, key) * weight
        for key, weight in WEIGHTS.items()
    }
    score = round(sum(contributions.values()), 1)

    dataset_text = " ".join(
        [dataset.name, dataset.description or "", dataset.domain or "", dataset.data_type or "",
         *dataset.task_types, *dataset.features, *dataset.metadata.get("tags", [])]
    )
    overlap = _tokens(requirements.description) & _tokens(dataset_text)
    matched = ", ".join(sorted(overlap)[:5]) or "available repository metadata"
    matched_requirements = []
    if compatibility["task_match"] and requirements.task_type != "unknown":
        matched_requirements.append(requirements.task_type)
    if compatibility["data_match"] and requirements.data_type:
        matched_requirements.append(f"{requirements.data_type} data")
    feature_matches = {feature.casefold() for feature in requirements.features} & {
        feature.casefold() for feature in dataset.features
    }
    if feature_matches:
        matched_requirements.append("features " + ", ".join(sorted(feature_matches)))
    satisfies = ", ".join(matched_requirements) or "the requested topic"
    explanation = (
        f"Weighted match for {satisfies}; related terms: {matched}. "
        f"Task {factors.task_relevance:.0f}% × 30%, semantic {factors.semantic_similarity:.0f}% × 25%, "
        f"features {factors.feature_compatibility:.0f}% × 20%, domain {factors.domain_relevance:.0f}% × 15%, "
        f"metadata {factors.metadata_completeness:.0f}% × 10%. "
        f"Compatibility is {compatibility['status']}; {quality['assessment'].lower()}. "
        "Only repository metadata was assessed, not dataset contents."
    )
    return DatasetRecommendation(
        dataset=dataset, score=score, factors=factors, compatibility=compatibility,
        quality=quality, explanation=explanation,
    )


def rank(datasets: list[Dataset], requirements: TaskRequirements) -> list[DatasetRecommendation]:
    return sorted(
        (recommend(dataset, requirements) for dataset in datasets),
        key=lambda item: (-item.score, item.dataset.name.lower()),
    )
