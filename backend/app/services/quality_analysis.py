from app.models.schemas import Dataset


def analyze(dataset: Dataset) -> dict:
    description_length = len((dataset.description or "").strip())
    description_score = min(100, 40 + description_length / 5)
    feature_score = min(100, 60 + (dataset.feature_count or 0) * 2)
    checks = {
        "description": description_length > 0,
        "license": bool(dataset.license),
        "feature_schema": bool(dataset.features and dataset.feature_count),
        "target_definition": bool(
            dataset.target
            or (
                dataset.target_status == "unsupervised"
                and dataset.metadata.get("unsupervised_verified")
            )
        ),
        "dimensions": bool(dataset.rows and dataset.feature_count),
        "format": bool(dataset.data_format),
        "official_source": bool(dataset.url),
    }
    component_scores = {
        "description": description_score,
        "license": 100 if checks["license"] else 0,
        "feature_schema": feature_score if checks["feature_schema"] else 0,
        "target_definition": 100 if checks["target_definition"] else 0,
        "dimensions": 100 if checks["dimensions"] else 0,
        "format": 100 if checks["format"] else 0,
        "official_source": 100 if checks["official_source"] else 0,
    }
    score = round(sum(component_scores.values()) / len(component_scores), 2)
    return {
        "score": score,
        "indicators": checks,
        "assessment": "strong metadata coverage" if score >= 80 else "metadata coverage has limits",
        "component_scores": component_scores,
        "content_inspected": False,
    }
