from app.models.schemas import Dataset


def analyze(dataset: Dataset) -> dict:
    checks = {
        "description": bool(dataset.description and dataset.description.strip()),
        "license": bool(dataset.license and dataset.license.strip()),
        "features": bool(dataset.features),
        "data_format": bool(dataset.data_type),
        "size_or_rows": dataset.size_bytes is not None or dataset.rows is not None,
        "task_metadata": bool(dataset.task_types),
        "target": bool(dataset.target and dataset.target_type),
        "domain": bool(dataset.domain),
        "source_link": bool(dataset.url),
    }
    score = round(100 * sum(checks.values()) / len(checks))
    missing = [key.replace("_", " ") for key, present in checks.items() if not present]
    assessment = "Strong metadata coverage" if score >= 85 else (
        "Moderate metadata coverage" if score >= 60 else "Limited metadata coverage"
    )
    return {
        "score": score,
        "indicators": checks,
        "assessment": assessment,
        "limitations": missing,
        "content_inspected": False,
    }
