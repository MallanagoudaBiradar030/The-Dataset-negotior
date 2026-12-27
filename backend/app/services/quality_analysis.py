from app.models.schemas import Dataset

def analyze(dataset: Dataset) -> dict:
    # Search filtering guarantees these fields exist before a Dataset reaches scoring.
    checks = {
        "description": bool(dataset.description),
        "license": bool(dataset.license),
        "features": bool(dataset.features),
        "data_type": bool(dataset.data_type),
        "rows": bool(dataset.rows and dataset.rows > 0),
        "task": bool(dataset.task_types),
        "target": bool(dataset.target and dataset.target_type),
        "domain": bool(dataset.domain),
        "source_link": bool(dataset.url),
    }
    score = round(100 * sum(checks.values()) / len(checks))
    return {
        "score": score,
        "indicators": checks,
        "assessment": "Required metadata verified" if score == 100 else "Required metadata incomplete",
        "limitations": [],
        "content_inspected": False,
    }
