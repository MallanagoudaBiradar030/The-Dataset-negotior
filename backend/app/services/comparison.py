from app.models.schemas import Dataset
from app.services.quality_analysis import analyze


def compare(datasets: list[Dataset]) -> list[dict]:
    fields = (
        "name", "source", "description", "task_types", "size_bytes", "rows",
        "feature_count", "features", "target", "target_status", "data_format",
        "license", "download_url",
    )
    results = []
    for dataset in datasets:
        entry = {
            field: getattr(dataset, field)
            for field in fields
            if getattr(dataset, field) is not None
        }
        entry.update(
            id=dataset.id,
            url=dataset.url,
            quality=analyze(dataset),
            download_available=bool(dataset.download_url),
        )
        results.append(entry)
    return results
