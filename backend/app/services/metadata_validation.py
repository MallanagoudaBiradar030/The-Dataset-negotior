from urllib.parse import urlparse

from app.models.schemas import Dataset, DatasetSource


SOURCE_HOSTS = {
    DatasetSource.HUGGINGFACE: {"huggingface.co"},
    DatasetSource.KAGGLE: {"kaggle.com", "www.kaggle.com"},
    DatasetSource.OPENML: {"openml.org", "www.openml.org"},
    DatasetSource.UCI: {"archive.ics.uci.edu"},
}


def rejection_reasons(dataset: Dataset) -> list[str]:
    reasons = []
    if not dataset.name.strip():
        reasons.append("dataset name is missing")
    if not dataset.description or not dataset.description.strip():
        reasons.append("dataset description is missing")
    parsed_url = urlparse(dataset.url)
    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname not in SOURCE_HOSTS[dataset.source]
    ):
        reasons.append("official source URL is not verified")
    if not dataset.license or not dataset.license.strip():
        reasons.append("license is missing")
    if not dataset.data_format or not dataset.data_format.strip():
        reasons.append("dataset format is missing")
    if not isinstance(dataset.rows, int) or dataset.rows < 1:
        reasons.append("row or instance count is missing")
    if (
        not isinstance(dataset.feature_count, int)
        or dataset.feature_count < 1
        or not dataset.features
    ):
        reasons.append("verified feature schema is missing")
    elif dataset.feature_count != len(dataset.features):
        reasons.append("feature count does not match the verified schema")
    if dataset.target_status == "unsupervised":
        if not dataset.metadata.get("unsupervised_verified"):
            reasons.append("unsupervised designation is not verified")
    elif not dataset.target or not dataset.target.strip():
        reasons.append("target variable is missing")
    if not dataset.task_types or not any(task.strip() for task in dataset.task_types):
        reasons.append("task or category information is missing")
    return reasons


def verified(dataset: Dataset) -> bool:
    return not rejection_reasons(dataset)
