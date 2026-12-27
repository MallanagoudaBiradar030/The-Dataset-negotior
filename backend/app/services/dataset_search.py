import asyncio
import logging
import time

from app.models.schemas import Dataset, DatasetSource, SearchRequest
from app.providers import huggingface, kaggle, openml, uci
from app.services.filtering import filter_datasets
from app.services.metadata_validation import rejection_reasons
from app.services.recommendation import rank
from app.services.task_understanding import understand

logger = logging.getLogger(__name__)
PROVIDERS = {
    DatasetSource.HUGGINGFACE: huggingface.search,
    DatasetSource.KAGGLE: kaggle.search,
    DatasetSource.OPENML: openml.search,
    DatasetSource.UCI: uci.search,
}
_CACHE_SECONDS = 300
_cache: dict[tuple[str, tuple[DatasetSource, ...], int], tuple[float, list[Dataset], dict[str, str]]] = {}
_verified_records: dict[str, tuple[float, Dataset]] = {}


def remember_verified_dataset(dataset: Dataset) -> None:
    _verified_records[dataset.id] = (time.monotonic(), dataset)


def get_verified_datasets(dataset_ids: list[str]) -> list[Dataset] | None:
    now = time.monotonic()
    records = []
    for dataset_id in dataset_ids:
        cached_record = _verified_records.get(dataset_id)
        if not cached_record or now - cached_record[0] >= _CACHE_SECONDS:
            return None
        records.append(cached_record[1])
    return records


def _prune_expired(now: float) -> None:
    for key, entry in list(_cache.items()):
        if now - entry[0] >= _CACHE_SECONDS:
            del _cache[key]
    for dataset_id, entry in list(_verified_records.items()):
        if now - entry[0] >= _CACHE_SECONDS:
            del _verified_records[dataset_id]


async def search(request: SearchRequest):
    _prune_expired(time.monotonic())
    requirements = understand(request.description)
    cache_key = (
        request.description.strip().casefold(),
        tuple(sorted(request.sources, key=lambda source: source.value)),
        request.limit_per_source,
    )
    cached = _cache.get(cache_key)
    if cached and time.monotonic() - cached[0] < _CACHE_SECONDS:
        datasets, statuses = cached[1], cached[2]
        for dataset in datasets:
            remember_verified_dataset(dataset)
        filtered = filter_datasets(datasets, request.filters, requirements)
        return requirements, rank(filtered, requirements)[:5], statuses

    async def fetch(source):
        try:
            return source, await PROVIDERS[source](request.description, request.limit_per_source), None
        except Exception as exc:
            logger.warning("Dataset provider request failed for %s: %s", source.value, type(exc).__name__)
            return source, [], exc

    responses = await asyncio.gather(*(fetch(source) for source in request.sources))
    candidates: list[Dataset] = []
    statuses = {}
    for source, results, error in responses:
        if error:
            if source == DatasetSource.KAGGLE and "requires KAGGLE_USERNAME and KAGGLE_KEY" in str(error):
                statuses[source.value] = "credentials required"
            else:
                statuses[source.value] = "unavailable (provider request failed)"
        else:
            candidates.extend(results)
            statuses[source.value] = f"tested successfully ({len(results)} raw results)"
    unique = {}
    for dataset in candidates:
        unique.setdefault(dataset.id, dataset)
    eligible = []
    rejected = 0
    for dataset in unique.values():
        reasons = rejection_reasons(dataset)
        if reasons:
            rejected += 1
            logger.info("Excluded incomplete provider metadata (%s): %s", dataset.id, "; ".join(reasons))
            continue
        eligible.append(dataset.model_copy(update={"metadata_verified": True}))
        remember_verified_dataset(eligible[-1])
    logger.info(
        "Search metadata diagnostics: %s candidates, %s rejected, %s verified",
        len(unique),
        rejected,
        len(eligible),
    )
    if eligible:
        _cache[cache_key] = (time.monotonic(), eligible, statuses)
    filtered = filter_datasets(eligible, request.filters, requirements)
    return requirements, rank(filtered, requirements)[:5], statuses
