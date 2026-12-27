import asyncio

from app.models.schemas import DatasetSource, SearchRequest
from app.providers import huggingface, openml, uci
from app.services.filtering import filter_datasets
from app.services.recommendation import rank
from app.services.task_understanding import understand

PROVIDERS = {
    DatasetSource.HUGGINGFACE: huggingface.search,
    DatasetSource.OPENML: openml.search,
    DatasetSource.UCI: uci.search,
}


async def search(request: SearchRequest):
    requirements = understand(request.description)

    async def fetch(source):
        try:
            found = await PROVIDERS[source](request.description, request.limit_per_source)
            status = f"ok ({len(found)} datasets)"
            if not found:
                status = "ok (0 datasets matched at provider)"
            return source, found, status
        except Exception as exc:
            # Keep provider failures isolated; do not fail the entire search.
            message = str(exc).splitlines()[0][:180] or exc.__class__.__name__
            return source, [], f"unavailable: {message}"

    responses = await asyncio.gather(*(fetch(source) for source in request.sources))
    datasets, statuses = [], {}
    for source, found, status in responses:
        datasets.extend(found)
        statuses[source.value] = status
    filtered = filter_datasets(datasets, request.filters, requirements)
    return requirements, rank(filtered, requirements)[:15], statuses
