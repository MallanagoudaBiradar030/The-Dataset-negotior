import asyncio
from app.models.schemas import DatasetSource, SearchRequest
from app.providers import openml, uci
from app.services.filtering import filter_datasets
from app.services.recommendation import rank
from app.services.task_understanding import understand

PROVIDERS = {
    DatasetSource.OPENML: openml.search,
    DatasetSource.UCI: uci.search,
}

REQUIRED_METADATA = ("description", "license", "features", "target", "target_type",
                     "data_type", "rows", "domain", "task_types")

def has_complete_metadata(dataset) -> bool:
    return all((
        bool(dataset.description and dataset.description.strip()),
        bool(dataset.license and dataset.license.strip()),
        bool(dataset.features),
        bool(dataset.target and dataset.target.strip()),
        bool(dataset.target_type and dataset.target_type.strip()),
        bool(dataset.data_type and dataset.data_type.strip()),
        isinstance(dataset.rows, int) and dataset.rows > 0,
        bool(dataset.domain and dataset.domain.strip()),
        bool(dataset.task_types),
    ))

async def search(request: SearchRequest):
    requirements = understand(request.description)
    async def fetch(source):
        try:
            found = await PROVIDERS[source](request.description, request.limit_per_source)
            complete = [item for item in found if has_complete_metadata(item)]
            rejected = len(found) - len(complete)
            status = f"ok ({len(complete)} complete datasets)"
            if rejected:
                status += f"; filtered {rejected} incomplete"
            return source, complete, status
        except Exception as exc:
            return source, [], f"unavailable: {exc}"

    responses = await asyncio.gather(*(fetch(source) for source in request.sources))
    datasets, statuses = [], {}
    for source, found, status in responses:
        datasets.extend(found)
        statuses[source.value] = status
    filtered = filter_datasets(datasets, request.filters, requirements)
    return requirements, rank(filtered, requirements)[:5], statuses
