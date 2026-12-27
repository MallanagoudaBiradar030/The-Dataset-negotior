from fastapi import APIRouter, HTTPException

from app.models.schemas import CompareRequest, CompareResponse, Dataset, SearchRequest, SearchResponse
from app.services.comparison import compare
from app.services.dataset_search import get_verified_datasets, search
from app.services.download import download
from app.services.metadata_validation import rejection_reasons
from app.services.search_history import recent, record
from app.services.task_understanding import understand
from app.providers import huggingface, kaggle, openml, uci
from app.config import KAGGLE_KEY, KAGGLE_USERNAME

router = APIRouter(prefix="/api")
PROVIDERS = {
    "hf:": huggingface.search,
    "kaggle:": kaggle.search,
    "openml:": openml.search,
    "uci:": uci.search,
}


async def _lookup_dataset(dataset_id: str) -> Dataset:
    provider = next((search_provider for prefix, search_provider in PROVIDERS.items() if dataset_id.startswith(prefix)), None)
    if provider is None:
        raise HTTPException(404, "Dataset not found.")
    try:
        results = await provider(dataset_id.split(":", 1)[1], 10)
    except Exception as exc:
        raise HTTPException(502, "The dataset provider could not be reached.") from exc
    dataset = next((item for item in results if item.id == dataset_id), None)
    if dataset is None:
        raise HTTPException(404, "Dataset not found at its provider.")
    if rejection_reasons(dataset):
        raise HTTPException(404, "Dataset metadata does not meet verification requirements.")
    return dataset.model_copy(update={"metadata_verified": True})


@router.post("/task/understand")
async def understand_task(payload: SearchRequest):
    return understand(payload.description)


@router.post("/datasets/search", response_model=SearchResponse)
@router.post("/datasets/recommend", response_model=SearchResponse)
async def recommend_datasets(payload: SearchRequest):
    requirements, results, providers = await search(payload)
    record(payload.description.strip())
    return SearchResponse(
        requirements=requirements,
        results=results,
        providers=providers,
        verified_count=len(results),
    )


@router.post("/datasets/compare", response_model=CompareResponse)
async def compare_datasets(payload: CompareRequest):
    datasets = get_verified_datasets(payload.dataset_ids)
    if datasets is None:
        raise HTTPException(404, "Compare only dataset IDs returned by a recent verified search.")
    return CompareResponse(datasets=compare(datasets))


@router.get("/datasets/{dataset_id:path}/download")
async def download_dataset(dataset_id: str):
    return await download(await _lookup_dataset(dataset_id))


@router.get("/datasets/{dataset_id:path}")
async def get_dataset(dataset_id: str):
    return await _lookup_dataset(dataset_id)


@router.post("/datasets/{dataset_id:path}/download")
async def download_from_dataset(dataset_id: str, payload: Dataset):
    if payload.id != dataset_id:
        raise HTTPException(400, "Dataset identifier does not match the request.")
    datasets = get_verified_datasets([dataset_id])
    if datasets is None:
        raise HTTPException(404, "Download only dataset IDs returned by a recent verified search.")
    dataset = datasets[0]
    if rejection_reasons(dataset):
        raise HTTPException(404, "Dataset metadata does not meet verification requirements.")
    return await download(dataset)


@router.get("/providers/status")
async def provider_status():
    return {
        "providers": {
            "Hugging Face": {
                "configured": True,
                "status": "connectivity is tested during search",
                "requires_credentials": False,
            },
            "OpenML": {
                "configured": True,
                "status": "connectivity is tested during search",
                "requires_credentials": False,
            },
            "UCI": {
                "configured": True,
                "status": "connectivity is tested during search",
                "requires_credentials": False,
            },
            "Kaggle": {
                "configured": bool(KAGGLE_USERNAME and KAGGLE_KEY),
                "status": "configured" if KAGGLE_USERNAME and KAGGLE_KEY else "credentials required",
                "requires_credentials": True,
            },
        }
    }


@router.get("/search/history")
async def search_history():
    return {"items": recent()}
