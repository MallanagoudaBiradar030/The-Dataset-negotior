from app.models.schemas import DatasetSource
from app.services import dataset_search


def test_registry_exposes_all_supported_sources():
    assert set(dataset_search.PROVIDERS) == {
        DatasetSource.HUGGINGFACE,
        DatasetSource.KAGGLE,
        DatasetSource.OPENML,
        DatasetSource.UCI,
    }


def test_metadata_gate_rejects_missing_target_and_rows():
    from app.models.schemas import Dataset

    complete = Dataset(
        id="openml:1", name="Example", source=DatasetSource.OPENML,
        description="A fully described sample dataset", url="https://www.openml.org/d/1",
        task_types=["classification"], domain="biology", features=["gene_a", "gene_b"],
        target="class", target_type="nominal", data_type="Tabular",
        license="CC0", rows=100,
    )
    assert dataset_search.has_complete_metadata(complete)
    assert not dataset_search.has_complete_metadata(complete.model_copy(update={"target": None}))
    assert not dataset_search.has_complete_metadata(complete.model_copy(update={"rows": None}))
    assert not dataset_search.has_complete_metadata(complete.model_copy(update={"license": ""}))
