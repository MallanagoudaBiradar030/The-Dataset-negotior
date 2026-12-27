import pytest

from app.models.schemas import Dataset, DatasetSource
from app.services.compatibility import check
from app.services.filtering import filter_datasets
from app.services.quality_analysis import analyze
from app.services.recommendation import recommend
from app.services.task_understanding import understand
from app.services.recommendation import WEIGHTS, rank
from app.services.metadata_validation import rejection_reasons


def dataset(**overrides):
    values = {
        "id": "uci:1", "name": "House Prices", "source": DatasetSource.UCI,
        "description": "Housing prices for regression", "url": "https://archive.ics.uci.edu/dataset/1",
        "task_types": ["Regression"], "features": ["area", "rooms"], "target": "price",
        "target_type": "numeric", "data_type": "tabular", "data_format": "csv",
        "feature_count": 2, "license": "CC BY 4.0", "rows": 100,
    }
    values.update(overrides)
    return Dataset(**values)


def test_understanding_extracts_task_domain_and_keywords():
    result = understand("I need a dataset for predicting house prices using regression")
    assert result.task_type == "regression"
    assert result.domain == "housing"
    assert "prices" in result.keywords


@pytest.mark.parametrize(
    ("description", "expected_task"),
    [
        ("Air pollution prediction", "regression"),
        ("Crop yield prediction", "regression"),
        ("Disease prediction using patient records", "classification"),
        ("Fake news detection", "classification"),
    ],
)
def test_understanding_covers_common_project_descriptions(description, expected_task):
    assert understand(description).task_type == expected_task


def test_understanding_extracts_explicit_features_without_task_noise():
    result = understand("Predict prices using area, bedrooms and bathrooms for regression")
    assert result.target == "prices"
    assert result.features == ["area", "bedrooms", "bathrooms"]


def test_recommendation_is_deterministic_and_explainable():
    requirements = understand("regression for predicting house prices")
    result = recommend(dataset(), requirements)
    assert 0 <= result.score <= 100
    assert result.factors.task_relevance == 100
    assert "regression" in result.explanation.lower()


def test_filtering_only_returns_matching_source():
    items = [dataset(), dataset(id="hf:other", source=DatasetSource.HUGGINGFACE)]
    filtered = filter_datasets(items, {"source": ["UCI"]}, understand("classification"))
    assert len(filtered) == 1
    assert filtered[0].source == DatasetSource.UCI


def test_availability_filter_matches_kaggle_download_support():
    kaggle_data = dataset(
        id="kaggle:owner/sample",
        source=DatasetSource.KAGGLE,
        download_url=None,
    )
    filtered = filter_datasets(
        [kaggle_data],
        {"availability": ["download"]},
        understand("classification"),
    )
    assert filtered == [kaggle_data]


def test_quality_and_compatibility_disclose_metadata_limits():
    item = dataset(description=None, license=None)
    assessment = analyze(item)
    compatibility = check(item, understand("regression"))
    assert assessment["content_inspected"] is False
    assert assessment["indicators"]["description"] is False
    assert assessment["indicators"]["license"] is False
    assert compatibility["status"] == "verified"


def test_compatibility_requires_matching_target_type():
    item = dataset(target_type="categorical")
    assert check(item, understand("regression task"))["status"] == "uncertain"


def test_compatibility_checks_explicit_requested_target():
    item = dataset(target="price", target_type="numeric")
    result = check(item, understand("predict sales using regression"))
    assert result["compatible"] is False
    assert "target variable" in result["details"]


def test_feature_score_reflects_requested_feature_coverage():
    item = dataset()
    result = recommend(item, understand("regression using features such as area, bedrooms, income"))
    assert result.factors.feature_compatibility == pytest.approx(100 / 3, abs=0.01)


def test_weighted_contributions_match_final_recommendation_score():
    result = recommend(dataset(), understand("regression for house prices using area"))
    assert set(WEIGHTS) == set(result.factors.model_dump())
    assert sum(WEIGHTS.values()) == 1
    assert result.score == pytest.approx(
        sum(result.weighted_contributions.model_dump().values()), abs=0.01
    )
    for factor, weight in WEIGHTS.items():
        assert result.weighted_contributions.model_dump()[factor] == pytest.approx(
            result.factors.model_dump()[factor] * weight
        )


def test_task_relevance_uses_provider_task_metadata():
    requirements = understand("regression for house prices")
    matched = recommend(dataset(task_types=["Regression"]), requirements)
    unmatched = recommend(dataset(task_types=["Classification"]), requirements)
    assert matched.factors.task_relevance == 100
    assert unmatched.factors.task_relevance == 0


def test_semantic_similarity_uses_dataset_content():
    requirements = understand("predict house prices using bedrooms and location")
    relevant = recommend(dataset(description="House price prediction from bedrooms and location"), requirements)
    unrelated = recommend(dataset(description="Satellite images for crop disease analysis"), requirements)
    assert relevant.factors.semantic_similarity > unrelated.factors.semantic_similarity


def test_metadata_quality_uses_verified_field_completeness():
    requirements = understand("regression for house prices")
    complete = recommend(dataset(), requirements)
    incomplete = recommend(dataset(description="", license=None), requirements)
    assert complete.factors.metadata_quality > incomplete.factors.metadata_quality


def test_domain_relevance_uses_provider_domain_and_description():
    requirements = understand("predict housing prices")
    matching = recommend(dataset(domain="housing"), requirements)
    unrelated = recommend(dataset(domain="healthcare"), requirements)
    assert matching.factors.domain_relevance > unrelated.factors.domain_relevance


def test_usability_uses_format_and_download_evidence():
    requirements = understand("regression for house prices")
    usable = recommend(dataset(data_format="csv", download_url="https://archive.ics.uci.edu/static/data.csv"), requirements)
    limited = recommend(dataset(data_format="proprietary", download_url=None), requirements)
    assert usable.factors.usability > limited.factors.usability
    restricted = recommend(dataset(license="CC BY-NC 4.0"), requirements)
    assert restricted.factors.usability < usable.factors.usability


def test_feature_compatibility_reflects_verified_feature_intersection():
    requirements = understand("regression using features such as area, rooms")
    matching = recommend(dataset(), requirements)
    partial = recommend(dataset(features=["area"], feature_count=1), requirements)
    assert matching.factors.feature_compatibility == 100
    assert partial.factors.feature_compatibility == 50


def test_ranking_is_descending_and_scores_vary_with_metadata():
    requirements = understand("predict house prices using regression")
    items = rank(
        [dataset(), dataset(id="uci:2", name="Other", description="Unrelated medical image collection",
                            task_types=["Classification"], domain="healthcare")],
        requirements,
    )
    assert items[0].score >= items[1].score
    assert items[0].score != items[1].score


def test_metadata_eligibility_requires_every_verified_field():
    assert rejection_reasons(dataset()) == []
    missing = dataset(feature_count=None, features=[], target=None, data_format=None)
    reasons = rejection_reasons(missing)
    assert "verified feature schema is missing" in reasons
    assert "target variable is missing" in reasons
    assert "dataset format is missing" in reasons


def test_metadata_eligibility_rejects_mismatched_feature_count():
    item = dataset(feature_count=3)
    assert "feature count does not match the verified schema" in rejection_reasons(item)


def test_unsupervised_eligibility_requires_explicit_provider_evidence():
    explicit = dataset(
        target=None,
        target_status="unsupervised",
        metadata={"unsupervised_verified": True},
    )
    unverified = dataset(
        target=None,
        target_status="unsupervised",
        metadata={"unsupervised_verified": False},
    )
    assert rejection_reasons(explicit) == []
    assert "unsupervised designation is not verified" in rejection_reasons(unverified)


def test_supervised_task_without_target_is_not_marked_compatible():
    item = dataset(target=None, task_types=["Regression"])
    result = check(item, understand("regression task"))
    assert result["status"] == "uncertain"
    assert result["compatible"] is False


def test_search_input_validation():
    from app.models.schemas import SearchRequest

    with pytest.raises(ValueError):
        SearchRequest(description="x")
