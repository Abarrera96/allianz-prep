import pandas as pd
import pytest

from prep.train import build_pipeline


@pytest.fixture
def fitted_pipeline(policies):
    """Pipeline ya entrenado con las cuatro pólizas."""
    return build_pipeline().fit(policies, policies["claim"])


def test_predicts_single_row(fitted_pipeline, policies):
    probabilities = fitted_pipeline.predict_proba(policies.head(1))

    assert probabilities.shape == (1, 2)


def test_handles_unknown_region(fitted_pipeline, policies):
    new_policy = policies.head(1).assign(region="Bilbao")

    probability = fitted_pipeline.predict_proba(new_policy)[0, 1]

    assert 0 <= probability <= 1


def test_handles_missing_birth_date(fitted_pipeline, policies):
    new_policy = policies.head(1).assign(birth_date=pd.NaT)

    probability = fitted_pipeline.predict_proba(new_policy)[0, 1]

    assert 0 <= probability <= 1
