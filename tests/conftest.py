"""Shared pytest fixtures: a tiny SYNTHETIC PetFinder frame and a fitted bundle.

Everything here is headless and small: the real Kaggle ``train.csv`` (14,993 rows)
is not redistributed in this repository, so the tests build their own toy data.
A toy dataset is only good enough to prove the code paths and contracts; it says
nothing about model quality.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.features import target_from  # noqa: E402


def make_listing(**overrides: Any) -> dict[str, Any]:
    """A single plausible listing in Kaggle integer-code form."""
    record: dict[str, Any] = {
        "Type": 1,
        "Age": 6,
        "Breed1": 129,
        "Gender": 1,
        "Color1": 1,
        "Color2": 0,
        "Color3": 0,
        "MaturitySize": 1,
        "FurLength": 1,
        "Vaccinated": 1,
        "Dewormed": 1,
        "Sterilized": 1,
        "Health": 1,
        "Quantity": 1,
        "Fee": 100,
        "State": 41326,  # Selangor / Klang Valley
        "RescuerID": "R1",
        "VideoAmt": 0,
        "PhotoAmt": 3,
        "Name": "Milo",
        "Description": "Friendly vaccinated puppy looking for a loving home.",
    }
    record.update(overrides)
    return record


@pytest.fixture
def listing():
    return make_listing


@pytest.fixture
def tiny_frame() -> pd.DataFrame:
    """60 synthetic rows / 12 rescuers with a learnable (invented) signal."""
    rows: list[dict[str, Any]] = []
    for i in range(60):
        uncertain = 3 if i % 3 == 0 else 1
        stalled = 4 if i % 3 == 0 else (i % 4) + 1
        rows.append(
            {
                "PetID": f"T{i:03d}",
                "Name": f"Pet{i}" if i % 5 else "",
                "AdoptionSpeed": stalled,
                "Type": 1 if i % 2 == 0 else 2,
                "Age": float((i * 7) % 90),
                "Breed1": 129 + (i % 5),
                "Gender": 1 + (i % 3),
                "Color1": 1 + (i % 4),
                "Color2": 0,
                "Color3": 0,
                "MaturitySize": 1 + (i % 4),
                "FurLength": 1 + (i % 3),
                "Vaccinated": uncertain,
                "Dewormed": uncertain,
                "Sterilized": 2 if i % 4 == 0 else 1,
                "Health": 3 if i % 11 == 0 else 1,
                "Quantity": 1 + (i % 3),
                "Fee": [0, 50, 100, 3000][i % 4],
                "State": [41326, 41401, 41336][i % 3],
                "RescuerID": f"R{i % 12}",
                "VideoAmt": i % 2,
                "PhotoAmt": i % 6,
                "Description": (
                    "Playful friendly kitten, vaccinated and litter trained."
                    if i % 7
                    else ""
                ),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def fitted_bundle(tmp_path: Path, tiny_frame: pd.DataFrame) -> dict[str, Any]:
    """A tiny fitted ``PetFinderRiskModel`` + calibrator, also dumped to disk.

    Mirrors the shipped artifact: the in-fold text head is on, the blend is
    ``0.90 * LightGBM + 0.10 * text`` and the calibrator is Platt.
    """
    from core.model import PetFinderRiskModel, PlattCalibrator

    y = target_from(tiny_frame).to_numpy()
    model = PetFinderRiskModel(
        n_estimators=15,
        num_leaves=7,
        min_child_samples=2,
        n_jobs=1,
        random_state=7,
    ).fit(tiny_frame, y)
    calibrator = PlattCalibrator().fit(model.predict_proba(tiny_frame)[:, 1], y)
    bundle: dict[str, Any] = {
        "model": model,
        "calibrator": calibrator,
        "best_variant": "C_blend_90",
        "metrics": {},
        "trained_at": "2026-01-01T00:00:00+00:00 (synthetic test bundle)",
    }
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    bundle["artifact_path"] = str(path)
    return bundle
