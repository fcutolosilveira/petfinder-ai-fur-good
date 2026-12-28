"""Guards on ``notebooks/kaggle_submission.ipynb``.

The public Kaggle notebook has to stay a faithful, self-contained copy of
``core/features.py`` and ``core/model.py``: if a module changes and the notebook
does not, the writeup and the deployed app would quote two different models.
These tests are headless — they read the notebook JSON, compile every code cell
and execute the pasted cells on the synthetic frame.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT
from core.features import build_features, target_from
from core.model import PetFinderRiskModel

NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "kaggle_submission.ipynb"
KAGGLE_INPUT_SEGMENTS = (
    "competitions",
    "petfinder-ai-fur-good",
    "petfinder-adoption-prediction",
    "train",
    "train.csv",
)
FIGURE_FILES = (
    "fig1_cold_vs_warm.png",
    "fig2_lift_curve.png",
    "fig3_calibration.png",
    "fig4_error_slices.png",
)


def _code_cells(notebook: dict, tag: str | None = None) -> list[dict]:
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if tag is None:
        return cells
    return [cell for cell in cells if tag in cell["metadata"].get("tags", [])]


def _module_body(path: Path, marker: str) -> str:
    """Module source from ``marker`` onwards, without the future import."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    body = text[text.index(marker) :]
    return body.replace("from __future__ import annotations\n\n", "", 1).rstrip()


def _exec_cells(notebook: dict, *tags: str) -> dict:
    namespace: dict = {}
    for tag in tags:
        for cell in _code_cells(notebook, tag):
            exec(compile(cell["source"], f"<{cell['id']}>", "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pasted_namespace(notebook: dict) -> dict:
    """The two cells the notebook pastes from ``core/``, executed."""
    return _exec_cells(notebook, "features", "model")


class TestNotebookFile:
    def test_json_is_valid_with_unique_cell_ids(self, notebook):
        assert notebook["nbformat"] == 4
        ids = [cell["id"] for cell in notebook["cells"]]
        assert len(set(ids)) == len(ids)
        assert notebook["cells"]

    def test_every_code_cell_compiles(self, notebook):
        cells = _code_cells(notebook)
        assert len(cells) >= 12
        for cell in cells:
            assert cell["source"].strip(), f"{cell['id']} is empty"
            compile(cell["source"], f"<{cell['id']}>", "exec")

    def test_required_sections_are_tagged(self, notebook):
        for tag, minimum in (
            ("setup", 1),
            ("features", 1),
            ("model", 1),
            ("protocol", 1),
            ("run", 1),
            ("calibration", 1),
            ("figure", 4),
            ("economics", 1),
        ):
            assert len(_code_cells(notebook, tag)) >= minimum, f"missing tagged cell: {tag}"

    def test_reads_kaggle_input_and_writes_the_four_figures(self, notebook):
        source = "\n".join(cell["source"] for cell in _code_cells(notebook))
        assert 'Path("/kaggle/input")' in source
        for segment in KAGGLE_INPUT_SEGMENTS:
            assert f'"{segment}"' in source, f"Kaggle mount segment missing: {segment}"
        assert 'rglob("train.csv")' in source  # any mount layout still resolves
        assert 'Path("data/train.csv")' in source  # local checkout fallback
        assert 'OUTPUT_DIR = Path("/kaggle/working")' in source
        for name in FIGURE_FILES:
            assert name in source, f"figure {name} is never written"

    def test_cv_cell_explains_a_missing_setup_cell(self, notebook):
        """A bare NameError on ``df`` means section 0 failed; the cell has to say so."""
        run_cells = _code_cells(notebook, "run")
        assert run_cells, "no cell tagged 'run'"
        source = run_cells[0]["source"]
        assert 'if "df" not in globals():' in source
        assert "Add Input" in source
        assert source.index('if "df" not in globals():') < source.index("target_from(df)")

    def test_no_repository_import_remains(self, notebook):
        for cell in _code_cells(notebook):
            assert "from core" not in cell["source"]
            assert "import core" not in cell["source"]

    def test_writeup_keeps_protocols_prices_and_links(self, notebook):
        text = "\n".join(cell["source"] for cell in notebook["cells"])
        for needle in (
            "cold_start",
            "warm_history",
            "GroupKFold",
            "pred_contrib",
            "Brier",
            "RM 1.25",
            "1.2%",
            "0.5%",
            "SPCA",
            "github.com/fcutolosilveira/petfinder-ai-fur-good",
            "streamlit.app",
        ):
            assert needle in text, f"notebook lost: {needle}"


class TestPastedSourcesMatchCore:
    def test_features_cell_is_verbatim_core_features(self, notebook):
        cell = _code_cells(notebook, "features")[0]
        assert cell["source"].rstrip() == _module_body(
            REPO_ROOT / "core" / "features.py", "from typing import Iterable, Mapping"
        )

    def test_model_cell_is_core_model_without_the_repo_import(self, notebook):
        cell = _code_cells(notebook, "model")[0]
        core_body = _module_body(REPO_ROOT / "core" / "model.py", "from typing import Optional")
        core_import = (
            "from core.features import (\n"
            "    CATEGORICAL_COLUMNS,\n"
            "    build_description_corpus,\n"
            "    build_listing_matrix,\n"
            "    rescuer_counts_from,\n"
            ")\n"
        )
        assert core_import in core_body, "core/model.py import block changed"
        head, _, tail = core_body.partition(core_import)
        head, tail = head.rstrip("\n"), tail.rstrip()
        source = cell["source"].rstrip()
        assert source.startswith(head), "the part above the import drifted from core/model.py"
        assert source.endswith(tail), "the part below the import drifted from core/model.py"
        middle = source[len(head) : len(source) - len(tail)]
        assert middle.strip().startswith("#"), "the repo import must be replaced by a comment"

    def test_cold_start_protocol_drops_the_rescuer_variant(self, notebook):
        namespace = _exec_cells(notebook, "features", "model", "protocol")
        cold = set(namespace["PROTOCOL_VARIANTS"][namespace["COLD_START"]])
        warm = set(namespace["PROTOCOL_VARIANTS"][namespace["WARM_HISTORY"]])
        assert cold == {"logreg_numeric", "text_only", "B_listing_features", "C_blend_90"}
        assert warm == cold | {"D_rescuer_history"}
        assert "C_blend_90" in namespace["EXPORTABLE_VARIANTS"]

    def test_notebook_features_match_core_features(self, tiny_frame, pasted_namespace):
        notebook_matrix = pasted_namespace["build_features"](tiny_frame, None)
        core_matrix = build_features(tiny_frame, None)
        assert tuple(notebook_matrix.columns) == tuple(core_matrix.columns)
        np.testing.assert_allclose(
            notebook_matrix.to_numpy(dtype="float64"),
            core_matrix.to_numpy(dtype="float64"),
            equal_nan=True,
        )

    def test_notebook_model_matches_core_model(self, tiny_frame, pasted_namespace):
        y = target_from(tiny_frame).to_numpy()
        kwargs = {
            "n_estimators": 15,
            "num_leaves": 7,
            "min_child_samples": 2,
            "n_jobs": 1,
            "random_state": 7,
        }
        notebook_model = pasted_namespace["PetFinderRiskModel"](**kwargs).fit(tiny_frame, y)
        core_model = PetFinderRiskModel(**kwargs).fit(tiny_frame, y)
        np.testing.assert_allclose(
            notebook_model.predict_proba(tiny_frame), core_model.predict_proba(tiny_frame)
        )

    def test_notebook_contributions_reproduce_the_logit(self, tiny_frame, pasted_namespace):
        y = target_from(tiny_frame).to_numpy()
        model = pasted_namespace["PetFinderRiskModel"](
            n_estimators=15, num_leaves=7, min_child_samples=2, n_jobs=1, random_state=7
        ).fit(tiny_frame, y)
        head = tiny_frame.head(3)
        contributions = model.contributions(head)
        factors = contributions.drop(columns="__bias__").to_numpy(dtype="float64")
        bias = contributions["__bias__"].to_numpy(dtype="float64")
        # the factors explain the LightGBM head; the shipped probability is the blend
        lightgbm = model.predict_parts(head)["lightgbm"]
        np.testing.assert_allclose(
            1.0 / (1.0 + np.exp(-(factors.sum(axis=1) + bias))), lightgbm, atol=1e-6
        )
