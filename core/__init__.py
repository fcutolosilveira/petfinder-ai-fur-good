"""Pure-Python core of petfinder-ai-fur-good.

* ``core.features``   - shared feature engineering (training *and* inference).
* ``core.model``      - the trainable LightGBM risk model (tabular + in-fold TF-IDF).
* ``core.scoring``    - loads ``artifacts/model.joblib`` if present, explains a score.
* ``core.batch_sim``  - **SIMULATION** of the group-buy voucher batch / escrow pot.

No LLM API, no network access, no scraping: inference is local CPU only.
"""

__version__ = "0.1.0"

__all__ = ["features", "model", "scoring", "batch_sim"]
