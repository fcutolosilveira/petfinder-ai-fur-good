"""SIMULATION ONLY -- a transparent toy model of the group-buy voucher batch.

**Nothing in this module was measured.**  The Kaggle dataset has no prices, no
clinics, no payments, no escrow and no conversion rates.  This file exists to
show the money flow of the proposed mechanism in a way that a judge can audit:

    tutor pays a lower price for their own pet's sterilisation/vaccination
        -> the batch buys off-peak clinic slots at a discount
        -> part of the tutor margin funds vouchers for micro-rescuers
        -> the ML model decides *which* micro-rescuer animals get those vouchers
        -> escrow holds the money until the clinic confirms the voucher was used

Payment (DuitNow QR) and escrow are simulated; there is no payment provider
integration, no physical goods and no logistics in this repository.

Every business number lives in :class:`SimulationAssumptions` and is marked
ASSUMED.  Only two constants come from verified data and are named
``VERIFIED_*``: the 28.0% stall base rate and the offline Top-10% precision of
the SHIPPED artifact (57.2%), measured on the Kaggle ``train.csv`` under the
PRIMARY ``cold_start`` protocol -- see ``TRAIN_REPORT.md``.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import pandas as pd

# --- verified numbers (Kaggle train.csv, see TRAIN_REPORT.md) ----------------
VERIFIED_STALL_BASE_RATE = 0.28  # AdoptionSpeed == 4 share of the 14,993 rows
# Offline Top-10% precision of the SHIPPED artifact (artifacts/model.joblib,
# variant lgbm_tabular) under the PRIMARY `cold_start` protocol -- GroupKFold(5)
# grouped by RescuerID: 57.2% of the top-decile listings stall vs 28.0% for random
# picks, a 2.04x lift.  The 0.676 / 2.41x figure of PROJECT_BRIEF.md variant 5 was a
# `warm_history` (optimistic: the same rescuer appears in train and validation)
# reference and is NOT what this app's model achieves -- do not quote it for the
# shipped model.
VERIFIED_TOP10_PRECISION = 0.572
VERIFIED_RANDOM_TOP10_PRECISION = 0.280

IS_SIMULATION_NOTICE = (
    "SIMULATION: no real payment, clinic, escrow or user was involved. All business "
    "parameters are ASSUMED, not measured; only the stall base rate "
    f"({VERIFIED_STALL_BASE_RATE:.1%}) and the offline Top-10% precision "
    f"({VERIFIED_TOP10_PRECISION:.1%}, shipped model, cold_start protocol) come from the "
    "Kaggle training data."
)

ESCROW_STEPS: tuple[str, ...] = (
    "1. Tutor joins the batch and pledges a slot",
    "2. DuitNow QR payment captured (SIMULATED)",
    "3. Funds held in escrow until the clinic confirms the voucher was used",
    "4. Clinic confirms the voucher; escrow releases the batch price to the clinic",
    "5. Expired / no-show vouchers are refunded and their slot returns to the pool",
)


@dataclass(frozen=True)
class SimulationAssumptions:
    """Every field is an ASSUMED parameter of the simulation, not a fact."""

    active_users: int = 1000                 # ASSUMED monthly active users
    tutor_buyer_rate: float = 0.05           # ASSUMED share of MAU buying a voucher for their own pet
    tutor_price_myr: float = 90.0            # ASSUMED price a tutor pays (must be above the batch clinic cost)
    clinic_list_price_myr: float = 120.0     # ASSUMED walk-in clinic list price
    clinic_batch_discount: float = 0.35      # ASSUMED off-peak batch discount (clinic cost = 120 * 0.65 = RM 78)
    payment_fee_rate: float = 0.005          # ASSUMED DuitNow QR merchant fee
    subsidy_share_of_margin: float = 0.50    # ASSUMED share of gross margin redirected to micro-rescuers
    batch_size_target: int = 20              # ASSUMED tutors needed to close one batch
    batch_close_rate: float = 0.80           # ASSUMED share of batches that fill within 24-72h
    no_show_rate: float = 0.10               # ASSUMED paid vouchers never redeemed
    hosting_usd_month: float = 0.0           # demo runs on free tiers; no paid hosting observed yet
    inference_usd_per_1000_users: float = 0.0  # local CPU LightGBM: no per-call API cost
    fx_myr_per_usd: float = 4.40             # ASSUMED exchange rate
    seed: int = 42

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def simulate_group_buy_batch(
    n_tutors: int = 20,
    assumptions: SimulationAssumptions | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """One batch of ``n_tutors`` paying slots. Deterministic for a given seed."""
    a = assumptions or SimulationAssumptions()
    if n_tutors < 0:
        raise ValueError("n_tutors must be >= 0")
    rng = random.Random(a.seed if seed is None else seed)

    clinic_unit_cost = a.clinic_list_price_myr * (1.0 - a.clinic_batch_discount)
    redeemed = [rng.random() >= a.no_show_rate for _ in range(n_tutors)]
    n_redeemed = int(sum(redeemed))
    n_expired = int(n_tutors - n_redeemed)

    collected_gross = n_tutors * a.tutor_price_myr
    refunds = n_expired * a.tutor_price_myr
    revenue = collected_gross - refunds
    payment_fees = collected_gross * a.payment_fee_rate  # assumed non-refundable
    clinic_payout = n_redeemed * clinic_unit_cost
    gross_margin = revenue - clinic_payout - payment_fees
    subsidy_pool = max(gross_margin, 0.0) * a.subsidy_share_of_margin
    subsidised_vouchers = int(subsidy_pool // clinic_unit_cost) if clinic_unit_cost > 0 else 0

    return {
        "is_simulation": True,
        "seed": a.seed if seed is None else seed,
        "assumptions": a.as_dict(),
        "n_tutors": int(n_tutors),
        "clinic_unit_cost_myr": clinic_unit_cost,
        "tutor_saving_vs_list_myr": a.clinic_list_price_myr - a.tutor_price_myr,
        "tutor_saving_percent": (
            (a.clinic_list_price_myr - a.tutor_price_myr) / a.clinic_list_price_myr * 100.0
            if a.clinic_list_price_myr > 0 else 0.0
        ),
        "vouchers_redeemed": n_redeemed,
        "vouchers_expired": n_expired,
        "collected_gross_myr": collected_gross,
        "refunds_myr": refunds,
        "revenue_myr": revenue,
        "payment_fees_myr": payment_fees,
        "clinic_payout_myr": clinic_payout,
        "gross_margin_myr": gross_margin,
        "subsidy_pool_myr": subsidy_pool,
        "subsidised_vouchers_funded": subsidised_vouchers,
        "margin_warning": (
            None
            if gross_margin >= 0
            else (
                "SIMULATION WARNING: the assumed tutor price is below the batch clinic cost "
                f"(RM {a.tutor_price_myr:.2f} vs RM {clinic_unit_cost:.2f}); this batch loses money."
            )
        ),
        "escrow_states": {
            "pledged": int(n_tutors),
            "paid_duitnow_qr_simulated": int(n_tutors),
            "in_escrow_until_clinic_confirms": n_redeemed,
            "released_to_clinic": n_redeemed,
            "expired_refunded": n_expired,
        },
        "notice": IS_SIMULATION_NOTICE,
    }


def monthly_unit_economics(
    active_users: int | None = None,
    assumptions: SimulationAssumptions | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """SIMULATED month for ``active_users`` MAU, including hosting/inference cost."""
    base = assumptions or SimulationAssumptions()
    if active_users is not None:
        base = SimulationAssumptions(**{**base.as_dict(), "active_users": int(active_users)})
    a = base
    if a.active_users <= 0:
        raise ValueError("active_users must be > 0")

    paying_tutors = int(round(a.active_users * a.tutor_buyer_rate))
    batches_opened = math.ceil(paying_tutors / a.batch_size_target) if paying_tutors else 0
    batches_closed = batches_opened * a.batch_close_rate
    batch = simulate_group_buy_batch(paying_tutors, a, seed)

    infra_usd = a.hosting_usd_month + a.inference_usd_per_1000_users
    infra_rm = infra_usd * a.fx_myr_per_usd
    platform_margin_rm = batch["gross_margin_myr"] - batch["subsidy_pool_myr"]
    net_margin_rm = platform_margin_rm - infra_rm

    scale = 1000.0 / a.active_users
    return {
        "is_simulation": True,
        "notice": IS_SIMULATION_NOTICE,
        "assumptions": a.as_dict(),
        "active_users": a.active_users,
        "paying_tutors": paying_tutors,
        "batches_opened": batches_opened,
        "batches_closed_expected": batches_closed,
        "revenue_rm": batch["revenue_myr"],
        "clinic_payout_rm": batch["clinic_payout_myr"],
        "payment_fees_rm": batch["payment_fees_myr"],
        "gross_margin_rm": batch["gross_margin_myr"],
        "subsidy_pool_rm": batch["subsidy_pool_myr"],
        "platform_margin_after_subsidy_rm": platform_margin_rm,
        "hosting_usd_month": a.hosting_usd_month,
        "inference_usd_per_1000_users": a.inference_usd_per_1000_users,
        "infra_cost_rm": infra_rm,
        "net_margin_rm": net_margin_rm,
        "net_margin_usd": net_margin_rm / a.fx_myr_per_usd,
        "revenue_per_1000_users_rm": batch["revenue_myr"] * scale,
        "infra_cost_per_1000_users_usd": infra_usd,
        "subsidised_vouchers_funded": batch["subsidised_vouchers_funded"],
        "vouchers_redeemed": batch["vouchers_redeemed"],
        "is_loss_making": bool(batch["gross_margin_myr"] < 0),
        "margin_warning": batch["margin_warning"],
        "pets_served_simulated": batch["vouchers_redeemed"] + batch["subsidised_vouchers_funded"],
        # verified offline numbers, kept apart from the simulated money figures
        "offline_top10_precision_verified": VERIFIED_TOP10_PRECISION,
        "offline_random_precision_verified": VERIFIED_RANDOM_TOP10_PRECISION,
        "offline_top10_lift_verified": round(
            VERIFIED_TOP10_PRECISION / VERIFIED_RANDOM_TOP10_PRECISION, 3
        ),
        "lives_changed_per_ringgit_simulated": (
            (batch["vouchers_redeemed"] + batch["subsidised_vouchers_funded"]) / batch["revenue_myr"]
            if batch["revenue_myr"] > 0 else 0.0
        ),
    }


def allocate_vouchers(
    candidates: pd.DataFrame | list[Mapping[str, Any]],
    budget_vouchers: int,
    model: Mapping[str, Any] | None = None,
    model_path: str | None = None,
) -> dict[str, Any]:
    """SIMULATED allocation: give the limited voucher budget to the highest-risk animals.

    The ranking uses :func:`core.scoring.score_batch`, i.e. the real trained
    model when the artifact exists (labelled heuristic otherwise).
    """
    from core.scoring import score_batch  # local import keeps this module importable alone

    scored = score_batch(pd.DataFrame(candidates), model=dict(model) if model else None, model_path=model_path)
    scored = scored.sort_values(
        "risk_probability_calibrated", ascending=False, kind="mergesort"
    ).reset_index(drop=True)
    budget = max(int(budget_vouchers), 0)
    chosen = scored.head(budget).copy()
    if len(chosen):
        chosen["voucher_grant"] = "simulated subsidy slot"

    return {
        "is_simulation": True,
        "model_source": scored.attrs.get("model_source", "unknown"),
        "n_candidates": int(len(scored)),
        "budget_vouchers": budget,
        "n_allocated": int(len(chosen)),
        "allocated": chosen,
        "priority_mix": chosen["priority_key"].value_counts().to_dict() if len(chosen) else {},
        "offline_precision_proxy": VERIFIED_TOP10_PRECISION,
        "offline_random_precision": VERIFIED_RANDOM_TOP10_PRECISION,
        "offline_lift_proxy": round(
            VERIFIED_TOP10_PRECISION / VERIFIED_RANDOM_TOP10_PRECISION, 3
        ),
        "notice": (
            "SIMULATION: the allocation is simulated. "
            f"The {VERIFIED_TOP10_PRECISION:.1%} vs {VERIFIED_RANDOM_TOP10_PRECISION:.1%} "
            "precision comparison is an offline cold_start measurement (GroupKFold by "
            "RescuerID, shipped model) on the 14,993 training rows; it is a prioritisation "
            "proxy, not a causal effect of handing out vouchers."
        ),
    }
