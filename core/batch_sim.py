"""SIMULATION ONLY -- a transparent toy model of the group-buy voucher batch.

**Nothing in this module was measured.**  The Kaggle dataset has no prices, no
clinics, no payments, no escrow and no conversion rates.  This file exists to
show the money flow of the proposed mechanism in a way that a judge can audit:

    tutor pays a lower price for their own pet's sterilisation/vaccination
        -> the batch buys off-peak clinic slots at a discount
        -> part of the tutor margin funds vouchers for micro-rescuers
        -> the ML model decides *which* micro-rescuer animals get those vouchers
        -> escrow holds the money until the clinic confirms the voucher was used

Payment and escrow are simulated; there is no payment provider integration, no
physical goods and no logistics in this repository.

Every business number lives in :class:`SimulationAssumptions`, and each field is
labelled with where it comes from:

* ``VERIFIED`` -- PUBLISHED Malaysian price lists (private-clinic sterilisation
  prices, SPCA Selangor low-cost rates, Billplz FPX RM 1.25, HitPay DuitNow QR
  1.2%, Touch 'n Go eWallet MDR 0.5%).  Published list prices, not prices this
  app ever paid.
* ``ASSUMED`` -- our own placeholders (tutor conversion, no-show, batch size,
  share of margin redirected, FX, the single RM point inside a published range).
  None of them was measured.

Only two constants come from verified Kaggle data and are named ``VERIFIED_*``:
the 28.0% stall base rate and the offline Top-10% precision of the SHIPPED
artifact (65.9%), measured on the Kaggle ``train.csv`` under the PRIMARY
``cold_start`` protocol -- see ``TRAIN_REPORT.md``.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import pandas as pd

# --- verified numbers (Kaggle train.csv, see TRAIN_REPORT.md) ----------------
VERIFIED_STALL_BASE_RATE = 0.28  # AdoptionSpeed == 4 share of the 14,993 rows
# Offline Top-10% precision of the SHIPPED artifact (artifacts/model.joblib, variant
# C_blend_90: 0.90 x regularised LightGBM on the 49-column listing matrix + 0.10 x
# in-fold TF-IDF LogisticRegression on Description) under the PRIMARY `cold_start`
# protocol -- GroupKFold(5) grouped by RescuerID: 65.9% of the top-decile listings
# stall vs 28.0% for random picks, a 2.35x lift.  The 0.676 / 2.41x figure of
# PROJECT_BRIEF.md variant 5 was a `warm_history` (optimistic: the same rescuer
# appears in train and validation) reference and is NOT what this app's model
# achieves -- do not quote it for the shipped model.
VERIFIED_TOP10_PRECISION = 0.659
VERIFIED_RANDOM_TOP10_PRECISION = 0.280

# --- PUBLISHED Malaysian price references (reputable, but NOT paid by us) -----
# This project never transacted any of this: the numbers below are list prices
# printed by Malaysian clinics, shelters and payment gateways, used to replace the
# first-draft guesses.  They are labelled "VERIFIED (published)" in the UI to keep
# them apart from the ASSUMED parameters.
#
# Private clinics, Selangor / KL (published ranges for vaccine + sterilisation):
#   cat RM 250-600, dog RM 180-800.
# SPCA Selangor low-cost rates (spca.org.my): vaccination RM 50; low-cost
#   vaccine + neutering RM 180; shelter upkeep ~RM 250/month for a cat and
#   ~RM 415/month for a dog -- an avoided COST reference, never counted as revenue.
# Payment gateways (published merchant fees):
#   FPX via Billplz Basic: RM 1.25 flat per transaction.
#   DuitNow QR via HitPay: 1.2% per transaction -> cheaper only below RM 104.17.
#   Touch 'n Go eWallet MDR: 0.5% from 01/01/2027, waived up to RM 4,000/month.
FPX_FLAT_FEE_MYR = 1.25
DUITNOW_QR_FEE_RATE = 0.012
TNG_EWALLET_MDR_RATE = 0.005
TNG_EWALLET_MDR_FROM = "2027-01-01"
TNG_EWALLET_WAIVER_MONTHLY_MYR = 4_000.0
PAYMENT_FEE_MODES: tuple[str, ...] = ("fpx_flat", "duitnow_qr")

IS_SIMULATION_NOTICE = (
    "SIMULATION: no real payment, clinic, escrow or user was involved. Prices taken from "
    "published Malaysian price lists were never paid by this app and every other business "
    "parameter is ASSUMED, not measured; only the stall base rate "
    f"({VERIFIED_STALL_BASE_RATE:.1%}) and the offline Top-10% precision "
    f"({VERIFIED_TOP10_PRECISION:.1%}, shipped model, cold_start protocol) come from the "
    "Kaggle training data."
)

ESCROW_STEPS: tuple[str, ...] = (
    "1. Tutor joins the batch and pledges a slot",
    "2. Payment captured on the gateway page - FPX flat fee, SIMULATED",
    "3. Funds held in escrow until the clinic confirms the voucher was used",
    "4. Clinic confirms the voucher; escrow releases the batch price to the clinic",
    "5. Expired / no-show vouchers are refunded and their slot returns to the pool",
)


@dataclass(frozen=True)
class SimulationAssumptions:
    """SIMULATION parameters. Each field is labelled VERIFIED (published price) or ASSUMED.

    VERIFIED means "taken from a published Malaysian price list" (clinic ranges,
    SPCA Selangor low-cost rates, gateway fee schedules) -- it does NOT mean this
    project ever paid or charged that price.  ASSUMED means our own placeholder.
    The two are never mixed silently: the UI shows the label next to the control.
    """

    active_users: int = 1000                 # ASSUMED monthly active users
    tutor_buyer_rate: float = 0.05           # ASSUMED share of MAU buying a voucher for their own pet
    # ASSUMED: RM 230 saves the tutor RM 120 (34%) against the RM 350 private-clinic price
    tutor_price_myr: float = 230.0
    # VERIFIED range (Selangor/KL private clinics: cat RM 250-600, dog RM 180-800);
    # the single RM 350 point inside that range is ASSUMED
    clinic_list_price_myr: float = 350.0
    # ASSUMED: lands the batch clinic cost at ~RM 180, the published SPCA Selangor
    # low-cost vaccine + neutering price
    clinic_batch_discount: float = 0.4857
    # VERIFIED published fee schedules; which one we would use is ASSUMED
    payment_fee_mode: str = "fpx_flat"       # "fpx_flat" (RM 1.25/transaction, Billplz Basic)
    payment_fee_flat_myr: float = FPX_FLAT_FEE_MYR       # VERIFIED: FPX Billplz Basic RM 1.25 flat
    payment_fee_rate: float = DUITNOW_QR_FEE_RATE        # VERIFIED: DuitNow QR HitPay 1.2% (mode duitnow_qr)
    vaccine_unit_cost_myr: float = 50.0      # VERIFIED: SPCA Selangor published vaccination price
    # VERIFIED but reference-ONLY: SPCA Selangor published monthly shelter upkeep.
    # A cost avoided, NEVER counted as revenue in any figure below.
    shelter_cat_monthly_myr: float = 250.0
    shelter_dog_monthly_myr: float = 415.0
    subsidy_share_of_margin: float = 0.50    # ASSUMED share of gross margin redirected to micro-rescuers
    batch_size_target: int = 20              # ASSUMED tutors needed to close one batch
    batch_close_rate: float = 0.80           # ASSUMED share of batches that fill within 24-72h
    no_show_rate: float = 0.10               # ASSUMED paid vouchers never redeemed
    hosting_usd_month: float = 0.0           # demo runs on free tiers; no paid hosting observed yet
    inference_usd_per_1000_users: float = 0.0  # local CPU LightGBM: no per-call API cost
    fx_myr_per_usd: float = 4.40             # ASSUMED exchange rate
    seed: int = 42

    def __post_init__(self) -> None:
        if self.payment_fee_mode not in PAYMENT_FEE_MODES:
            raise ValueError(
                f"payment_fee_mode must be one of {PAYMENT_FEE_MODES}, "
                f"got {self.payment_fee_mode!r}"
            )

    @property
    def clinic_unit_cost_myr(self) -> float:
        """Batch price paid to the clinic per redeemed voucher (SIMULATED)."""
        return self.clinic_list_price_myr * (1.0 - self.clinic_batch_discount)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


PAYMENT_FEE_NOTICE = (
    f"SIMULATED gateway fees from PUBLISHED fee schedules (no gateway, QR or wallet is "
    f"integrated): FPX via Billplz Basic = RM {FPX_FLAT_FEE_MYR:.2f} flat per transaction; "
    f"DuitNow QR via HitPay = {DUITNOW_QR_FEE_RATE:.1%} of the ticket, so FPX is cheaper "
    f"above RM {FPX_FLAT_FEE_MYR / DUITNOW_QR_FEE_RATE:,.2f}; Touch 'n Go eWallet MDR = "
    f"{TNG_EWALLET_MDR_RATE:.1%} from {TNG_EWALLET_MDR_FROM} and waived up to "
    f"RM {TNG_EWALLET_WAIVER_MONTHLY_MYR:,.0f}/month. The simulation charges the FPX flat fee."
)


def payment_fee_scenarios(
    n_tutors: int,
    assumptions: SimulationAssumptions | None = None,
) -> dict[str, Any]:
    """What ``n_tutors`` paid vouchers would cost on each published gateway fee schedule.

    SIMULATED arithmetic on PUBLISHED rates: no gateway was contacted and no fee was
    paid.  The Touch 'n Go eWallet line is the 0.5% MDR that applies from
    ``TNG_EWALLET_MDR_FROM`` and is waived while monthly sales stay under
    ``TNG_EWALLET_WAIVER_MONTHLY_MYR``, so it is informational only here.
    """
    a = assumptions or SimulationAssumptions()
    gross = n_tutors * a.tutor_price_myr
    fpx_flat = n_tutors * a.payment_fee_flat_myr
    duitnow_qr = gross * a.payment_fee_rate
    return {
        "mode_in_use": a.payment_fee_mode,
        "fpx_flat_myr": fpx_flat,
        "duitnow_qr_myr": duitnow_qr,
        "tng_ewallet_mdr_myr": gross * TNG_EWALLET_MDR_RATE,
        "cheaper_mode": "fpx_flat" if fpx_flat <= duitnow_qr else "duitnow_qr",
        "fpx_cheaper_above_rm": a.payment_fee_flat_myr / a.payment_fee_rate,
    }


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

    clinic_unit_cost = a.clinic_unit_cost_myr
    redeemed = [rng.random() >= a.no_show_rate for _ in range(n_tutors)]
    n_redeemed = int(sum(redeemed))
    n_expired = int(n_tutors - n_redeemed)

    collected_gross = n_tutors * a.tutor_price_myr
    refunds = n_expired * a.tutor_price_myr
    revenue = collected_gross - refunds
    if a.payment_fee_mode == "fpx_flat":
        # published FPX flat fee, charged per paid transaction and assumed non-refundable
        payment_fees = n_tutors * a.payment_fee_flat_myr
    else:  # "duitnow_qr": published percentage fee, also assumed non-refundable
        payment_fees = collected_gross * a.payment_fee_rate
    clinic_payout = n_redeemed * clinic_unit_cost
    gross_margin = revenue - clinic_payout - payment_fees
    subsidy_pool = max(gross_margin, 0.0) * a.subsidy_share_of_margin
    subsidised_vouchers = int(subsidy_pool // clinic_unit_cost) if clinic_unit_cost > 0 else 0
    # the same pool spent on SPCA Selangor RM 50 vaccinations instead of full vouchers
    subsidised_vaccines = (
        int(subsidy_pool // a.vaccine_unit_cost_myr) if a.vaccine_unit_cost_myr > 0 else 0
    )

    return {
        "is_simulation": True,
        "seed": a.seed if seed is None else seed,
        "assumptions": a.as_dict(),
        "n_tutors": int(n_tutors),
        "clinic_unit_cost_myr": clinic_unit_cost,
        "payment_fee_mode": a.payment_fee_mode,
        "payment_fee_scenarios": payment_fee_scenarios(n_tutors, a),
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
        "subsidised_vaccines_equivalent": subsidised_vaccines,
        "vaccine_unit_cost_myr": a.vaccine_unit_cost_myr,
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
        "clinic_unit_cost_rm": batch["clinic_unit_cost_myr"],
        "payment_fee_mode": batch["payment_fee_mode"],
        "payment_fee_scenarios": batch["payment_fee_scenarios"],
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
        "subsidised_vaccines_equivalent": batch["subsidised_vaccines_equivalent"],
        "vaccine_unit_cost_rm": batch["vaccine_unit_cost_myr"],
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
