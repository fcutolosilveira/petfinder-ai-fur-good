"""Thin Streamlit UI for petfinder-ai-fur-good.

Two tabs, nothing else:

1. ``Group-Buy Batch (Demo)``  -- the *SIMULATED* money flow of
   ``core/batch_sim.py`` (group-buy vouchers, simulated FPX / DuitNow QR checkout
   and escrow, voucher allocation, micro-rescuer anti-abuse checks).
2. ``Live Rescue Risk Scorer`` -- the trained LightGBM stall-risk model behind
   ``core/scoring.py``: one listing at a time (web form or raw JSON) and a CSV
   batch.

All logic lives in ``core/``; this file only collects inputs and renders output.
No LLM, no network call, no payment provider: inference is local CPU only.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import os
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from core import batch_sim
from core.features import FURLENGTH_LABELS, GENDER_LABELS, HEALTH_LABELS, MATURITY_LABELS
from core.scoring import (
    ASSUMED_GUARDRAILS,
    BASE_RATE,
    DEFAULT_MODEL_PATH,
    load_model,
    rescuer_subsidy_eligibility,
    score_animal,
    score_frame,
)

REPO_ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("PETRISK_MODEL_PATH", str(DEFAULT_MODEL_PATH)))

VERIFIED_TOP10_PRECISION = batch_sim.VERIFIED_TOP10_PRECISION
VERIFIED_RANDOM_PRECISION = batch_sim.VERIFIED_RANDOM_TOP10_PRECISION

STATE_OPTIONS: dict[str, int | None] = {
    "Selangor (41326) - Klang Valley": 41326,
    "Kuala Lumpur (41401) - Klang Valley": 41401,
    "Other / unknown state": None,
}
YES_NO_NOT_SURE = {"Yes (1)": 1, "No (2)": 2, "Not sure (3)": 3}

# SimulationAssumptions fields whose default comes from a PUBLISHED Malaysian price
# list (see the header of core/batch_sim.py). "VERIFIED (published)" still means
# "printed by a clinic, shelter or gateway" - never "paid by this app".
PUBLISHED_PRICE_REFERENCES: dict[str, str] = {
    "clinic_list_price_myr": (
        "VERIFIED range: Selangor/KL private clinics, cat RM 250-600, dog RM 180-800 "
        "(the RM 350 point inside it is ASSUMED)"
    ),
    "payment_fee_flat_myr": "VERIFIED: FPX via Billplz Basic, RM 1.25 per transaction",
    "payment_fee_rate": "VERIFIED: DuitNow QR via HitPay, 1.2% of the ticket",
    "vaccine_unit_cost_myr": "VERIFIED: SPCA Selangor, vaccination RM 50",
    "shelter_cat_monthly_myr": (
        "VERIFIED: SPCA Selangor, ~RM 250/month upkeep - cost avoided, NOT revenue"
    ),
    "shelter_dog_monthly_myr": (
        "VERIFIED: SPCA Selangor, ~RM 415/month upkeep - cost avoided, NOT revenue"
    ),
}


def _model_kwargs(bundle: dict[str, Any] | None) -> dict[str, Any]:
    """Pin scoring to the artifact *this* app resolved, never to an implicit default.

    ``core.scoring`` falls back to ``DEFAULT_MODEL_PATH`` whenever neither ``model``
    nor ``model_path`` is given, so a run pointed at a missing file would otherwise
    render the "HEURISTIC fallback" label while scoring with whatever artifact
    happens to sit at ``artifacts/model.joblib``. Passing both keeps the announced
    model source and the number in agreement.
    """
    return {"model": bundle, "model_path": MODEL_PATH}


def _titled(labels: dict[str, int]) -> dict[str, int]:
    """{'extra large': 4} -> {'Extra Large': 4} for select boxes."""
    return {str(key).title(): int(value) for key, value in labels.items()}


st.set_page_config(page_title="PetFinder.my - AI Fur Good", page_icon="🐾", layout="wide")


@st.cache_resource(show_spinner=False)
def _load_bundle(path: str) -> dict[str, Any] | None:
    """Load the trained artifact once per process (``None`` -> heuristic fallback)."""
    return load_model(path)


def demo_candidates() -> pd.DataFrame:
    """Small SYNTHETIC listing pool for the allocation demo (not Kaggle rows)."""
    # ORDER: DemoID, Type, Age, Gender, MaturitySize, FurLength, Vaccinated,
    #        Dewormed, Sterilized, Health, Fee, State, PhotoAmt, Description
    rows = [
        ("A-01", "Dog", 6, 1, 1, 1, 1, 1, 1, 1, 100, 41326, 3,
         "Friendly vaccinated puppy looking for a home."),
        ("A-02", "Cat", 60, 3, 3, 3, 3, 3, 3, 3, 0, 41336, 0, ""),
        ("A-03", "Cat", 24, 2, 2, 1, 1, 1, 1, 1, 50, 41401, 2,
         "Calm adult cat, litter trained."),
        ("A-04", "Dog", 0, 1, 1, 1, 1, 1, 1, 1, 0, 41326, 5,
         "Newborn puppies with mother, will be vaccinated."),
        ("A-05", "Dog", 18, 1, 2, 2, 1, 1, 3, 3, 1000, 41326, 1,
         "Needs urgent medical care after an accident."),
        ("A-06", "Cat", 48, 2, 1, 1, 3, 3, 1, 1, 100, 41336, 0, ""),
        ("A-07", "Dog", 12, 1, 1, 1, 1, 1, 1, 1, 100, 41401, 4,
         "Playful rescue puppy, dewormed and vaccinated."),
        ("A-08", "Cat", 3, 2, 3, 3, 3, 3, 3, 1, 0, 41326, 2,
         "Shy kittens rescued from a construction site."),
    ]
    columns = [
        "DemoID", "Type", "Age", "Gender", "MaturitySize", "FurLength", "Vaccinated",
        "Dewormed", "Sterilized", "Health", "Fee", "State", "PhotoAmt", "Description",
    ]
    return pd.DataFrame(rows, columns=columns)


def _sidebar(bundle: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.title("PetFinder.my - AI Fur Good")
        st.caption(
            "Group-buy sterilisation vouchers for tutors, funded partly by tutor margin and "
            "aimed at micro-rescuers by a stall-risk model."
        )
        st.divider()

        st.subheader("Model status")
        if bundle is None:
            st.warning(
                f"No trained artifact at `{MODEL_PATH}`. Scores come from the labelled "
                "HEURISTIC fallback: they are NOT a model result."
            )
        else:
            data = bundle.get("data", {}) or {}
            if data.get("is_synthetic_smoke"):
                st.error(
                    "The loaded artifact was trained on SYNTHETIC smoke data "
                    "(`--smoke`). It validates the pipeline only: its numbers are NOT a result."
                )
            else:
                st.success(f"Trained artifact: `{Path(bundle.get('artifact_path', MODEL_PATH)).name}`")
            st.caption(
                f"variant: `{bundle.get('best_variant', 'n/a')}` | trained_at: "
                f"{bundle.get('trained_at', 'n/a')} | rows: {data.get('rows', 'n/a')}"
            )
            primary = (bundle.get("metrics") or {}).get("cold_start") or {}
            if primary:
                table = pd.DataFrame(
                    [
                        {
                            "variant": name,
                            "OOF AUC": m.get("auc"),
                            "PR-AUC": m.get("pr_auc"),
                            "Brier": m.get("brier"),
                            "Top-10%": m.get("precision_top10"),
                            "Lift@10%": m.get("lift_top10"),
                        }
                        for name, m in primary.items()
                    ]
                )
                st.dataframe(table, hide_index=True)
                st.caption(
                    "PRIMARY protocol `cold_start`: GroupKFold grouped by RescuerID, so every "
                    "scored listing comes from a rescuer unseen in training."
                )

        st.divider()
        st.subheader("Verified vs. assumed")
        st.caption(
            f"VERIFIED on the Kaggle train.csv: stall base rate {BASE_RATE:.1%}; offline "
            f"Top-10% precision {VERIFIED_TOP10_PRECISION:.1%} vs "
            f"{VERIFIED_RANDOM_PRECISION:.1%} for random picks "
            f"({VERIFIED_TOP10_PRECISION / VERIFIED_RANDOM_PRECISION:.2f}x), measured on the "
            "PRIMARY protocol `cold_start` with the shipped artifact. Every conversion rate, "
            "no-show rate, discount and anti-abuse threshold below is ASSUMED; the clinic, "
            "vaccine, shelter and gateway prices are published Malaysian price lists that "
            "this app never paid."
        )


# ============================================================  tab 1: batch  ==
def _batch_tab(bundle: dict[str, Any] | None) -> None:
    st.subheader("Group-Buy Batch - simulated checkout and escrow")
    st.caption("SIMULATED CHECKOUT / ESCROW - no real payment, clinic or user is involved.")
    st.info(batch_sim.IS_SIMULATION_NOTICE)

    defaults = batch_sim.SimulationAssumptions()
    c1, c2, c3, c4 = st.columns(4)
    active_users = c1.number_input(
        "Active users / month (MAU)", min_value=50, max_value=500_000,
        value=defaults.active_users, step=100,
        help="ASSUMED (not measured): monthly active PetFinder users. With the 5% tutor "
             "buyer rate it sets how many paid vouchers the simulated month contains.",
    )
    tutor_price = c2.number_input(
        "Tutor price per voucher (RM)", min_value=0.0, max_value=500.0,
        value=defaults.tutor_price_myr, step=5.0,
        help="ASSUMED: what a tutor pays for their own pet's vaccine + sterilisation. "
             f"RM {defaults.tutor_price_myr:,.0f} keeps a RM "
             f"{defaults.clinic_list_price_myr - defaults.tutor_price_myr:,.0f} saving under the "
             "private-clinic list price; drop it below the clinic batch cost and the batch "
             "loses money.",
    )
    list_price = c3.number_input(
        "Clinic walk-in list price (RM)", min_value=0.0, max_value=1_000.0,
        value=defaults.clinic_list_price_myr, step=5.0,
        help="VERIFIED (published): private-clinic vaccine + sterilisation in Selangor/KL is "
             "published at RM 250-600 for a cat and RM 180-800 for a dog. The single RM "
             f"{defaults.clinic_list_price_myr:,.0f} point inside that range is ASSUMED.",
    )
    discount = c4.slider(
        "Off-peak batch discount", 0.0, 0.8, defaults.clinic_batch_discount, 0.0001,
        format="%.4f",
        help="ASSUMED: discount the batch negotiates off the list price. 0.4857 lands the "
             "clinic cost at ~RM 180 per voucher, the published SPCA Selangor low-cost "
             "vaccine + neutering price.",
    )

    c5, c6, c7 = st.columns(3)
    no_show = c5.slider(
        "No-show rate of paid vouchers", 0.0, 0.5, defaults.no_show_rate, 0.01,
        help="ASSUMED (not measured): share of paid vouchers never redeemed. Expired "
             "vouchers are refunded, so this eats margin rather than revenue.",
    )
    subsidy_share = c6.slider(
        "Share of gross margin redirected to micro-rescuers", 0.0, 1.0,
        defaults.subsidy_share_of_margin, 0.05,
        help="ASSUMED: share of gross margin put into the subsidy pool that funds vouchers "
             "for micro-rescuers; the rest is platform margin.",
    )
    batch_size = c7.number_input(
        "Tutors needed to close one batch", min_value=2, max_value=200,
        value=defaults.batch_size_target, step=1,
        help="ASSUMED: paid tutors needed before one off-peak clinic batch is booked. Only "
             "changes the number of batches reported, not the money totals.",
    )

    assumptions = batch_sim.SimulationAssumptions(
        active_users=int(active_users),
        tutor_price_myr=float(tutor_price),
        clinic_list_price_myr=float(list_price),
        clinic_batch_discount=float(discount),
        no_show_rate=float(no_show),
        subsidy_share_of_margin=float(subsidy_share),
        batch_size_target=int(batch_size),
    )
    month = batch_sim.monthly_unit_economics(int(active_users), assumptions=assumptions)

    if month["margin_warning"]:
        st.error(month["margin_warning"])

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Simulated revenue (RM)", f"{month['revenue_rm']:,.2f}")
    m2.metric("Clinic payout (RM)", f"{month['clinic_payout_rm']:,.2f}")
    m3.metric("Gross margin (RM)", f"{month['gross_margin_rm']:,.2f}")
    m4.metric("Subsidy pool (RM)", f"{month['subsidy_pool_rm']:,.2f}")
    m5.metric("Net margin after subsidy (RM)", f"{month['net_margin_rm']:,.2f}")
    m6.metric(
        "Subsidised vouchers funded",
        int(month["subsidised_vouchers_funded"]),
        delta=f"or ~{month['subsidised_vaccines_equivalent']} vaccines",
        delta_color="off",
        help=(
            "SIMULATED: full vaccine + sterilisation vouchers the subsidy pool pays for at the "
            f"batch clinic cost (RM {month['clinic_unit_cost_rm']:,.2f}). The delta is the same "
            f"pool spent on SPCA Selangor vaccinations (published price RM "
            f"{month['vaccine_unit_cost_rm']:,.0f} each) instead."
        ),
    )
    st.caption(
        f"paying tutors {month['paying_tutors']} | batches opened {month['batches_opened']} | "
        f"vouchers redeemed {month['vouchers_redeemed']} | payment fees RM "
        f"{month['payment_fees_rm']:,.2f} | hosting + inference per 1,000 users USD "
        f"{month['infra_cost_per_1000_users_usd']:.2f} (free tiers + local CPU) | pets served "
        f"(simulated) {month['pets_served_simulated']} | Top-10% precision (verified, offline) "
        f"{month['offline_top10_precision_verified']:.1%} vs "
        f"{month['offline_random_precision_verified']:.1%} random"
    )
    saving_myr = assumptions.clinic_list_price_myr - assumptions.tutor_price_myr
    saving_pct = saving_myr / assumptions.clinic_list_price_myr if assumptions.clinic_list_price_myr else 0.0
    st.caption(
        f"Tutor pays RM {assumptions.tutor_price_myr:,.2f} vs. batch clinic cost RM "
        f"{month['clinic_unit_cost_rm']:,.2f} per voucher: the tutor saves RM {saving_myr:,.2f} "
        f"({saving_pct:.1%}) on the RM {assumptions.clinic_list_price_myr:,.2f} walk-in list "
        "price. SIMULATED."
    )
    fee = month["payment_fee_scenarios"]
    st.caption(
        f"Gateway fees for this month's {month['paying_tutors']} paid vouchers - PUBLISHED rates, "
        f"SIMULATED: FPX flat RM {fee['fpx_flat_myr']:,.2f} vs. DuitNow QR "
        f"{batch_sim.DUITNOW_QR_FEE_RATE:.1%} RM {fee['duitnow_qr_myr']:,.2f} vs. Touch 'n Go "
        f"eWallet {batch_sim.TNG_EWALLET_MDR_RATE:.1%} RM {fee['tng_ewallet_mdr_myr']:,.2f} "
        f"(applies from {batch_sim.TNG_EWALLET_MDR_FROM}, waived while monthly sales stay under "
        f"RM {batch_sim.TNG_EWALLET_WAIVER_MONTHLY_MYR:,.0f}). Cheaper at this ticket: "
        f"`{fee['cheaper_mode']}`. {batch_sim.PAYMENT_FEE_NOTICE}"
    )
    st.caption(
        f"Reference only, NOT revenue: SPCA Selangor publishes about RM "
        f"{assumptions.shelter_cat_monthly_myr:,.0f}/month to keep a cat and RM "
        f"{assumptions.shelter_dog_monthly_myr:,.0f}/month to keep a dog in a shelter, so every "
        "pet rehomed avoids that cost. No shelter saving is added to any figure above."
    )

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Escrow flow (simulated)**")
        st.markdown("\n".join(f"- {step}" for step in batch_sim.ESCROW_STEPS))
    with right:
        st.markdown("**Assumed parameters in use**")
        with st.expander("Show the SimulationAssumptions table"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "parameter": k,
                            # str() keeps the column single-typed (payment_fee_mode is text)
                            "value": str(v),
                            "basis": PUBLISHED_PRICE_REFERENCES.get(k, "ASSUMED"),
                        }
                        for k, v in assumptions.as_dict().items()
                    ]
                ),
                hide_index=True,
            )
            st.caption(
                f"Only the {BASE_RATE:.1%} stall base rate and the {VERIFIED_TOP10_PRECISION:.1%} "
                "Top-10% precision (shipped model, `cold_start` protocol) come from the Kaggle "
                "data. The clinic, vaccine, shelter and gateway prices are PUBLISHED Malaysian "
                "price lists that this app never paid; every other value is ASSUMED and must be "
                "replaced by pilot data."
            )

    st.divider()
    st.markdown("**Voucher allocation (simulated) - who gets the subsidised slots?**")
    candidates = demo_candidates()
    budget = st.slider(
        "Voucher budget for this batch (simulated)", 0, len(candidates), 3,
        help="ASSUMED: how many subsidised vouchers this demo batch can hand out. The "
             "8-listing pool is synthetic; the ranking below is the real scoring code.",
    )
    allocation = batch_sim.allocate_vouchers(candidates, budget, **_model_kwargs(bundle))
    st.caption(
        f"Ranked by `core.scoring.score_batch` (model source: `{allocation['model_source']}`). "
        f"{allocation['notice']}"
    )
    chosen = allocation["allocated"]
    if len(chosen):
        st.dataframe(
            chosen[
                ["DemoID", "Type", "Age", "PhotoAmt", "risk_probability_calibrated",
                 "priority_key", "voucher_grant"]
            ],
            hide_index=True,
        )
        st.caption(
            f"allocated {allocation['n_allocated']} of {allocation['n_candidates']} demo listings "
            f"(synthetic pool, not Kaggle rows) | priority mix: {allocation['priority_mix']}"
        )
    else:
        st.info("Budget is 0: no subsidised voucher is allocated in this batch.")

    st.divider()
    st.markdown("**Micro-rescuer anti-abuse check - thresholds are ASSUMED**")
    g = ASSUMED_GUARDRAILS
    g1, g2, g3 = st.columns(3)
    phone = g1.checkbox(
        "Phone verified", value=True,
        help="ASSUMED guardrail input: an unverified phone never reaches 'approve'.",
    )
    account_age = g2.number_input(
        "Account age (days)", min_value=0, max_value=3_650, value=120,
        help=f"ASSUMED threshold: the account must be at least {g['min_account_age_days']:g} "
             "days old (a fresh account is sent to manual review).",
    )
    active_listings = g3.number_input(
        "Active listings", min_value=0, max_value=1_000, value=4,
        help=f"ASSUMED threshold: more than {g['max_active_listings']:g} active listings "
             "looks like a reseller, not a micro-rescuer, and is rejected.",
    )
    h1, h2, h3, h4 = st.columns(4)
    vouchers_month = h1.number_input(
        "Subsidised vouchers this month", min_value=0, max_value=20, value=0,
        help=f"ASSUMED threshold: at most {g['max_subsidised_vouchers_per_month']:g} subsidised "
             "vouchers per month per rescuer.",
    )
    devices = h2.number_input(
        "Accounts on the same device", min_value=1, max_value=20, value=1,
        help=f"ASSUMED threshold: more than {g['max_accounts_per_device']:g} accounts on one "
             "device looks like a bot farm and goes to manual review.",
    )
    handovers = h3.number_input(
        "Completed handovers", min_value=0, max_value=1_000, value=3,
        help=f"ASSUMED threshold: at least {g['min_completed_handovers']:g} completed adoption "
             "handover before a subsidy is approved.",
    )
    flagged = h4.checkbox(
        "Flagged for previous abuse", value=False,
        help="ASSUMED guardrail input: a previous abuse flag always blocks approval.",
    )


    outcome = rescuer_subsidy_eligibility(
        {
            "phone_verified": bool(phone),
            "account_age_days": int(account_age),
            "active_listings": int(active_listings),
            "subsidised_vouchers_this_month": int(vouchers_month),
            "accounts_on_same_device": int(devices),
            "completed_handovers": int(handovers),
            "flagged_previous_abuse": bool(flagged),
        }
    )
    verdict = outcome["verdict"]
    if verdict == "approve":
        st.success(f"Verdict: {verdict}")
    elif verdict == "manual_review":
        st.warning(f"Verdict: {verdict}")
    else:
        st.error(f"Verdict: {verdict}")
    st.dataframe(pd.DataFrame(outcome["checks"]), hide_index=True)
    st.caption(
        "Every threshold is ASSUMED and must be calibrated with partner shelters: "
        + ", ".join(f"{k} = {v:g}" for k, v in ASSUMED_GUARDRAILS.items())
    )


# ===========================================================  tab 2: scorer  ==
def _scorer_form() -> dict[str, Any]:
    """Collect one listing from the web form, in the Kaggle code convention."""
    r1 = st.columns(4)
    pet_type = r1[0].selectbox(
        "Type", ["Dog", "Cat"],
        help="Dog or Cat - a real feature of the Kaggle data (VERIFIED training column).",
    )
    age = r1[1].number_input(
        "Age (months; 0 = newborn)", min_value=0, max_value=600, value=6,
        help="Age in months as shown on the listing. VERIFIED input column; values above "
             "255 are clipped to 255 with a warning, like the training data.",
    )
    gender = r1[2].selectbox("Gender", list(_titled(GENDER_LABELS)))
    maturity = r1[3].selectbox("Maturity size", list(_titled(MATURITY_LABELS)))

    r2 = st.columns(4)
    fur = r2[0].selectbox("Fur length", list(_titled(FURLENGTH_LABELS)))
    health = r2[1].selectbox("Health", list(_titled(HEALTH_LABELS)))
    vaccinated = r2[2].selectbox("Vaccinated", list(YES_NO_NOT_SURE))
    dewormed = r2[3].selectbox("Dewormed", list(YES_NO_NOT_SURE))

    r3 = st.columns(4)
    sterilized = r3[0].selectbox("Sterilized", list(YES_NO_NOT_SURE))
    fee = r3[1].number_input(
        "Adoption fee (RM)", min_value=0.0, max_value=5_000.0, value=100.0, step=10.0,
        help="Fee the rescuer asks per animal. VERIFIED input column; values above RM 1,000 "
             "are clipped to 1,000 with a warning, like the training data.",
    )
    state = r3[2].selectbox("State", list(STATE_OPTIONS))
    quantity = r3[3].number_input(
        "Litter size (Quantity)", min_value=1, max_value=50, value=1,
        help="How many animals the listing covers (Kaggle 'Quantity'). VERIFIED input column; "
             "a high quantity is a real stall-risk signal.",
    )

    r4 = st.columns(4)
    photo = r4[0].number_input(
        "Photos", min_value=0, max_value=50, value=3,
        help="Number of photos on the listing (Kaggle 'PhotoAmt'). VERIFIED input column; "
             "fewer photos means higher predicted stall risk.",
    )
    video = r4[1].number_input(
        "Videos", min_value=0, max_value=10, value=0,
        help="Number of videos on the listing (Kaggle 'VideoAmt'). VERIFIED input column.",
    )
    name = r4[2].text_input("Pet name", value="Milo")
    rescuer = r4[3].text_input("RescuerID (blank = brand-new rescuer)", value="")
    description = st.text_area(
        "Description", value="Friendly vaccinated puppy looking for a loving home.", height=80,
    )

    record: dict[str, Any] = {
        "Type": pet_type,
        "Age": float(age),
        "Gender": _titled(GENDER_LABELS)[gender],
        "MaturitySize": _titled(MATURITY_LABELS)[maturity],
        "FurLength": _titled(FURLENGTH_LABELS)[fur],
        "Health": _titled(HEALTH_LABELS)[health],
        "Vaccinated": YES_NO_NOT_SURE[vaccinated],
        "Dewormed": YES_NO_NOT_SURE[dewormed],
        "Sterilized": YES_NO_NOT_SURE[sterilized],
        "Fee": float(fee),
        "State": STATE_OPTIONS[state],
        "Quantity": int(quantity),
        "PhotoAmt": int(photo),
        "VideoAmt": int(video),
        "Name": name,
        "Description": description,
    }
    if rescuer.strip():
        record["RescuerID"] = rescuer.strip()
    return record


def _render_score(result: dict[str, Any]) -> None:
    if not result["ok"]:
        st.error("The record was rejected by `validate_record()` - nothing was scored.")
        for error in result["errors"]:
            st.markdown(f"- {error}")
        return

    probability = float(result["risk_probability_calibrated"])
    raw = float(result["risk_probability"])
    a, b, c = st.columns(3)
    a.metric("Stall risk (>100 days)", f"{probability:.1%}")
    b.metric("Priority", result["priority_label"])
    c.metric("Raw model probability", f"{raw:.1%}")
    st.progress(min(max(probability, 0.0), 1.0))
    st.markdown(f"**Subsidy action:** {result['voucher_action']}")
    st.caption(result["model_note"])
    for warning in result["warnings"]:
        st.warning(warning)
    factors = result.get("top_factors")
    if result.get("factor_source") == "lightgbm_pred_contrib" and factors:
        st.markdown(
            "**Why - top real LightGBM factors for this listing (`pred_contrib=True`, log-odds)**"
        )
        rows = [
            {
                "effect": "increases risk" if entry["contribution"] > 0 else "decreases risk",
                "factor": entry["label"],
                "value": entry["value"],
                "contribution (log-odds)": entry["contribution"],
                "feature": entry["feature"],
            }
            for entry in factors["positive"] + factors["negative"]
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(
            f"Base value (bias) {factors['bias']:+.3f} -> raw margin "
            f"{factors['predicted_margin']:+.3f} of the LightGBM head. Positive contributions push "
            "the stall risk up, negative ones push it down; that head is blended 90/10 with the "
            "TF-IDF text head and the Platt calibrator maps the blend to the final probability "
            "afterwards."
        )
    elif result["signals"]:
        st.markdown("**Why (HEURISTIC fallback signals - NOT a model result)**")
        st.dataframe(
            pd.DataFrame(result["signals"])[["signal", "strength", "reason"]],
            hide_index=True,
        )


def _scorer_tab(bundle: dict[str, Any] | None) -> None:
    st.subheader("Live Rescue Risk Scorer")
    st.caption(
        "Stall risk = probability that a listing is still waiting after 100 days "
        "(AdoptionSpeed == 4). Local CPU inference; no LLM and no network call."
    )

    with st.form("score_form"):
        record = _scorer_form()
        submitted = st.form_submit_button("Score this listing")

    with st.expander("Score a raw JSON record instead (overrides the form when filled)"):
        raw_json = st.text_area(
            "Listing JSON",
            value="",
            height=110,
            placeholder='{"Type": "Cat", "Age": 60, "Sterilized": 3, "Fee": 3000}',
            key="raw_json",
        )

    payload: Any = record
    json_error: str | None = None
    if raw_json.strip():
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            json_error = f"Invalid JSON: {exc}"
            payload = None

    if json_error:
        st.error(json_error)
    elif submitted or raw_json.strip():
        _render_score(score_animal(payload, **_model_kwargs(bundle)))

    st.divider()
    with st.expander("Score a CSV of listings (batch)"):
        st.caption(
            "Same columns as the Kaggle starter data; `Type` and `Age` are required. Rows that "
            "fail `validate_record()` are listed and never scored."
        )
        upload = st.file_uploader("Listings CSV", type=["csv"])
        pasted = st.text_area(
            "... or paste CSV rows",
            value="",
            height=90,
            key="csv_text",
            placeholder="PetID,Type,Age,Fee\nP1,Dog,6,100\nP2,Cat,24,50",
        )

    frame: pd.DataFrame | None = None
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
        except Exception as exc:  # an unreadable upload must never break the page
            st.error(f"Could not read the uploaded CSV: {exc}")
    elif pasted.strip():
        try:
            frame = pd.read_csv(StringIO(pasted))
        except Exception as exc:
            st.error(f"Could not parse the pasted CSV: {exc}")

    if frame is not None:
        try:
            _render_csv_frame(frame, bundle)
        except Exception as exc:  # scoring a bad table must never break the page
            st.error(f"Could not score the CSV: {exc}")


def _render_csv_frame(frame: pd.DataFrame, bundle: dict[str, Any] | None) -> None:
    if frame.empty:
        st.info("The CSV has no rows.")
        return
    outcome = score_frame(frame, **_model_kwargs(bundle))
    if len(outcome["invalid"]):
        st.warning(f"{len(outcome['invalid'])} row(s) failed validation and were not scored.")
        st.dataframe(outcome["invalid"], hide_index=True)
    if outcome["n_scored"] == 0:
        st.info("No valid rows to score.")
        return
    st.caption(
        f"model source: `{outcome['model_source']}` | scored "
        f"{outcome['n_scored']} of {outcome['n_rows']} row(s)"
    )
    st.dataframe(outcome["scored"], hide_index=True)
    st.download_button(
        "Download scored CSV",
        outcome["scored"].to_csv(index=False).encode("utf-8"),
        file_name="scored_listings.csv",
        mime="text/csv",
    )


def main() -> None:
    bundle = _load_bundle(str(MODEL_PATH))
    _sidebar(bundle)
    tab_batch, tab_scorer = st.tabs(["Group-Buy Batch (Demo)", "Live Rescue Risk Scorer"])
    with tab_batch:
        _batch_tab(bundle)
    with tab_scorer:
        _scorer_tab(bundle)


main()
