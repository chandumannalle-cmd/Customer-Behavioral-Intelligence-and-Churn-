import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

RANDOM_SEED = 42


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def generate_customers(n: int = 2500, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    today = datetime(2026, 12, 16)

    customer_id = np.array([f"C{str(i).zfill(5)}" for i in range(1, n + 1)])

    regions = np.array(["North", "South", "East", "West", "Central"])
    region = rng.choice(regions, size=n, p=[0.22, 0.2, 0.2, 0.2, 0.18])

    acquisition_channel = rng.choice(
        ["Organic", "Paid Ads", "Referral", "Partner", "Outbound"],
        size=n,
        p=[0.35, 0.25, 0.18, 0.12, 0.10],
    )

    plan = rng.choice(["Basic", "Standard", "Premium"], size=n, p=[0.45, 0.35, 0.2])
    base_fee = np.select([plan == "Basic", plan == "Standard", plan == "Premium"], [29, 59, 99])
    monthly_fee = (base_fee + rng.normal(0, 3, size=n)).clip(15, 150).round(2)

    tenure_months = rng.integers(1, 61, size=n)
    signup_date = [today - timedelta(days=int(t * 30 + rng.integers(0, 28))) for t in tenure_months]

    # Engagement / usage
    # Basic users tend to have lower engagement; premium slightly higher.
    plan_engagement_boost = np.select([plan == "Basic", plan == "Standard", plan == "Premium"], [-0.2, 0.0, 0.25])
    base_sessions = rng.gamma(shape=3.0, scale=4.0, size=n) * (1 + plan_engagement_boost)
    sessions_last_30d = np.clip(base_sessions + rng.normal(0, 2.5, size=n), 0, 60).round(0).astype(int)

    avg_session_minutes = np.clip(rng.normal(18 + plan_engagement_boost * 5, 6, size=n), 1, 90).round(1)

    # Recency: more sessions -> more recent login
    recency_lambda = np.clip(18 - sessions_last_30d * 0.4 + rng.normal(0, 2, size=n), 1, 40)
    days_since_last_login = rng.poisson(lam=recency_lambda).astype(int)
    days_since_last_login = np.clip(days_since_last_login, 0, 120)

    feature_adoption_score = np.clip(
        25 + sessions_last_30d * 1.6 + rng.normal(0, 10, size=n) + np.select([plan == "Premium", plan == "Standard", plan == "Basic"], [10, 4, 0]),
        0,
        100,
    ).round(1)

    # Transactions / revenue behavior
    monthly_transactions = np.clip(
        (sessions_last_30d * rng.uniform(0.1, 0.6, size=n) + rng.normal(1.5, 1.2, size=n)).round(0),
        0,
        80,
    ).astype(int)

    avg_order_value = np.clip(
        rng.normal(45, 15, size=n) + np.select([plan == "Premium", plan == "Standard", plan == "Basic"], [25, 10, 0]),
        5,
        250,
    ).round(2)

    total_spend_last_6m = (
        monthly_transactions * avg_order_value * rng.uniform(4.0, 6.5, size=n) * (1 - rng.uniform(0, 0.15, size=n))
    ).round(2)

    # Support & billing friction
    support_tickets_90d = rng.poisson(lam=np.clip(1.2 + (30 - sessions_last_30d) * 0.03, 0.2, 5), size=n)
    support_tickets_90d = np.clip(support_tickets_90d + (rng.random(n) < 0.08) * rng.integers(2, 6, size=n), 0, 15).astype(int)

    avg_resolution_hours = np.clip(rng.normal(18 + support_tickets_90d * 3, 8, size=n), 1, 120).round(1)

    payment_failures_6m = rng.binomial(n=3, p=np.clip(0.08 + (monthly_fee - 40) / 500, 0.02, 0.35), size=n)
    payment_failures_6m = np.clip(payment_failures_6m + (rng.random(n) < 0.05) * rng.integers(1, 4, size=n), 0, 8).astype(int)

    discount_used = (rng.random(n) < np.select([plan == "Basic", plan == "Standard", plan == "Premium"], [0.35, 0.25, 0.15])).astype(int)
    price_sensitivity = np.clip(rng.normal(0.5 + (plan == "Basic") * 0.15 - discount_used * 0.1, 0.18, size=n), 0, 1).round(3)

    # Satisfaction
    # Lower with tickets, payment failures, recency; higher with engagement/adoption
    csat_base = 78 + (feature_adoption_score - 50) * 0.18 - support_tickets_90d * 2.2 - payment_failures_6m * 3.5 - days_since_last_login * 0.12
    csat_score = np.clip(csat_base + rng.normal(0, 7, size=n), 20, 100).round(1)

    # NPS roughly correlated with CSAT
    nps_score = np.clip((csat_score - 60) / 4 + rng.normal(0, 6, size=n), -100, 100).round(0).astype(int)

    # Competitor pressure / switching signals
    competitor_offer_seen = (rng.random(n) < np.clip(0.18 + price_sensitivity * 0.25 + (plan == "Basic") * 0.05, 0.05, 0.6)).astype(int)
    competitor_mentions = (rng.random(n) < np.clip(0.05 + competitor_offer_seen * 0.25 + (csat_score < 55) * 0.15, 0.01, 0.7)).astype(int)
    web_visits_competitor_30d = rng.poisson(lam=np.clip(0.3 + competitor_offer_seen * 1.2 + price_sensitivity * 0.8, 0.05, 5), size=n)
    web_visits_competitor_30d = np.clip(web_visits_competitor_30d, 0, 20).astype(int)

    # Churn propensity (latent)
    # Drivers: low engagement, high recency, low satisfaction, support friction, payment failures, competitor pressure, price sensitivity, low tenure
    engagement_factor = -0.06 * sessions_last_30d - 0.015 * feature_adoption_score - 0.02 * monthly_transactions
    recency_factor = 0.035 * days_since_last_login
    satisfaction_factor = -0.045 * (csat_score - 60) - 0.01 * nps_score
    support_factor = 0.18 * support_tickets_90d + 0.015 * avg_resolution_hours
    billing_factor = 0.28 * payment_failures_6m + 0.6 * price_sensitivity + 0.01 * (monthly_fee - 50)
    competitor_factor = 0.55 * competitor_offer_seen + 0.6 * competitor_mentions + 0.08 * web_visits_competitor_30d
    tenure_factor = -0.015 * tenure_months
    plan_factor = np.select([plan == "Basic", plan == "Standard", plan == "Premium"], [0.15, 0.0, -0.1])

    # Small regional/channel effects
    channel_factor = np.select(
        [acquisition_channel == "Paid Ads", acquisition_channel == "Outbound", acquisition_channel == "Referral", acquisition_channel == "Partner", acquisition_channel == "Organic"],
        [0.12, 0.18, -0.08, -0.02, 0.0],
    )

    linear = (
        -1.2
        + engagement_factor
        + recency_factor
        + satisfaction_factor
        + support_factor
        + billing_factor
        + competitor_factor
        + tenure_factor
        + plan_factor
        + channel_factor
        + rng.normal(0, 0.35, size=n)
    )
    churn_prob = sigmoid(linear)
    # Calibrate to a realistic rate (~18-25%)
    churn_prob = np.clip(churn_prob * 0.85, 0.01, 0.95)
    churned = (rng.random(n) < churn_prob).astype(int)

    # Assign churn / switch reasons
    reason = np.array(["Not Churned"] * n, dtype=object)
    churn_idx = np.where(churned == 1)[0]

    for i in churn_idx:
        scores = {
            "Price Sensitivity / High Cost": 1.2 * price_sensitivity[i] + 0.015 * max(monthly_fee[i] - 55, 0) + 0.4 * (1 - discount_used[i]),
            "Switched to Competitor": 1.2 * competitor_mentions[i] + 1.0 * competitor_offer_seen[i] + 0.1 * web_visits_competitor_30d[i],
            "Poor Support Experience": 0.25 * support_tickets_90d[i] + 0.02 * avg_resolution_hours[i] + (1 if csat_score[i] < 55 else 0) * 0.5,
            "Low Engagement / No Value": 1.2 * (1 - min(sessions_last_30d[i] / 20, 1)) + 0.02 * days_since_last_login[i] + 0.8 * (1 - min(feature_adoption_score[i] / 60, 1)),
            "Payment / Billing Issues": 0.6 * payment_failures_6m[i] + (0.4 if payment_failures_6m[i] >= 2 else 0),
            "Product Fit / Missing Features": 0.4 * (1 - min(feature_adoption_score[i] / 70, 1)) + (0.3 if plan[i] == "Basic" else 0) + (0.2 if csat_score[i] < 60 else 0),
        }
        # Pick the top scoring reason with slight randomness
        labels = list(scores.keys())
        vals = np.array([scores[k] for k in labels], dtype=float)
        vals = vals + rng.normal(0, 0.05, size=len(vals))
        reason[i] = labels[int(np.argmax(vals))]

    # For non-churned, mark "at-risk" hints via a flag (not a reason)
    at_risk = (
        (churn_prob > 0.35)
        & (churned == 0)
    ).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "signup_date": [d.date().isoformat() for d in signup_date],
            "tenure_months": tenure_months,
            "region": region,
            "acquisition_channel": acquisition_channel,
            "plan": plan,
            "monthly_fee": monthly_fee,
            "sessions_last_30d": sessions_last_30d,
            "avg_session_minutes": avg_session_minutes,
            "days_since_last_login": days_since_last_login,
            "feature_adoption_score": feature_adoption_score,
            "monthly_transactions": monthly_transactions,
            "avg_order_value": avg_order_value,
            "total_spend_last_6m": total_spend_last_6m,
            "support_tickets_90d": support_tickets_90d,
            "avg_resolution_hours": avg_resolution_hours,
            "payment_failures_6m": payment_failures_6m,
            "discount_used": discount_used,
            "price_sensitivity": price_sensitivity,
            "nps_score": nps_score,
            "csat_score": csat_score,
            "competitor_offer_seen": competitor_offer_seen,
            "competitor_mentions": competitor_mentions,
            "web_visits_competitor_30d": web_visits_competitor_30d,
            "churned": churned,
            "churn_probability_modelled": churn_prob.round(4),
            "churn_reason": reason,
            "at_risk_flag": at_risk,
        }
    )

    # Add a simple revenue-at-risk proxy
    df["monthly_revenue"] = (df["monthly_fee"] * (1 - 0.1 * df["discount_used"])).round(2)
    return df


def main():
    out_path = Path(__file__).resolve().parents[1] / "data" / "customers.csv"
    df = generate_customers(n=2500, seed=RANDOM_SEED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} rows to {out_path}")


if __name__ == "__main__":
    main()
