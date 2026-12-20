# ChurnIQ — Customer Behavioral Intelligence & Churn Platform

ChurnIQ is a premium Streamlit-based SaaS-style analytics application for understanding customer behavior, identifying churn/switch-to-competitor risk, and prioritizing retention actions with revenue impact visibility.

## Highlights

- **Premium SaaS UI**: polished dark-teal executive theme, glass-style panels, KPI cards, and smooth visual hierarchy.
- **3D analytics experience**:
  - 3D customer behavior map (sessions × recency × risk/engagement)
  - 3D churn landscape surface by plan and tenure
  - 3D driver/risk landscape (price sensitivity × competitor pressure × churn risk)
  - 3D retention priority matrix (engagement × risk × revenue)
- **Actionable churn intelligence**:
  - Executive KPIs (churn, retention, at-risk accounts, revenue at risk)
  - Usage and engagement behavior comparison (active vs churned)
  - Churn/switch reason analysis and competitor pressure signals
  - Explainable driver model (logistic regression coefficients)
  - Prioritized action queue with CSV export
- **SaaS workflow**: sidebar filters, reset filters, segment drill-downs, and retention playbook.

## Project structure

```text
CBA/
  app.py                # Main Streamlit application (ChurnIQ)
  requirements.txt      # Python dependencies
  README.md             # Project documentation
  .gitignore
  data/
    customers.csv       # Sample customer dataset
    generate_data.py    # Synthetic data generator
```

## Setup

1. Create and activate a Python environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`).

## Regenerate sample data (optional)

```bash
python data/generate_data.py
```

This regenerates `data/customers.csv`.

## Data fields (core)

- **Identity/Lifecycle**: `customer_id`, `signup_date`, `tenure_months`
- **Profile**: `plan`, `monthly_fee`, `region`, `acquisition_channel`
- **Usage/Engagement**: `sessions_last_30d`, `avg_session_minutes`, `days_since_last_login`, `feature_adoption_score`
- **Value**: `monthly_transactions`, `avg_order_value`, `monthly_revenue`
- **Experience/Billing**: `support_tickets_90d`, `avg_resolution_hours`, `payment_failures_6m`, `csat_score`, `nps_score`
- **Switch Signals**: `competitor_offer_seen`, `competitor_mentions`, `price_sensitivity`
- **Outcome**: `churned`, `churn_reason`

## Using your own data

Upload a CSV from the sidebar, or replace `data/customers.csv`. For best results, include the core fields above (especially `churned` plus usage/support/billing/switch-signal columns).

## Notes

- The included dataset is synthetic and intended for demo and product-design purposes.
- Risk scoring uses an interpretable logistic regression model trained on the loaded dataset; use outputs as decision support alongside business judgment.
