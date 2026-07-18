"""
Stats Engine
------------
This is the "grounding" layer for the AI Business Advisor.

WHY THIS EXISTS: an LLM on its own cannot know your actual sales numbers -
it would either refuse or hallucinate plausible-sounding fake stats. So
instead of asking the LLM "why did sales drop?", we:
  1. Compute the REAL number ourselves in pandas (this file)
  2. Hand that real number to the LLM
  3. Ask the LLM only to explain/phrase it in plain English

This pattern is a simplified form of RAG (Retrieval-Augmented Generation) -
"retrieval" here is a direct pandas query instead of a vector database,
which is the right level of complexity for structured business data like
this (vector search is for unstructured text/documents, not clean tables).
"""

import pandas as pd

DATA_PATH = "clean_data/master_orders.csv"

def _load():
    df = pd.read_csv(DATA_PATH, parse_dates=["order_purchase_timestamp"])
    order_level = df.drop_duplicates(subset="order_id")
    delivered = order_level[order_level["order_status"] == "delivered"].copy()
    return df, order_level, delivered


def revenue_trend(n_months=3):
    """Compare the last n_months of revenue to the n_months before that."""
    _, _, delivered = _load()
    valid = delivered["order_year_month"].value_counts()
    valid_months = sorted(valid[valid > 10].index)
    monthly = delivered[delivered["order_year_month"].isin(valid_months)] \
        .groupby("order_year_month")["total_payment_value"].sum().sort_index()

    recent = monthly.iloc[-n_months:]
    prior = monthly.iloc[-2*n_months:-n_months]
    recent_avg, prior_avg = recent.mean(), prior.mean()
    pct_change = (recent_avg - prior_avg) / prior_avg * 100

    return {
        "recent_months": list(recent.index),
        "recent_avg_revenue": round(recent_avg, 2),
        "prior_months": list(prior.index),
        "prior_avg_revenue": round(prior_avg, 2),
        "pct_change": round(pct_change, 2),
    }


def category_performance(top_n=5):
    """Which categories drive the most / least revenue."""
    _, _, delivered = _load()
    cat_rev = delivered.groupby("category_english")["item_total_value"].sum().sort_values(ascending=False)
    return {
        "top_categories": cat_rev.head(top_n).round(2).to_dict(),
        "bottom_categories": cat_rev.tail(top_n).round(2).to_dict(),
    }


def state_performance(top_n=5):
    _, _, delivered = _load()
    state_rev = delivered.groupby("customer_state")["item_total_value"].sum().sort_values(ascending=False)
    return {
        "top_states": state_rev.head(top_n).round(2).to_dict(),
        "bottom_states": state_rev.tail(top_n).round(2).to_dict(),
    }


def review_score_drivers():
    """What actually correlates with bad reviews (grounded in the RF model finding)."""
    _, order_level, delivered = _load()
    reviewed = delivered[delivered["review_score"].isin([1, 2, 4, 5])].copy()
    reviewed["bad_review"] = (reviewed["review_score"] <= 2).astype(int)

    bad = reviewed[reviewed["bad_review"] == 1]
    good = reviewed[reviewed["bad_review"] == 0]

    return {
        "bad_review_pct": round(reviewed["bad_review"].mean() * 100, 2),
        "avg_delivery_delay_bad_reviews": round(bad["delivery_delay_days"].mean(), 2),
        "avg_delivery_delay_good_reviews": round(good["delivery_delay_days"].mean(), 2),
        "avg_delivery_days_bad_reviews": round(bad["delivery_days"].mean(), 2),
        "avg_delivery_days_good_reviews": round(good["delivery_days"].mean(), 2),
        "top_feature_driver": "delivery_delay_days and delivery_days (from Random Forest feature importance ~69% combined)",
    }


def cancellation_rate():
    _, order_level, _ = _load()
    status_pct = order_level["order_status"].value_counts(normalize=True) * 100
    return {
        "cancellation_rate_pct": round(status_pct.get("canceled", 0), 2),
        "full_status_breakdown_pct": status_pct.round(2).to_dict(),
    }


def customer_segments():
    rfm = pd.read_csv("/home/claude/retail_bi/clean_data/rfm_segmented.csv")
    summary = rfm.groupby("segment").agg(
        customers=("customer_unique_id", "count"),
        avg_recency_days=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).round(1)
    return summary.to_dict(orient="index")


if __name__ == "__main__":
    import json
    print("REVENUE TREND:\n", json.dumps(revenue_trend(), indent=2))
    print("\nCATEGORY PERFORMANCE:\n", json.dumps(category_performance(), indent=2))
    print("\nREVIEW DRIVERS:\n", json.dumps(review_score_drivers(), indent=2))
    print("\nCANCELLATION:\n", json.dumps(cancellation_rate(), indent=2))
