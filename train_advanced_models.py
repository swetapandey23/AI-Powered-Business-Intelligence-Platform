"""
Advanced ML Models
-------------------
Trains and pickles the remaining models from the original project plan:
  - Sentiment Analysis (TF-IDF + Logistic Regression on Portuguese review text)
  - Price Prediction (Random Forest Regressor)
  - Demand Forecasting per category (Random Forest Regressor, small-sample caveat applies)
  - Anomaly Detection (Isolation Forest — honest stand-in for "fraud detection",
    since Olist has no labeled fraud data)
  - Product Recommendation (co-purchase pairs + segment-based popularity,
    since only ~3% of customers ever repeat-purchase, so classic collaborative
    filtering doesn't have enough signal here)

Run: python train_advanced_models.py
"""
import pandas as pd
import numpy as np
import pickle
from itertools import combinations
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score

df = pd.read_csv("clean_data/master_orders.csv", parse_dates=["order_purchase_timestamp"])
order_level = df.drop_duplicates(subset="order_id")
delivered = order_level[order_level["order_status"] == "delivered"].copy()

# ============ 1. SENTIMENT ANALYSIS ============
reviews = order_level[["review_comment_message", "review_score"]].dropna()
reviews = reviews[reviews["review_score"].isin([1, 2, 4, 5])]
reviews["sentiment"] = (reviews["review_score"] <= 2).astype(int)

tfidf = TfidfVectorizer(max_features=3000, min_df=5, max_df=0.8)
X_text = tfidf.fit_transform(reviews["review_comment_message"])
y_text = reviews["sentiment"]
Xtr, Xte, ytr, yte = train_test_split(X_text, y_text, test_size=0.2, random_state=42, stratify=y_text)
sentiment_model = LogisticRegression(class_weight="balanced", max_iter=1000)
sentiment_model.fit(Xtr, ytr)
sent_f1 = f1_score(yte, sentiment_model.predict(Xte))
print(f"[Sentiment] F1 = {sent_f1:.3f}")

with open("models/sentiment_model.pkl", "wb") as f:
    pickle.dump({"tfidf": tfidf, "model": sentiment_model}, f)

# ============ 2. PRICE PREDICTION ============
price_data = df.dropna(subset=["price", "product_weight_g", "freight_value", "category_english"]).copy()
le_price_cat = LabelEncoder()
price_data["category_enc"] = le_price_cat.fit_transform(price_data["category_english"])
price_feat = ["product_weight_g", "freight_value", "category_enc"]
Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(
    price_data[price_feat], price_data["price"], test_size=0.2, random_state=42)
price_model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
price_model.fit(Xp_tr, yp_tr)
price_r2 = r2_score(yp_te, price_model.predict(Xp_te))
print(f"[Price Prediction] R2 = {price_r2:.3f}")

with open("models/price_model.pkl", "wb") as f:
    pickle.dump({"model": price_model, "le_cat": le_price_cat, "features": price_feat}, f)

# ============ 3. DEMAND FORECASTING (per category) ============
top5_cats = delivered.groupby("category_english")["item_total_value"].sum().sort_values(ascending=False).head(5).index.tolist()
demand_results = {}
for cat in top5_cats:
    cat_data = delivered[delivered["category_english"] == cat]
    monthly = cat_data.groupby("order_year_month").size().reset_index(name="order_count")
    monthly = monthly[~monthly["order_year_month"].isin(["2016-09", "2016-12", "2018-09"])].reset_index(drop=True)
    monthly["month_idx"] = range(len(monthly))
    monthly["lag_1"] = monthly["order_count"].shift(1)
    monthly["lag_2"] = monthly["order_count"].shift(2)
    monthly = monthly.dropna()
    if len(monthly) < 8:
        continue
    train, test = monthly.iloc[:-2], monthly.iloc[-2:]
    feat = ["month_idx", "lag_1", "lag_2"]
    dm_model = RandomForestRegressor(n_estimators=100, max_depth=3, random_state=42)
    dm_model.fit(train[feat], train["order_count"])
    pred = dm_model.predict(test[feat])
    mae = mean_absolute_error(test["order_count"], pred)
    demand_results[cat] = {"actual": test["order_count"].tolist(), "predicted": pred.round(1).tolist(), "mae": round(mae, 1)}

print("[Demand Forecasting]", demand_results)
with open("models/demand_results.pkl", "wb") as f:
    pickle.dump(demand_results, f)

# ============ 4. ANOMALY DETECTION (fraud-detection proxy) ============
anomaly_feat = ["price", "freight_value", "total_payment_value", "payment_installments_max", "delivery_days"]
anomaly_data = delivered.dropna(subset=anomaly_feat)
scaler = StandardScaler()
X_anom = scaler.fit_transform(anomaly_data[anomaly_feat])
iso = IsolationForest(contamination=0.02, random_state=42, n_estimators=200)
iso.fit(X_anom)
print(f"[Anomaly Detection] Flags ~2% of orders as statistically unusual (no labeled fraud data exists — this is a proxy)")

with open("models/anomaly_model.pkl", "wb") as f:
    pickle.dump({"model": iso, "scaler": scaler, "features": anomaly_feat}, f)

# ============ 5. PRODUCT RECOMMENDATION ============
multi_orders = df.groupby("order_id")["category_english"].apply(list)
multi_orders = multi_orders[multi_orders.apply(len) > 1]
pair_counts = Counter()
for cats in multi_orders:
    for pair in combinations(sorted(set(cats)), 2):
        pair_counts[pair] += 1
top_pairs = pair_counts.most_common(10)

rfm = pd.read_csv("clean_data/rfm_segmented.csv")
merged = delivered.merge(rfm[["customer_unique_id", "segment"]], on="customer_unique_id", how="left")
seg_top_categories = {}
for seg in merged["segment"].dropna().unique():
    top = merged[merged["segment"] == seg]["category_english"].value_counts().head(5)
    seg_top_categories[int(seg)] = top.index.tolist()

print("[Recommender] Top pairs and segment preferences saved")
with open("models/recommender.pkl", "wb") as f:
    pickle.dump({"top_pairs": top_pairs, "seg_top_categories": seg_top_categories}, f)

print("\nAll advanced models trained and saved to models/")
