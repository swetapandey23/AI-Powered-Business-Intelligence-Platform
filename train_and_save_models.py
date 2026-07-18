import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("clean_data/master_orders.csv", parse_dates=["order_purchase_timestamp"])
order_level = df.drop_duplicates(subset="order_id")
delivered = order_level[order_level["order_status"] == "delivered"].copy()

# ---- Bad review classifier ----
delivered_rev = delivered[delivered["review_score"].isin([1, 2, 4, 5])].copy()
delivered_rev["bad_review"] = (delivered_rev["review_score"] <= 2).astype(int)
delivered_rev["category_english"] = delivered_rev["category_english"].fillna("unknown")
delivered_rev["payment_installments_max"] = delivered_rev["payment_installments_max"].fillna(1)
delivered_rev["delivery_delay_days"] = delivered_rev["delivery_delay_days"].fillna(delivered_rev["delivery_delay_days"].median())

le_cat = LabelEncoder()
le_state = LabelEncoder()
delivered_rev["category_enc"] = le_cat.fit_transform(delivered_rev["category_english"])
delivered_rev["state_enc"] = le_state.fit_transform(delivered_rev["customer_state"])

feat_cols = ["price", "freight_value", "total_payment_value", "payment_installments_max",
             "delivery_delay_days", "delivery_days", "category_enc", "state_enc"]
model_df = delivered_rev.dropna(subset=feat_cols)

X = model_df[feat_cols]
y = model_df["bad_review"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

with open("models/review_classifier.pkl", "wb") as f:
    pickle.dump({"model": clf, "le_cat": le_cat, "le_state": le_state, "features": feat_cols}, f)

# ---- KMeans segmentation ----
rfm = pd.read_csv("clean_data/rfm_segmented.csv")
scaler = StandardScaler()
X_rfm = scaler.fit_transform(rfm[["recency", "frequency", "monetary"]])
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
kmeans.fit(X_rfm)

with open("models/segmentation.pkl", "wb") as f:
    pickle.dump({"scaler": scaler, "kmeans": kmeans}, f)

print("Models saved to models/ folder.")
print("Classifier test accuracy:", clf.score(X_test, y_test))
