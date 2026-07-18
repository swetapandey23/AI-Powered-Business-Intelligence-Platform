"""
Model Comparison — Bad Review Prediction
------------------------------------------
Compares 6 classification algorithms on the same task/features so we can
justify which one actually goes into the app, instead of just picking one.
Run this to regenerate clean_data/model_comparison.csv
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

df = pd.read_csv("clean_data/master_orders.csv", parse_dates=["order_purchase_timestamp"])
order_level = df.drop_duplicates(subset="order_id")
delivered = order_level[order_level["order_status"] == "delivered"].copy()

delivered = delivered[delivered["review_score"].isin([1, 2, 4, 5])].copy()
delivered["bad_review"] = (delivered["review_score"] <= 2).astype(int)
delivered["category_english"] = delivered["category_english"].fillna("unknown")
delivered["payment_installments_max"] = delivered["payment_installments_max"].fillna(1)
delivered["delivery_delay_days"] = delivered["delivery_delay_days"].fillna(delivered["delivery_delay_days"].median())

le_cat = LabelEncoder()
le_state = LabelEncoder()
delivered["category_enc"] = le_cat.fit_transform(delivered["category_english"])
delivered["state_enc"] = le_state.fit_transform(delivered["customer_state"])

features = ["price", "freight_value", "total_payment_value", "payment_installments_max",
            "delivery_delay_days", "delivery_days", "category_enc", "state_enc"]
model_df = delivered.dropna(subset=features)
X = model_df[features]
y = model_df["bad_review"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=42),
    "LightGBM": LGBMClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42, verbose=-1),
    "CatBoost": CatBoostClassifier(iterations=200, depth=6, class_weights=[1, pos_weight], random_state=42, verbose=0),
}

results = []
for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
    results.append({
        "model": name,
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
    })

results_df = pd.DataFrame(results).sort_values("f1", ascending=False)
print(results_df.to_string(index=False))
results_df.to_csv("clean_data/model_comparison.csv", index=False)
print("\nSaved to clean_data/model_comparison.csv")
