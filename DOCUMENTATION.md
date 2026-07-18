# AI-Powered Retail Business Intelligence Platform

## Documentation

---

## 1. Problem Statement

Retail and e-commerce businesses generate large volumes of transactional data (orders, customers, products, payments, reviews, delivery logs) but often lack a unified system to turn that data into decisions. Teams end up asking the same recurring questions manually, every time, in spreadsheets: *Which categories are underperforming? Why are customers leaving bad reviews? Which customers are at risk of churn? Where should we focus inventory next month?*

This project builds an end-to-end Business Intelligence platform that:
- Cleans and analyzes real e-commerce order data
- Surfaces the KPIs and trends a retail business actually tracks
- Predicts outcomes (bad reviews, price, demand) using machine learning
- Lets a non-technical user ask business questions in plain English and get answers grounded in the real data, not a generic chatbot response

**Dataset:** [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — ~99,000 real orders placed on the Olist marketplace between 2016 and 2018.

---

## 2. Architecture

```mermaid
flowchart LR
    A[Kaggle CSVs<br/>9 raw tables] --> B[Python / pandas<br/>Clean + Merge]
    B --> C[master_orders.csv<br/>analysis-ready table]
    C --> D[EDA<br/>Pandas / Matplotlib / Plotly]
    C --> E[ML Models<br/>Scikit-learn / XGBoost / LightGBM / CatBoost]
    C --> F[Power BI<br/>4-page dashboard]
    D --> G[Streamlit Web App]
    E --> G
    C --> H[Stats Engine<br/>real-time query layer]
    H --> I[AI Business Advisor<br/>Gemini API]
    G --> I
```

**Why no formal SQL data warehouse:** at ~113K rows, a merged pandas table in memory serves the same purpose as a star schema without the operational overhead of a warehouse, indexes, and stored procedures. At production scale (millions of rows, multiple live write sources), a proper warehouse with fact/dimension tables would be the right call — noted under Future Scope.

---

## 3. Data Model (ER Diagram)

The raw Kaggle data is 9 separate CSVs, joined into one flat analysis table (`master_orders.csv`) at **order-item grain** (one row per product per order).

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    ORDERS ||--o{ ORDER_ITEMS : contains
    ORDER_ITEMS }o--|| PRODUCTS : references
    ORDER_ITEMS }o--|| SELLERS : sold_by
    ORDERS ||--o{ ORDER_PAYMENTS : paid_via
    ORDERS ||--o| ORDER_REVIEWS : reviewed_by
    PRODUCTS }o--|| CATEGORY_TRANSLATION : translates

    CUSTOMERS {
        string customer_id PK
        string customer_unique_id
        string customer_city
        string customer_state
    }
    ORDERS {
        string order_id PK
        string customer_id FK
        string order_status
        datetime order_purchase_timestamp
        datetime order_delivered_customer_date
        datetime order_estimated_delivery_date
    }
    ORDER_ITEMS {
        string order_id FK
        string product_id FK
        string seller_id FK
        float price
        float freight_value
    }
    PRODUCTS {
        string product_id PK
        string product_category_name
        float product_weight_g
    }
    ORDER_PAYMENTS {
        string order_id FK
        string payment_type
        int payment_installments
        float payment_value
    }
    ORDER_REVIEWS {
        string order_id FK
        int review_score
        string review_comment_message
    }
```

**Calculated columns added during cleaning:** `delivery_days`, `delivery_delay_days`, `is_late`, `item_total_value`, `order_year_month` — derived, not present in the raw source.

---

## 4. Data Pipeline

```mermaid
flowchart TD
    A[9 raw Kaggle CSVs] --> B{Clean each table}
    B --> C[Translate category names<br/>PT to EN]
    B --> D[Aggregate payments<br/>to order level]
    B --> E[Flag missing delivery dates<br/>as real business signal, not error]
    C --> F[Merge: orders + items + customers<br/>+ products + sellers + payments + reviews]
    D --> F
    E --> F
    F --> G[master_orders.csv]
    G --> H[Train/save ML models<br/>.pkl files]
    G --> I[Power BI import]
    G --> J[Streamlit app]
```

Run order to reproduce from scratch:
```
python train_and_save_models.py       # bad-review classifier + K-Means segmentation
python compare_models.py              # 6-algorithm comparison
python train_advanced_models.py       # sentiment, price, demand, anomaly, recommender
streamlit run streamlit_app.py        # launch the app
```

---

## 5. Business Questions Answered

| Question | Answer | Where |
|---|---|---|
| What's the sales trend? | Steady growth 2016→2018, plateauing ~R$1M/month by mid-2018; Jun-Aug 2018 down 10.6% vs prior period | Dashboard, AI Chat |
| Best / worst performing states? | São Paulo (SP) alone > next 4 states combined; RR/AP/AC lowest | Dashboard, Power BI |
| Top / bottom categories? | health_beauty, watches_gifts, bed_bath_table lead; niche categories (flowers, arts_and_craftmanship) trail | Dashboard |
| What drives bad reviews? | Delivery time — bad-review orders average ~20 delivery days vs ~11 for good reviews (confirmed by both EDA and Random Forest feature importance ~69% combined) | Dashboard, Prediction, Power BI Key Influencers |
| Cancellation rate? | 0.47% — healthy, not a priority issue | Dashboard |
| Repeat customer rate? | ~3% — informed the decision to use segmentation instead of churn prediction | RFM analysis |
| Customer segments? | 4 segments via K-Means: High-Value, Regular, Lapsed, At-Risk | Customer Segments page, Power BI |
| What should we restock? | Category-level demand growth/decline (min-volume filtered to avoid small-sample noise) | Inventory page |
| Are there unusual/risky orders? | ~2% flagged via Isolation Forest — high value, many installments, slow delivery | Advanced ML |

---

## 6. KPIs Tracked

- Total Revenue, Total Orders, Average Order Value
- Average Review Score, Cancellation Rate, Late Delivery %
- Revenue by category, by state, by month
- Customer segment distribution (RFM)

---

## 7. Machine Learning Models & Results

### Bad-Review Prediction — 6-algorithm comparison
Same features, same train/test split, honestly compared (no cherry-picking):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest** (used in app) | 0.859 | 0.494 | 0.462 | **0.477** |
| LightGBM | 0.825 | 0.406 | 0.548 | 0.467 |
| CatBoost | 0.817 | 0.390 | 0.551 | 0.457 |
| Decision Tree | 0.821 | 0.393 | 0.512 | 0.445 |
| XGBoost | 0.814 | 0.376 | 0.511 | 0.433 |
| Logistic Regression | 0.764 | 0.312 | 0.576 | 0.405 |

Random Forest wins on F1; LightGBM has notably higher recall (catches more true bad reviews at the cost of more false positives) — a real precision/recall trade-off worth discussing, not a clean win either way.

### Other models

| Model | Method | Result | Honest caveat |
|---|---|---|---|
| Sentiment Analysis | TF-IDF + Logistic Regression (Portuguese review text) | F1 = 0.876 | Strong — text is a much stronger signal than structured features |
| Customer Segmentation | K-Means (RFM, k=4) | 4 interpretable segments | Standard, reliable technique for this data |
| Revenue Forecasting | Linear Regression vs Random Forest | RF MAE ≈ R$89K (~9%) | Only 21 months of data; Linear Regression overfit to 0 error — kept as a teaching example of overfitting, not the production model |
| Price Prediction | Random Forest Regressor | R² = 0.454, MAE ≈ R$57 | Moderate — only weight/freight/category available as features, no brand/material/dimensions |
| Demand Forecasting | Random Forest per category | MAE 15–112 orders/month depending on category | Small sample (~19 usable months) — directional, not precise |
| Anomaly Detection | Isolation Forest | Flags ~2% of orders | Fraud-detection proxy — Olist has no labeled fraud data, so this is genuine anomaly detection, not a verified fraud classifier |
| Product Recommendation | Co-purchase pairs + segment popularity | Interpretable pairs (e.g. bed_bath_table + furniture_decor) | Classic collaborative filtering not viable — only ~3% of customers repeat-purchase |

---

## 8. AI Business Advisor

A lightweight grounded-RAG pattern:
1. User asks a question in plain English
2. Keyword router (`ai_advisor.py`) maps it to the right stats function
3. `stats_engine.py` computes the real number directly from the data (pandas — not an LLM guess)
4. That real number is embedded in a prompt sent to Gemini, which is instructed to phrase it in plain language *without* inventing anything
5. A local template-based fallback exists so the logic is provably correct even without an API key

This avoids the most common failure mode of "AI dashboards" — an LLM confidently stating a wrong number. The model only ever rephrases what was actually computed.

---

## 9. Results Summary

- 4 EDA-driven dashboards (Streamlit + Power BI) covering sales, delivery, reviews, and customer segments
- 3 core ML models in production use (Random Forest classifier, K-Means segmentation, RF regressor) plus 5 additional models (sentiment, price, demand, anomaly, recommendation) covering the full scope of the original plan
- A working AI Advisor answering 6 categories of business questions, grounded in real computed statistics
- A 9-page Streamlit web app and a 3-page Power BI dashboard, both custom-themed

---

## 10. Future Scope

- Proper SQL data warehouse (star schema, fact/dimension tables) at production data scale
- Scheduled/automated pipeline (Apache Airflow) for daily data refresh instead of manual script runs
- Real-time fraud labels (if available) to validate the anomaly detection model properly
- Deep learning-based sentiment analysis (e.g. a transformer model) to improve on the current TF-IDF baseline
- A/B testing framework to validate whether AI Advisor recommendations actually improve business outcomes
- Multi-language support for the AI Advisor beyond Portuguese/English

---

## 11. Tech Stack

Python, pandas, NumPy, Scikit-learn, XGBoost, LightGBM, CatBoost, Matplotlib, Plotly, Streamlit, Power BI, Git/GitHub, Google Gemini API

---

## 12. Dataset Source

Olist Brazilian E-Commerce Public Dataset, Kaggle: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
