# AI-Powered Retail Business Intelligence Platform

Built on the Olist Brazilian E-Commerce dataset (~100K real orders, 2016-2018).
Source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

📄 **See [DOCUMENTATION.md](./DOCUMENTATION.md) for the full write-up** — problem statement, architecture diagrams, ER diagram, business questions answered, and complete ML model results.

## Structure

```
retail_bi/
  raw_data/                 <- original Kaggle CSVs (9 files)
  clean_data/
    master_orders.csv       <- cleaned + merged fact table (order-item level)
    rfm_table.csv
    rfm_segmented.csv
  models/
    review_classifier.pkl   <- Random Forest, predicts bad review probability
    segmentation.pkl        <- K-Means + scaler for RFM segments
  charts/                   <- static EDA charts (png)
  stats_engine.py           <- computes real business stats from the data
  ai_advisor.py             <- routes questions -> stats_engine -> LLM prompt
  train_and_save_models.py  <- retrains and re-pickles the models
  streamlit_app.py          <- the web app (5 pages)
  requirements.txt
```

## Running it

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

To get real (not template) AI Chat answers, set an env var before running:

```
export GEMINI_API_KEY=your_key_here     # free key: https://aistudio.google.com/app/apikey
```

## What was intentionally left out (and why)

- No formal SQL data warehouse / star schema with stored procs & triggers -
  the dataset is small enough that a merged pandas table does the same job
  without the extra infra. Would add this at real production scale.
- No Airflow / scheduled pipeline - this isn't a live/recurring data feed,
  so a script you run manually is enough.
- Churn prediction was dropped - only ~3% of customers ever ordered twice
  in this dataset, so there isn't enough repeat-purchase signal to model
  churn honestly. Replaced with RFM segmentation + a bad-review classifier,
  which the data actually supports.
- Revenue forecasting only has ~21 months of data - a Linear Regression
  model overfit this (0 error) because of how few rows it had vs its lag
  features. Random Forest gave a more honest ~9% MAE and is the one worth
  quoting.

## Key findings from EDA / modeling

- Revenue in Jun-Aug 2018 was down ~10.6% vs Mar-May 2018.
- Delivery is early on average across every state, but the orders that DO
  run late are the main driver of 1-2 star reviews (bad-review orders
  average ~20 delivery days vs ~11 for good reviews).
- Sao Paulo (SP) alone generates more revenue than the next 4 states combined.
- Cancellation rate is low (0.47%) - not a problem area worth chasing.
