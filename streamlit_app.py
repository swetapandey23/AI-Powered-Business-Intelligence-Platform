import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import plotly.express as px
import os

import stats_engine as se
import ai_advisor as advisor

st.set_page_config(page_title="Retail BI Platform", layout="wide", page_icon="📦")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3, .stTitle { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -0.01em; }

.hero-banner {
    background: linear-gradient(120deg, #2E3192 0%, #6C63FF 100%);
    padding: 2.2rem 2.4rem; border-radius: 18px; color: white; margin-bottom: 1.6rem;
}
.hero-banner h1 { color: white !important; margin-bottom: 0.3rem; font-size: 2.1rem; }
.hero-banner p { color: #E4E3FF; font-size: 1.02rem; margin: 0; }

.kpi-row { display: flex; gap: 1rem; margin-bottom: 1.4rem; flex-wrap: wrap; }
.kpi-card { flex: 1; min-width: 180px; border-radius: 14px; padding: 1.1rem 1.3rem;
    color: white; box-shadow: 0 6px 16px rgba(0,0,0,0.08); }
.kpi-icon { font-size: 1.3rem; opacity: 0.9; }
.kpi-number { font-family: 'JetBrains Mono', monospace; font-size: 1.7rem; font-weight: 700; display:block; margin-top: 0.2rem;}
.kpi-label { font-size: 0.78rem; opacity: 0.85; text-transform: uppercase; letter-spacing: 0.06em; }

.kpi-indigo { background: linear-gradient(135deg, #2E3192, #4B4FCF); }
.kpi-teal   { background: linear-gradient(135deg, #00B8A9, #007F73); }
.kpi-orange { background: linear-gradient(135deg, #FF7A45, #E85C22); }
.kpi-slate  { background: linear-gradient(135deg, #4A5568, #2D3748); }

.chip { display:inline-block; padding: 0.22rem 0.65rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; font-family: 'JetBrains Mono', monospace; }
.chip-early { background:#E3FBF8; color:#00806B; }
.chip-ontime{ background:#F1F3F5; color:#495057; }
.chip-late  { background:#FFE8E6; color:#D8281F; }

.insight-box { background: #F7F8FC; border-left: 4px solid #6C63FF; border-radius: 8px;
    padding: 0.9rem 1.1rem; margin: 0.6rem 0; font-size: 0.95rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def kpi_card(icon, label, value, color="indigo"):
    st.markdown(f"""
    <div class="kpi-card kpi-{color}">
        <span class="kpi-icon">{icon}</span>
        <span class="kpi-number">{value}</span>
        <span class="kpi-label">{label}</span>
    </div>""", unsafe_allow_html=True)

def status_chip(days):
    if pd.isna(days): return ""
    if days < -2: return '<span class="chip chip-early">EARLY</span>'
    elif days <= 2: return '<span class="chip chip-ontime">ON TIME</span>'
    else: return '<span class="chip chip-late">LATE</span>'

# ------------------ load data & models once ------------------
@st.cache_data
def load_data():
    df = pd.read_csv("clean_data/master_orders.csv", parse_dates=["order_purchase_timestamp"])
    order_level = df.drop_duplicates(subset="order_id")
    delivered = order_level[order_level["order_status"] == "delivered"].copy()
    rfm = pd.read_csv("clean_data/rfm_segmented.csv")
    return df, order_level, delivered, rfm

@st.cache_resource
def load_models():
    with open("models/review_classifier.pkl", "rb") as f:
        review_model = pickle.load(f)
    with open("models/segmentation.pkl", "rb") as f:
        seg_model = pickle.load(f)
    return review_model, seg_model

@st.cache_resource
def load_advanced_models():
    models = {}
    with open("models/sentiment_model.pkl", "rb") as f:
        models["sentiment"] = pickle.load(f)
    with open("models/price_model.pkl", "rb") as f:
        models["price"] = pickle.load(f)
    with open("models/demand_results.pkl", "rb") as f:
        models["demand"] = pickle.load(f)
    with open("models/anomaly_model.pkl", "rb") as f:
        models["anomaly"] = pickle.load(f)
    with open("models/recommender.pkl", "rb") as f:
        models["recommender"] = pickle.load(f)
    return models

df, order_level, delivered, rfm = load_data()
review_model, seg_model = load_models()
adv = load_advanced_models()

# ------------------ sidebar nav ------------------
st.sidebar.markdown("### 📦 Retail BI")
page = st.sidebar.radio("Navigate", [
    "🏠 Home", "📊 Dashboard", "🔮 Prediction", "👥 Customer Segments", "🧪 Advanced ML",
    "📥 Inventory", "📤 Upload Dataset", "📄 Reports", "💬 AI Chat"
])
page = page.split(" ", 1)[1]  # strip emoji for logic below

# ============================================================
if page == "Home":
    st.markdown("""
    <div class="hero-banner">
        <h1>📦 AI-Powered Retail Business Intelligence</h1>
        <p>Built on the Olist Brazilian E-Commerce dataset — ~100K real orders, 2016-2018</p>
    </div>
    """, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("📦", "Total Orders", f"{order_level.shape[0]:,}", "indigo")
    with k2: kpi_card("💰", "Total Revenue", f"R$ {delivered['total_payment_value'].sum()/1e6:.1f}M", "teal")
    with k3: kpi_card("🧾", "Avg Order Value", f"R$ {delivered.drop_duplicates('order_id')['total_payment_value'].mean():.0f}", "orange")
    with k4: kpi_card("⭐", "Avg Review", f"{order_level['review_score'].mean():.2f}/5", "slate")

    st.write("")
    st.markdown("#### What's inside")
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown("**📊 Dashboard**\n\nSales trend, categories, delivery, reviews — all filterable")
    with c2: st.markdown("**🔮 Prediction**\n\nWill an order get a bad review, based on delivery + price")
    with c3: st.markdown("**👥 Customer Segments**\n\nRFM-based K-Means clustering")
    with c4: st.markdown("**💬 AI Chat**\n\nAsk business questions, answered from the real data")

    st.write("")
    st.markdown("#### Key findings so far")
    st.markdown('<div class="insight-box">📉 Revenue in Jun–Aug 2018 was down <b>10.6%</b> vs Mar–May 2018.</div>', unsafe_allow_html=True)
    st.markdown('<div class="insight-box">🚚 Bad-review orders take <b>~20 days</b> to deliver on average vs <b>~11 days</b> for good reviews — delivery speed is the biggest driver of dissatisfaction, even though delivery is early on average across every state.</div>', unsafe_allow_html=True)
    st.markdown('<div class="insight-box">📍 <b>São Paulo (SP)</b> alone generates more revenue than the next 4 states combined.</div>', unsafe_allow_html=True)
    st.markdown('<div class="insight-box">✅ Cancellation rate is just <b>0.47%</b> — a healthy operation, not a problem area.</div>', unsafe_allow_html=True)

# ============================================================
elif page == "Dashboard":
    st.markdown('<div class="hero-banner"><h1>📊 Sales Dashboard</h1><p>Filter and explore the real order data</p></div>', unsafe_allow_html=True)

    # ---- filters ----
    f1, f2, f3 = st.columns(3)
    with f1:
        regions = sorted(delivered["customer_state"].dropna().unique())
        pick_states = st.multiselect("🗺️ Filter by state", regions, default=[])
    with f2:
        cats = sorted(delivered["category_english"].dropna().unique())
        pick_cats = st.multiselect("🏷️ Filter by category", cats, default=[])
    with f3:
        min_score, max_score = st.select_slider(
            "⭐ Review score range", options=[1, 2, 3, 4, 5], value=(1, 5))

    filtered = delivered.copy()
    if pick_states:
        filtered = filtered[filtered["customer_state"].isin(pick_states)]
    if pick_cats:
        filtered = filtered[filtered["category_english"].isin(pick_cats)]
    filtered = filtered[filtered["review_score"].between(min_score, max_score) | filtered["review_score"].isna()]

    st.caption(f"Showing {filtered.shape[0]:,} order items after filters")

    k1, k2, k3, k4 = st.columns(4)
    with k1: kpi_card("💰", "Revenue", f"R$ {filtered['item_total_value'].sum()/1e3:.0f}K", "indigo")
    with k2: kpi_card("📦", "Orders", f"{filtered['order_id'].nunique():,}", "teal")
    with k3: kpi_card("⭐", "Avg Review", f"{filtered['review_score'].mean():.2f}" if filtered['review_score'].notna().any() else "N/A", "orange")
    with k4: kpi_card("🚚", "Avg Delivery", f"{filtered['delivery_days'].mean():.1f}d" if filtered['delivery_days'].notna().any() else "N/A", "slate")

    st.write("")
    valid = filtered["order_year_month"].value_counts()
    valid_months = sorted(valid[valid > 5].index)
    monthly = filtered[filtered["order_year_month"].isin(valid_months)].groupby("order_year_month")["total_payment_value"].sum().reset_index()

    fig1 = px.line(monthly, x="order_year_month", y="total_payment_value", markers=True,
                    title="Monthly Revenue", labels={"order_year_month": "Month", "total_payment_value": "Revenue (R$)"},
                    color_discrete_sequence=["#2E3192"])
    fig1.update_traces(line_width=3, marker_size=7)
    st.plotly_chart(fig1, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        top_cat = filtered.groupby("category_english")["item_total_value"].sum().sort_values(ascending=False).head(10).reset_index()
        fig2 = px.bar(top_cat, x="item_total_value", y="category_english", orientation="h",
                       title="Top 10 Categories by Revenue", labels={"item_total_value": "Revenue (R$)", "category_english": ""},
                       color_discrete_sequence=["#6C63FF"])
        fig2.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig2, use_container_width=True)

    with c2:
        review_dist = filtered.drop_duplicates("order_id")["review_score"].value_counts(normalize=True).sort_index().reset_index()
        review_dist.columns = ["review_score", "pct"]
        review_dist["pct"] *= 100
        fig3 = px.bar(review_dist, x="review_score", y="pct",
                       title="Review Score Distribution (%)", labels={"review_score": "Star Rating", "pct": "% of Orders"},
                       color="review_score", color_continuous_scale=["#F94144", "#FF7A45", "#eab308", "#84cc16", "#00B8A9"])
        fig3.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    state_rev = filtered.groupby("customer_state")["item_total_value"].sum().sort_values(ascending=False).reset_index()
    fig4 = px.bar(state_rev, x="customer_state", y="item_total_value", title="Revenue by State",
                   labels={"customer_state": "State", "item_total_value": "Revenue (R$)"},
                   color_discrete_sequence=["#2E3192"])
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("🚚 Delivery delay vs review score")
    scatter_data = filtered.drop_duplicates("order_id").dropna(subset=["delivery_delay_days", "review_score"])
    fig5 = px.box(scatter_data, x="review_score", y="delivery_delay_days",
                   title="Delivery Delay by Review Score (negative = delivered early)",
                   labels={"review_score": "Star Rating", "delivery_delay_days": "Delivery Delay (days)"},
                   color_discrete_sequence=["#00B8A9"])
    st.plotly_chart(fig5, use_container_width=True)

    st.write("")
    c3, c4 = st.columns(2)
    with c3:
        pay_mix = filtered.drop_duplicates("order_id")["payment_type_primary"].value_counts().reset_index()
        pay_mix.columns = ["payment_type", "count"]
        fig6 = px.pie(pay_mix, names="payment_type", values="count", title="Payment Method Mix", hole=0.45,
                       color_discrete_sequence=["#2E3192", "#6C63FF", "#00B8A9", "#FF7A45", "#4A5568"])
        st.plotly_chart(fig6, use_container_width=True)

    with c4:
        cat_review = filtered.drop_duplicates("order_id").groupby("category_english")["review_score"].mean().sort_values().head(10).reset_index()
        fig7 = px.bar(cat_review, x="review_score", y="category_english", orientation="h",
                       title="10 Lowest-Rated Categories (avg review score)",
                       labels={"review_score": "Avg Review Score", "category_english": ""},
                       color_discrete_sequence=["#F94144"])
        st.plotly_chart(fig7, use_container_width=True)

# ============================================================
elif page == "Prediction":
    st.markdown('<div class="hero-banner"><h1>🔮 Will This Order Get a Bad Review?</h1><p>Random Forest classifier — trained on delivery + price features</p></div>', unsafe_allow_html=True)

    m = review_model["model"]
    le_cat = review_model["le_cat"]
    le_state = review_model["le_state"]

    col1, col2 = st.columns(2)
    with col1:
        price = st.number_input("💵 Product price (R$)", 10.0, 5000.0, 150.0)
        freight = st.number_input("📦 Freight cost (R$)", 0.0, 500.0, 20.0)
        installments = st.slider("💳 Payment installments", 1, 12, 1)
    with col2:
        delivery_days = st.slider("🚚 Actual delivery days", 1, 60, 12)
        delay = st.slider("⏱️ Delivery delay vs estimate (negative = early)", -30, 30, -10)
        st.markdown(status_chip(delay), unsafe_allow_html=True)
        category = st.selectbox("🏷️ Category", sorted(le_cat.classes_))
        state = st.selectbox("🗺️ Customer state", sorted(le_state.classes_))

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([{
            "price": price,
            "freight_value": freight,
            "total_payment_value": price + freight,
            "payment_installments_max": installments,
            "delivery_delay_days": delay,
            "delivery_days": delivery_days,
            "category_enc": le_cat.transform([category])[0],
            "state_enc": le_state.transform([state])[0],
        }])[review_model["features"]]

        prob = m.predict_proba(row)[0][1]
        color = "orange" if prob > 0.4 else "teal"
        kpi_card("⭐", "Probability of bad review (1-2★)", f"{prob*100:.1f}%", color)
        st.write("")
        if prob > 0.4:
            st.warning("High risk — mostly driven by delivery time in this model.")
        else:
            st.success("Low risk.")

    st.write("")
    with st.expander("🧪 See how 6 algorithms compare on this task"):
        try:
            comparison = pd.read_csv("clean_data/model_comparison.csv")
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            st.caption("Random Forest is used in this app (best F1). LightGBM has higher recall "
                       "(catches more true bad reviews) at the cost of more false alarms — a real "
                       "precision/recall trade-off, not a clear winner either way.")
        except FileNotFoundError:
            st.caption("Run compare_models.py to generate this comparison.")

# ============================================================
elif page == "Customer Segments":
    st.markdown('<div class="hero-banner"><h1>👥 Customer Segmentation</h1><p>RFM (Recency, Frequency, Monetary) + K-Means clustering</p></div>', unsafe_allow_html=True)

    seg_names = {
        rfm.groupby("segment")["monetary"].mean().idxmax(): "💎 High-Value",
    }
    seg_stats = rfm.groupby("segment").agg(
        customers=("customer_unique_id", "count"),
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
    ).round(1)
    # label remaining segments by recency (higher recency = more lapsed)
    remaining = [s for s in seg_stats.index if s not in seg_names]
    remaining_sorted = seg_stats.loc[remaining].sort_values("avg_recency")
    labels_pool = ["🙂 Regular", "😴 Lapsed", "⚠️ At-Risk"]
    for seg, lbl in zip(remaining_sorted.index, labels_pool):
        seg_names[seg] = lbl

    seg_stats["label"] = seg_stats.index.map(seg_names)
    rfm["segment_label"] = rfm["segment"].map(seg_names)

    k1, k2, k3, k4 = st.columns(4)
    colors_cycle = ["indigo", "teal", "orange", "slate"]
    for i, (seg, row) in enumerate(seg_stats.sort_values("avg_monetary", ascending=False).iterrows()):
        with [k1, k2, k3, k4][i]:
            kpi_card("👤", row["label"], f"{int(row['customers']):,}", colors_cycle[i])

    st.write("")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.dataframe(seg_stats.set_index("label"))
    with c2:
        pie_data = seg_stats.reset_index()
        fig_pie = px.pie(pie_data, names="label", values="customers", hole=0.45, title="Segment Size",
                          color_discrete_sequence=["#2E3192", "#00B8A9", "#FF7A45", "#4A5568"])
        st.plotly_chart(fig_pie, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    palette = {"💎 High-Value": "#2E3192", "🙂 Regular": "#00B8A9", "😴 Lapsed": "#4A5568", "⚠️ At-Risk": "#FF7A45"}
    for lbl, group in rfm.groupby("segment_label"):
        ax.scatter(group["recency"], group["monetary"], alpha=0.35, label=lbl, color=palette.get(lbl, "#888"))
    ax.set_xlabel("Recency (days since last order)")
    ax.set_ylabel("Monetary value (R$)")
    ax.set_title("Customer Segments")
    ax.legend()
    st.pyplot(fig)

# ============================================================
elif page == "Advanced ML":
    st.markdown('<div class="hero-banner"><h1>🧪 Advanced ML Models</h1><p>Sentiment analysis, price prediction, demand forecasting, anomaly detection, recommendations</p></div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["💭 Sentiment", "💵 Price", "📈 Demand", "🚨 Anomaly", "🛒 Recommend"])

    with tab1:
        st.subheader("Sentiment Analysis on Review Text")
        st.caption("TF-IDF + Logistic Regression, trained on real Portuguese review comments (F1 = 0.876)")
        text = st.text_area("Enter a review (Portuguese works best — model was trained on Brazilian reviews)",
                              "Produto excelente, chegou antes do prazo, recomendo!")
        if st.button("Analyze Sentiment"):
            tfidf, model = adv["sentiment"]["tfidf"], adv["sentiment"]["model"]
            vec = tfidf.transform([text])
            prob = model.predict_proba(vec)[0][1]
            if prob > 0.5:
                st.markdown(f'<span class="chip chip-late">NEGATIVE ({prob*100:.0f}%)</span>', unsafe_allow_html=True)
            else:
                st.markdown(f'<span class="chip chip-early">POSITIVE ({(1-prob)*100:.0f}%)</span>', unsafe_allow_html=True)

    with tab2:
        st.subheader("Product Price Prediction")
        st.caption(f"Random Forest Regressor — R² = 0.454 (moderate; only weight/freight/category available as features)")
        le_cat_price = adv["price"]["le_cat"]
        c1, c2, c3 = st.columns(3)
        with c1: weight = st.number_input("Product weight (g)", 10, 40000, 1000)
        with c2: freight_p = st.number_input("Estimated freight (R$)", 0.0, 300.0, 20.0)
        with c3: cat_p = st.selectbox("Category", sorted(le_cat_price.classes_), key="price_cat")
        if st.button("Predict Price"):
            row = pd.DataFrame([{"product_weight_g": weight, "freight_value": freight_p,
                                   "category_enc": le_cat_price.transform([cat_p])[0]}])[adv["price"]["features"]]
            pred_price = adv["price"]["model"].predict(row)[0]
            kpi_card("💵", "Predicted Price", f"R$ {pred_price:.2f}", "indigo")

    with tab3:
        st.subheader("Demand Forecasting by Category")
        st.caption("Random Forest on monthly order counts — small sample size (~19 months), so treat as directional")
        demand_df = pd.DataFrame([
            {"category": cat, "actual_last_2mo": r["actual"], "predicted": r["predicted"], "MAE": r["mae"]}
            for cat, r in adv["demand"].items()
        ])
        st.dataframe(demand_df, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Anomaly Detection (Fraud-Detection Proxy)")
        st.info("Olist has no labeled fraud data, so this is genuine anomaly detection (Isolation Forest) flagging statistically unusual orders — not a verified fraud classifier.")
        c1, c2, c3 = st.columns(3)
        with c1:
            price_a = st.number_input("Price (R$)", 0.0, 10000.0, 150.0, key="anom_price")
            freight_a = st.number_input("Freight (R$)", 0.0, 500.0, 20.0, key="anom_freight")
        with c2:
            total_a = st.number_input("Total payment (R$)", 0.0, 10000.0, 170.0, key="anom_total")
            inst_a = st.slider("Installments", 1, 24, 1, key="anom_inst")
        with c3:
            delv_a = st.slider("Delivery days", 1, 200, 12, key="anom_delv")
        if st.button("Check for Anomaly"):
            row = pd.DataFrame([{"price": price_a, "freight_value": freight_a, "total_payment_value": total_a,
                                   "payment_installments_max": inst_a, "delivery_days": delv_a}])[adv["anomaly"]["features"]]
            row_scaled = adv["anomaly"]["scaler"].transform(row)
            result = adv["anomaly"]["model"].predict(row_scaled)[0]
            if result == -1:
                st.markdown('<span class="chip chip-late">FLAGGED AS UNUSUAL</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="chip chip-early">NORMAL</span>', unsafe_allow_html=True)

    with tab5:
        st.subheader("Product Recommendations")
        st.caption("Only ~3% of customers repeat-purchase, so classic collaborative filtering has little signal — using co-purchase pairs + segment popularity instead")
        st.markdown("**Frequently bought together (category pairs):**")
        pairs_df = pd.DataFrame(adv["recommender"]["top_pairs"], columns=["pair", "orders"])
        pairs_df["category_1"] = pairs_df["pair"].apply(lambda x: x[0])
        pairs_df["category_2"] = pairs_df["pair"].apply(lambda x: x[1])
        st.dataframe(pairs_df[["category_1", "category_2", "orders"]], use_container_width=True, hide_index=True)

        st.markdown("**Top categories by customer segment:**")
        seg_names_map = {0: "🙂 Regular / 💎 High-Value", 1: "🙂 Regular / 💎 High-Value", 2: "💎 High-Value", 3: "🙂 Regular"}
        for seg, cats in adv["recommender"]["seg_top_categories"].items():
            st.write(f"**Segment {seg}:** {', '.join(cats)}")

# ============================================================
elif page == "Inventory":
    st.markdown('<div class="hero-banner"><h1>📥 Inventory Signal</h1><p>Restock / deprioritize recommendations — Olist has no live stock data, so this is demand-trend based, not literal unit counts</p></div>', unsafe_allow_html=True)

    try:
        growth = pd.read_csv("clean_data/category_growth.csv")
        st.caption("Comparing the last 2 months of order volume vs the 2 months before that. "
                   "Only categories with at least 15 orders in the prior period are shown, to avoid "
                   "small-sample noise (a category with 2 orders jumping to 4 looks like '100% growth' but means nothing).")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**📈 Restock candidates (fastest growing)**")
            top_growth = growth.sort_values("growth_pct", ascending=False).head(8)
            fig = px.bar(top_growth, x="growth_pct", y="category_english", orientation="h",
                          color_discrete_sequence=["#00B8A9"], labels={"growth_pct": "Growth %", "category_english": ""})
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**📉 Deprioritize candidates (fastest declining)**")
            top_decline = growth.sort_values("growth_pct").head(8)
            fig2 = px.bar(top_decline, x="growth_pct", y="category_english", orientation="h",
                           color_discrete_sequence=["#F94144"], labels={"growth_pct": "Growth %", "category_english": ""})
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("**Detailed demand forecast (top 5 categories by revenue)**")
        demand_df = pd.DataFrame([
            {"category": cat, "actual_last_2mo": r["actual"], "predicted_next": r["predicted"], "MAE": r["mae"]}
            for cat, r in adv["demand"].items()
        ])
        st.dataframe(demand_df, use_container_width=True, hide_index=True)
    except FileNotFoundError:
        st.warning("Run the analysis scripts first to generate category_growth.csv")

# ============================================================
elif page == "Upload Dataset":
    st.markdown('<div class="hero-banner"><h1>📤 Upload Your Own Dataset</h1><p>Quick profiling of any CSV you drop in — not tied to the Olist schema</p></div>', unsafe_allow_html=True)

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        try:
            user_df = pd.read_csv(uploaded)
            st.success(f"Loaded {user_df.shape[0]:,} rows × {user_df.shape[1]} columns")

            k1, k2, k3 = st.columns(3)
            with k1: kpi_card("📄", "Rows", f"{user_df.shape[0]:,}", "indigo")
            with k2: kpi_card("📋", "Columns", f"{user_df.shape[1]}", "teal")
            with k3: kpi_card("⚠️", "Missing Values", f"{user_df.isnull().sum().sum():,}", "orange")

            st.markdown("**Preview**")
            st.dataframe(user_df.head(20), use_container_width=True)

            st.markdown("**Column types & missing values**")
            info_df = pd.DataFrame({
                "column": user_df.columns,
                "dtype": user_df.dtypes.astype(str).values,
                "missing": user_df.isnull().sum().values,
                "missing_pct": (user_df.isnull().mean() * 100).round(1).values,
            })
            st.dataframe(info_df, use_container_width=True, hide_index=True)

            numeric_cols = user_df.select_dtypes(include="number").columns.tolist()
            if numeric_cols:
                st.markdown("**Numeric column summary**")
                st.dataframe(user_df[numeric_cols].describe().round(2), use_container_width=True)
        except Exception as e:
            st.error(f"Couldn't read that file: {e}")
    else:
        st.info("Upload a CSV to see a quick profile — shape, dtypes, missing values, and summary stats.")

# ============================================================
elif page == "Reports":
    st.markdown('<div class="hero-banner"><h1>📄 Reports</h1><p>Download a PDF summary of the key findings</p></div>', unsafe_allow_html=True)

    st.markdown("""
    This generates a short PDF covering:
    - Revenue trend and the recent 10.6% dip
    - Top/bottom categories and states
    - Review score drivers (delivery delay link)
    - Customer segments
    - Model performance summary across all ML models built
    """)

    if st.button("Generate PDF Report", type="primary"):
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Retail Business Intelligence - Summary Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, "Source: Olist Brazilian E-Commerce Dataset (2016-2018)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

        sections = [
            ("Key Metrics", [
                f"Total Orders: {order_level.shape[0]:,}",
                f"Total Revenue: R$ {delivered['total_payment_value'].sum():,.0f}",
                f"Average Order Value: R$ {delivered.drop_duplicates('order_id')['total_payment_value'].mean():.2f}",
                f"Average Review Score: {order_level['review_score'].mean():.2f}/5",
            ]),
            ("Key Findings", [
                "Revenue in Jun-Aug 2018 was down 10.6% vs Mar-May 2018.",
                "Bad-review orders take ~20 delivery days on average vs ~11 for good reviews.",
                "Sao Paulo (SP) alone generates more revenue than the next 4 states combined.",
                "Cancellation rate is 0.47% - a healthy operation.",
            ]),
            ("ML Model Summary", [
                "Bad Review Classifier: Random Forest, F1 = 0.477 (best of 6 algorithms compared)",
                "Sentiment Analysis (review text): Logistic Regression + TF-IDF, F1 = 0.876",
                "Price Prediction: Random Forest Regressor, R2 = 0.454",
                "Customer Segmentation: K-Means (4 segments) on RFM features",
                "Demand Forecasting: Random Forest per category (small sample caveat, ~19 months data)",
                "Anomaly Detection: Isolation Forest, flags ~2% of orders (fraud-detection proxy - no labeled fraud data exists)",
            ]),
        ]
        for title, lines in sections:
            pdf.set_x(10)
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_font("Helvetica", "", 10)
            for line in lines:
                pdf.set_x(10)
                pdf.multi_cell(0, 6, f"- {line}")
            pdf.ln(2)

        pdf_bytes = bytes(pdf.output())
        st.download_button("Download PDF", data=pdf_bytes, file_name="retail_bi_report.pdf", mime="application/pdf")
        st.success("Report generated.")

# ============================================================
elif page == "AI Chat":
    st.markdown('<div class="hero-banner"><h1>💬 AI Business Advisor</h1><p>Ask about sales, reviews, categories, states, or cancellations</p></div>', unsafe_allow_html=True)

    has_key = "GEMINI_API_KEY" in os.environ
    if not has_key:
        st.info("No GEMINI_API_KEY set — using local fallback answers (still grounded in real data, just template-based instead of LLM-phrased).")

    q = st.text_input("Ask a question", "Why did sales decrease recently?")
    if st.button("Ask", type="primary"):
        routed = advisor.route_question(q)
        if routed["data"] is None:
            st.error("Couldn't match that to a known topic yet. Try asking about sales, reviews, categories, states, or cancellations.")
        else:
            if has_key:
                prompt = advisor.build_prompt(q, routed)
                answer = advisor.call_gemini(prompt)
            else:
                answer = advisor.fallback_answer(routed)
            st.markdown(f'<div class="insight-box">🤖 {answer}</div>', unsafe_allow_html=True)
            with st.expander("See the real numbers behind this answer"):
                st.json(routed["data"])
