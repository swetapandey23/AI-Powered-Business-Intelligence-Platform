"""
AI Business Advisor
--------------------
Flow: User question -> route to the right stats_engine function(s) ->
get REAL numbers -> build a prompt containing those numbers -> ask the
LLM to phrase it as a clear business answer -> return to user.

The routing here is simple keyword matching, which is the right scope
for a portfolio project with ~5 known question types. A production
system with dozens of open-ended questions would use an LLM function-
calling / agent framework (e.g. LangChain) to pick which stats function
to call - same idea, more automated. Worth mentioning in your
documentation as "future scope."

SETUP TO ACTUALLY RUN THIS (you do this part):
  1. pip install google-generativeai
  2. Get a free API key from https://aistudio.google.com/app/apikey
  3. Set it as an environment variable: GEMINI_API_KEY=your_key_here
  4. Run this file
"""

import os
import stats_engine as se

# ---- 1. Question routing (keyword-based) ----
def route_question(question: str) -> dict:
    q = question.lower()

    if any(w in q for w in ["sales", "revenue", "decrease", "decline", "drop", "growth", "trend"]):
        return {"topic": "revenue_trend", "data": se.revenue_trend()}

    elif any(w in q for w in ["category", "product", "stock", "which product"]):
        return {"topic": "category_performance", "data": se.category_performance()}

    elif any(w in q for w in ["state", "city", "region", "location"]):
        return {"topic": "state_performance", "data": se.state_performance()}

    elif any(w in q for w in ["review", "rating", "satisfaction", "complaint", "unhappy"]):
        return {"topic": "review_drivers", "data": se.review_score_drivers()}

    elif any(w in q for w in ["cancel", "cancellation"]):
        return {"topic": "cancellation_rate", "data": se.cancellation_rate()}

    elif any(w in q for w in ["segment", "customer type", "loyal", "churn"]):
        return {"topic": "customer_segments", "data": se.customer_segments()}

    else:
        return {"topic": "unknown", "data": None}


# ---- 2. Prompt construction ----
def build_prompt(question: str, routed: dict) -> str:
    if routed["data"] is None:
        return None

    return f"""You are a retail business analyst. Answer the user's question using
ONLY the real data provided below. Be specific with numbers, keep the answer
to 2-4 sentences, and write in plain business language (no jargon, no code).

User question: "{question}"

Real data (topic: {routed['topic']}):
{routed['data']}

Answer:"""


# ---- 3. Call the LLM (Gemini) ----
def call_gemini(prompt: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    return response.text


# ---- 4. Local fallback (no API key needed) - so you can test the LOGIC right now ----
def fallback_answer(routed: dict) -> str:
    """A simple template-based answer, used only when no API key is set.
    This proves the grounding logic works even before you wire up Gemini."""
    topic, data = routed["topic"], routed["data"]

    if topic == "revenue_trend":
        direction = "dropped" if data["pct_change"] < 0 else "grew"
        return (f"Revenue {direction} by {abs(data['pct_change'])}% in "
                f"{data['recent_months'][0]} to {data['recent_months'][-1]} "
                f"(avg R${data['recent_avg_revenue']:,.0f}/month) compared to "
                f"{data['prior_months'][0]} to {data['prior_months'][-1]} "
                f"(avg R${data['prior_avg_revenue']:,.0f}/month).")

    elif topic == "review_drivers":
        return (f"{data['bad_review_pct']}% of orders get a bad review (1-2 stars). "
                f"Bad-review orders take {data['avg_delivery_days_bad_reviews']} days to "
                f"deliver on average, vs only {data['avg_delivery_days_good_reviews']} days "
                f"for good reviews (4-5 stars) — delivery speed is the single biggest "
                f"driver of customer dissatisfaction.")

    elif topic == "category_performance":
        top = list(data["top_categories"].items())[0]
        bottom = list(data["bottom_categories"].items())[0]
        return (f"'{top[0]}' is the top revenue category at R${top[1]:,.0f}, while "
                f"'{bottom[0]}' generates only R${bottom[1]:,.0f} — a candidate to "
                f"deprioritize in next month's stocking.")

    elif topic == "cancellation_rate":
        return f"The overall order cancellation rate is {data['cancellation_rate_pct']}%, which is healthy."

    else:
        return "(fallback template not implemented for this topic yet)"


# ---- Demo ----
if __name__ == "__main__":
    questions = [
        "Why did sales decrease recently?",
        "Why are customers leaving bad reviews?",
        "What products should we stock next month?",
    ]

    use_real_llm = "GEMINI_API_KEY" in os.environ

    for q in questions:
        routed = route_question(q)
        print(f"\nQ: {q}")
        print(f"   [routed to: {routed['topic']}]")
        if routed["data"] is None:
            print("   -> Could not route this question to a known topic.")
            continue
        if use_real_llm:
            prompt = build_prompt(q, routed)
            print("   A (Gemini):", call_gemini(prompt))
        else:
            print("   A (local fallback, no API key set):", fallback_answer(routed))
