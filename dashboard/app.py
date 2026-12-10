
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Banking Fraud Intelligence",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 AI-Powered Banking Support & Fraud Intelligence")
st.caption(
    "NLP + Sentiment Analysis + Fraud Detection + RAG"
)

# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

PROJECT_PATH = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_PATH / "models"
VECTOR_PATH = PROJECT_PATH / "vector_store"

# --------------------------------------------------
# 3. LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    intent_model = joblib.load(
        MODEL_PATH / "intent_classifier.pkl"
    )

    intent_vectorizer = joblib.load(
        MODEL_PATH / "tfidf_vectorizer.pkl"
    )

    sentiment_model = joblib.load(
        MODEL_PATH / "sentiment_classifier.pkl"
    )

    sentiment_vectorizer = joblib.load(
        MODEL_PATH / "sentiment_tfidf_vectorizer.pkl"
    )

    fraud_model = joblib.load(
        MODEL_PATH / "fraud_detection_model.pkl"
    )

    features = joblib.load(
        MODEL_PATH / "fraud_model_features.pkl"
    )

    index = faiss.read_index(
        str(VECTOR_PATH / "banking_policy.index")
    )

    chunks_df = pd.read_pickle(
        VECTOR_PATH / "banking_policy_metadata.pkl"
    )

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return (
        intent_model,
        intent_vectorizer,
        sentiment_model,
        sentiment_vectorizer,
        fraud_model,
        features,
        index,
        chunks_df,
        embedding_model
    )


try:
    (
        intent_model,
        intent_vectorizer,
        sentiment_model,
        sentiment_vectorizer,
        fraud_model,
        features,
        index,
        chunks_df,
        embedding_model
    ) = load_models()

    st.success("All AI models loaded successfully!")

except Exception as e:
    st.error(f"Unable to load project models: {e}")
    st.stop()


# --------------------------------------------------
# 4. POLICY RETRIEVAL
# --------------------------------------------------

def retrieve_policy(query, top_k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "source": chunks_df.iloc[idx]["source"],
            "text": chunks_df.iloc[idx]["text"],
            "similarity": float(score)
        })

    return results


# --------------------------------------------------
# 5. FRAUD RISK ANALYSIS
# --------------------------------------------------

def calculate_fraud_risk(transaction):

    transaction_df = pd.DataFrame([transaction])

    transaction_df = transaction_df[features]

    probability = fraud_model.predict_proba(
        transaction_df
    )[0][list(fraud_model.classes_).index(1)]

    prediction = fraud_model.predict(
        transaction_df
    )[0]

    if probability >= 0.70:
        risk = "HIGH"

    elif probability >= 0.40:
        risk = "MEDIUM"

    else:
        risk = "LOW"

    return int(prediction), float(probability), risk


# --------------------------------------------------
# 6. DASHBOARD INPUTS
# --------------------------------------------------

st.header("Customer Support Query")

customer_query = st.text_area(
    "Enter customer banking query:",
    placeholder="Example: Someone transferred money from my account without permission."
)

st.header("Transaction Details")

col1, col2, col3 = st.columns(3)

with col1:
    amount = st.number_input(
        "Transaction Amount (₹)",
        min_value=0.0,
        value=10000.0
    )

    hour = st.number_input(
        "Transaction Hour",
        min_value=0,
        max_value=23,
        value=2
    )

with col2:
    international = st.selectbox(
        "International Transaction",
        ["No", "Yes"]
    )

    velocity = st.selectbox(
        "Velocity Flag",
        ["No", "Yes"]
    )

with col3:
    geo_anomaly = st.selectbox(
        "Geographical Anomaly",
        ["No", "Yes"]
    )

    high_amount = st.selectbox(
        "High Amount Flag",
        ["No", "Yes"]
    )


# --------------------------------------------------
# 7. ANALYZE BUTTON
# --------------------------------------------------

if st.button("Analyze Banking Query", type="primary"):

    if not customer_query.strip():

        st.warning("Please enter a customer query.")

    else:

        with st.spinner("Analyzing customer query..."):

            # Intent
            intent = intent_model.predict(
                intent_vectorizer.transform(
                    [customer_query]
                )
            )[0]

            # Sentiment
            sentiment = sentiment_model.predict(
                sentiment_vectorizer.transform(
                    [customer_query]
                )
            )[0]

            # Transaction
            transaction = {
                "amount_inr": amount,
                "hour_of_day": hour,
                "is_international": 1 if international == "Yes" else 0,
                "velocity_flag": 1 if velocity == "Yes" else 0,
                "geo_anomaly_flag": 1 if geo_anomaly == "Yes" else 0,
                "high_amount_flag": 1 if high_amount == "Yes" else 0
            }

            prediction, probability, risk = (
                calculate_fraud_risk(transaction)
            )

            # Retrieve policies
            policies = retrieve_policy(
                customer_query,
                top_k=3
            )

        # --------------------------------------------------
        # 8. DISPLAY RESULTS
        # --------------------------------------------------

        st.divider()
        st.header("Analysis Results")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Intent", str(intent))
        c2.metric("Sentiment", str(sentiment))
        c3.metric("Fraud Score", f"{probability:.2%}")
        c4.metric("Risk Level", risk)

        if prediction == 1:
            st.warning(
                "The model flagged this transaction as potential fraud."
            )
        else:
            st.success(
                "The model did not flag this transaction as fraud."
            )

        st.subheader("Retrieved Banking Policies")

        if policies:

            for i, policy in enumerate(policies, start=1):

                with st.expander(
                    f"Policy {i} - {policy['source']}"
                ):

                    st.write(policy["text"])

                    st.caption(
                        f"Similarity: {policy['similarity']:.4f}"
                    )

        else:
            st.info("No relevant policy documents were found.")

        st.subheader("Customer Support Guidance")

        st.write(
            "If the customer reports an unauthorized transaction, "
            "advise them to contact their bank immediately through "
            "a verified official channel. The retrieved documents "
            "are project reference materials and must be verified "
            "before being treated as official banking procedures."
        )

        st.info(
            "This is a research prototype. Predictions are "
            "decision-support signals, not confirmed fraud findings."
        )
