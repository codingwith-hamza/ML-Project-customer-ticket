import os
import json
import re
import time

import pandas as pd
import streamlit as st
from datasets import load_dataset
from google import genai
from openai import OpenAI
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(page_title="Customer Support Ticket Classifier", page_icon="🎫", layout="wide")

CATEGORIES = ["api", "billing", "cancellation", "complaint", "technical", "upgrade"]
DATASET_NAME = "cngchis/Support-Ticket-Router-12K-Cleaned"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_MODEL = "openai/gpt-oss-120b"
OPENAI_MODEL = "gpt-4o-mini"
MODEL_NAMES = ["Google gemini-3.5-flash-lite", "Groq GPT-OSS 120B", "gpt-4o-mini"]


def get_secret(name):
    """Read a key from Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name)
        if value:
            return value
    except Exception:
        pass
    return os.getenv(name)


def make_prompt(ticket):
    return f"""You are a customer support ticket classification system.

Classify the customer message into exactly ONE category from this list:
{", ".join(CATEGORIES)}

Category meanings:
- api: API usage, authentication, integration, endpoints, or SDK questions.
- billing: charges, invoices, payments, pricing, or billing disputes.
- cancellation: requests to cancel or stop a subscription/service.
- complaint: general dissatisfaction or criticism not better classified by another category.
- technical: bugs, errors, crashes, or system malfunctions.
- upgrade: requests or questions about moving to a higher plan or adding upgraded features.

Return only a JSON object in this exact format:
{{"category": "one_category_from_the_list"}}

Customer message:
{ticket}
"""


def extract_category(response_text):
    try:
        parsed = json.loads(response_text)
        prediction = str(parsed.get("category", "")).strip().lower()
    except Exception:
        prediction = (response_text or "").strip().lower()
    prediction = prediction.replace(".", "").replace('"', "").replace("'", "")
    if prediction in CATEGORIES:
        return prediction
    for category in CATEGORIES:
        if category in prediction.split():
            return category
    for category in CATEGORIES:
        if re.search(rf"\b{re.escape(category)}\b", prediction):
            return category
    return "invalid"


@st.cache_resource
def get_gemini_client(api_key):
    return genai.Client(api_key=api_key)


@st.cache_resource
def get_groq_client(api_key):
    return OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")


@st.cache_resource
def get_openai_client(api_key):
    return OpenAI(api_key=api_key)


def predict_gemini(client, ticket):
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=make_prompt(ticket),
        config={"temperature": 0, "response_mime_type": "application/json"},
    )
    return extract_category(response.text or "")


def predict_groq(client, ticket):
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": make_prompt(ticket)}],
        temperature=0,
    )
    return extract_category(response.choices[0].message.content or "")


def predict_openai(client, ticket):
    response = client.responses.create(model=OPENAI_MODEL, input=make_prompt(ticket))
    return extract_category(response.output_text or "")


def predict_one(model_name, ticket, clients):
    if model_name == "Google gemini-3.5-flash-lite":
        if clients["gemini"] is None:
            raise ValueError("GEMINI_API_KEY is missing.")
        return predict_gemini(clients["gemini"], ticket)
    if model_name == "Groq GPT-OSS 120B":
        if clients["groq"] is None:
            raise ValueError("GROQ_API_KEY is missing.")
        return predict_groq(clients["groq"], ticket)
    if model_name == "gpt-4o-mini":
        if clients["openai"] is None:
            raise ValueError("OPENAI_API_KEY is missing.")
        return predict_openai(clients["openai"], ticket)
    raise ValueError("Unknown model selected.")


@st.cache_data(show_spinner="Loading the customer-support dataset...")
def load_test_sample(sample_size=30):
    dataset = load_dataset(DATASET_NAME)
    data = dataset["train"].to_pandas()
    required_columns = {"text", "label"}
    if not required_columns.issubset(data.columns):
        raise ValueError(f"Expected columns {required_columns}, found {list(data.columns)}")
    data = data[["text", "label"]].dropna().copy()
    data["text"] = data["text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data = data[data["text"] != ""].drop_duplicates(subset=["text"]).reset_index(drop=True)
    _, test_data = train_test_split(data, test_size=0.2, random_state=42, stratify=data["label"])
    if len(test_data) > sample_size:
        test_data, _ = train_test_split(test_data, train_size=sample_size, random_state=42, stratify=test_data["label"])
    return test_data.reset_index(drop=True)


st.title("🎫 Customer Support Ticket Classification")
st.write("Compare three pretrained LLMs from Google, Groq and OpenAI on the same customer-support tickets.")

with st.sidebar:
    st.header("API configuration")
    st.caption("Add the three keys in Streamlit Secrets. Never commit API keys to GitHub.")
    gemini_key = get_secret("GEMINI_API_KEY")
    groq_key = get_secret("GROQ_API_KEY") or get_secret("XAI_API_KEY")
    openai_key = get_secret("OPENAI_API_KEY")
    for label, key in [("Gemini", gemini_key), ("Groq", groq_key), ("OpenAI", openai_key)]:
        if key:
            st.success(f"{label} key found")
        else:
            st.warning(f"{label} key missing")

clients = {
    "gemini": get_gemini_client(gemini_key) if gemini_key else None,
    "groq": get_groq_client(groq_key) if groq_key else None,
    "openai": get_openai_client(openai_key) if openai_key else None,
}

tab_classify, tab_evaluate, tab_about = st.tabs(["Classify a ticket", "Compare model performance", "About"])

with tab_classify:
    st.subheader("Classify a customer-support ticket")
    ticket = st.text_area("Customer message", placeholder="Example: I was charged twice for my monthly subscription.", height=130)
    selected_model = st.selectbox("Choose an LLM", MODEL_NAMES)
    if st.button("Classify ticket", type="primary"):
        if not ticket.strip():
            st.error("Please enter a customer message.")
        else:
            try:
                with st.spinner(f"{selected_model} is classifying the ticket..."):
                    prediction = predict_one(selected_model, ticket.strip(), clients)
                st.success(f"Predicted category: **{prediction}**")
            except Exception as error:
                st.error(f"Prediction failed: {error}")

    st.divider()
    st.subheader("Compare all three models on the same ticket")
    if st.button("Run three-model comparison"):
        if not ticket.strip():
            st.error("Please enter a customer message first.")
        else:
            rows = []
            progress = st.progress(0)
            for index, model_name in enumerate(MODEL_NAMES):
                try:
                    prediction = predict_one(model_name, ticket.strip(), clients)
                    rows.append({"Provider / Model": model_name, "Prediction": prediction})
                except Exception as error:
                    rows.append({"Provider / Model": model_name, "Prediction": f"Error: {error}"})
                progress.progress((index + 1) / len(MODEL_NAMES))
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab_evaluate:
    st.subheader("Evaluate on labelled test tickets")
    st.write("Each model receives the exact same held-out ticket sample. API calls may incur charges.")
    sample_size = st.slider("Number of test tickets", 10, 60, 20, step=10)
    if st.button("Evaluate all three models", type="primary"):
        try:
            evaluation_data = load_test_sample(sample_size)
            st.write(f"Evaluating {len(evaluation_data)} tickets across three models ({len(evaluation_data) * 3} total model calls).")
            metric_rows = []
            progress = st.progress(0)
            status = st.empty()
            total = len(MODEL_NAMES) * len(evaluation_data)
            completed = 0
            for model_name in MODEL_NAMES:
                predictions = []
                status.write(f"Evaluating {model_name}...")
                for message in evaluation_data["text"]:
                    try:
                        prediction = predict_one(model_name, message, clients)
                    except Exception as error:
                        prediction = "api_error"
                        st.warning(f"{model_name} request failed: {error}")
                    predictions.append(prediction)
                    completed += 1
                    progress.progress(completed / total)
                    time.sleep(0.3)
                valid = [(actual, pred) for actual, pred in zip(evaluation_data["label"], predictions) if pred in CATEGORIES]
                if valid:
                    actual, predicted = zip(*valid)
                    metric_rows.append({
                        "Model": model_name,
                        "Valid predictions": len(valid),
                        "Accuracy": accuracy_score(actual, predicted),
                        "Macro precision": precision_score(actual, predicted, labels=CATEGORIES, average="macro", zero_division=0),
                        "Macro recall": recall_score(actual, predicted, labels=CATEGORIES, average="macro", zero_division=0),
                        "Macro F1": f1_score(actual, predicted, labels=CATEGORIES, average="macro", zero_division=0),
                    })
                else:
                    metric_rows.append({"Model": model_name, "Valid predictions": 0, "Accuracy": 0, "Macro precision": 0, "Macro recall": 0, "Macro F1": 0})
            status.success("Evaluation complete.")
            comparison = pd.DataFrame(metric_rows).sort_values("Macro F1", ascending=False)
            st.dataframe(comparison.style.format({"Accuracy": "{:.3f}", "Macro precision": "{:.3f}", "Macro recall": "{:.3f}", "Macro F1": "{:.3f}"}), use_container_width=True)
            st.bar_chart(comparison.set_index("Model")[["Accuracy", "Macro precision", "Macro recall", "Macro F1"]])
            st.success(f"Highest macro F1-score: {comparison.iloc[0]['Model']}")
            st.caption("API errors and invalid category outputs are excluded. Compare the valid-prediction counts as well as the scores.")
        except Exception as error:
            st.error(f"Evaluation failed: {error}")

with tab_about:
    st.markdown("""
    **Problem:** Multi-class classification of English customer-support tickets.

    **Labels:** `api`, `billing`, `cancellation`, `complaint`, `technical`, `upgrade`.

    **Models compared:**
    - Google gemini-3.5-flash-lite (`gemini-3.5-flash-lite`)
    - Groq GPT-OSS 120B (`openai/gpt-oss-120b`)
    - OpenAI GPT-4o mini (`gpt-4o-mini`)

    **Evaluation:** Accuracy, macro precision, macro recall and macro F1-score.

    **Dataset:** [Support-Ticket-Router-12K-Cleaned](https://huggingface.co/datasets/cngchis/Support-Ticket-Router-12K-Cleaned)

    The dataset is synthetically generated. This application uses pretrained models through APIs; it does not fine-tune them.
    """)
