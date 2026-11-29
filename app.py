import re
import time

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Customer Support Ticket Classifier", page_icon="🎫", layout="wide")

DATASET_NAME = "cngchis/Support-Ticket-Router-12K-Cleaned"
STOP_WORDS = set(ENGLISH_STOP_WORDS)


# ---------- Text cleaning (same 3 steps as the notebook, Step 3) ----------
def clean_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", str(text))      # keep only letters and spaces
    text = text.lower()                                # lowercase
    return " ".join(w for w in text.split() if w not in STOP_WORDS)   # remove stopwords


def make_algorithms():
    return {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Linear SVM": LinearSVC(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }


# ---------- Load the FULL dataset, clean it, split it, train all six models ----------
@st.cache_resource(show_spinner="Loading the dataset and training six models (first run only)...")
def build_system():
    dataset = load_dataset(DATASET_NAME)
    data = pd.concat([dataset[s].to_pandas() for s in dataset.keys()], ignore_index=True)
    data = data[["text", "label"]].rename(columns={"text": "Ticket", "label": "Category"})
    rows_raw = len(data)

    data = data.dropna(subset=["Ticket", "Category"])
    data["Ticket"] = data["Ticket"].astype(str).str.strip()
    data["Category"] = data["Category"].astype(str).str.strip().str.lower()
    data = data[data["Ticket"] != ""].drop_duplicates(subset=["Ticket"]).reset_index(drop=True)
    data["Original"] = data["Ticket"]
    data["Ticket"] = data["Ticket"].apply(clean_text)
    data = data[data["Ticket"].str.strip() != ""].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        data["Ticket"], data["Category"], test_size=0.2, random_state=42, stratify=data["Category"])

    vectorizer = TfidfVectorizer(max_features=2000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models, predictions, rows = {}, {}, []
    for name, model in make_algorithms().items():
        start = time.time()
        model.fit(X_train_tfidf, y_train)
        train_time = time.time() - start
        y_pred = model.predict(X_test_tfidf)
        models[name], predictions[name] = model, y_pred
        rows.append({
            "Algorithm": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
            "Recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, average="macro", zero_division=0),
            "Training Time (s)": train_time,
        })
    results = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    results.index = results.index + 1
    results.index.name = "Rank"

    return {
        "vectorizer": vectorizer, "models": models, "predictions": predictions,
        "results": results, "y_test": y_test.reset_index(drop=True),
        "labels": sorted(data["Category"].unique()),
        "rows_raw": rows_raw, "rows_clean": len(data),
        "n_train": len(X_train), "n_test": len(X_test),
        "counts": data["Category"].value_counts(),
        "sample": data[["Original", "Category"]].rename(columns={"Original": "Ticket"}).head(10),
    }


def predict_ticket(system, algorithm, ticket):
    vector = system["vectorizer"].transform([clean_text(ticket)])
    return system["models"][algorithm].predict(vector)[0]


st.title("🎫 Customer Support Ticket Classification")
st.write("Feature extraction (**TF-IDF**) + six machine-learning algorithms, trained and compared on the full support-ticket dataset.")

try:
    system = build_system()
except Exception as error:
    st.error(f"Could not load the dataset or train the models: {error}")
    st.stop()

best_algorithm = system["results"].iloc[0]["Algorithm"]
algorithm_names = list(system["models"].keys())

tab_classify, tab_compare, tab_data, tab_about = st.tabs(
    ["Classify a ticket", "Compare algorithms", "Dataset", "About"])

with tab_classify:
    st.subheader("Classify a customer-support ticket")
    ticket = st.text_area("Customer message", height=130,
                          placeholder="Example: I was charged twice for my monthly subscription.")
    default_index = algorithm_names.index(best_algorithm)
    chosen = st.selectbox("Choose an algorithm", algorithm_names, index=default_index,
                          help="The best algorithm (highest F1-Score) is selected by default.")
    if st.button("Classify ticket", type="primary"):
        if not ticket.strip():
            st.error("Please enter a customer message.")
        elif not clean_text(ticket).strip():
            st.error("The message has no usable words after cleaning. Please write a longer message.")
        else:
            st.success(f"Predicted category: **{predict_ticket(system, chosen, ticket.strip())}**")
            st.caption(f"Cleaned text used by the model: {clean_text(ticket)}")

    st.divider()
    st.subheader("Compare all six algorithms on the same ticket")
    if st.button("Run six-algorithm comparison"):
        if not clean_text(ticket).strip():
            st.error("Please enter a customer message first.")
        else:
            rows = [{"Algorithm": n, "Prediction": predict_ticket(system, n, ticket.strip())}
                    for n in algorithm_names]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with tab_compare:
    st.subheader("Evaluation on the held-out test tickets")
    st.write(f"Trained on **{system['n_train']:,}** tickets and tested on **{system['n_test']:,}** tickets "
             f"(80% / 20% stratified split). Every algorithm uses the same test set.")
    results = system["results"]
    st.dataframe(results.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-Score"]}
                                      | {"Training Time (s)": "{:.2f}"}), width="stretch")
    plot_df = results.melt(id_vars="Algorithm", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"],
                           var_name="Metric", value_name="Score")
    fig_bar, ax_bar = plt.subplots(figsize=(11, 4.5))
    sns.barplot(data=plot_df, x="Algorithm", y="Score", hue="Metric", ax=ax_bar)
    ax_bar.set_ylim(0.9, 1.0)
    ax_bar.set_title("Comparison of algorithms on test data (y-axis starts at 0.90)")
    ax_bar.tick_params(axis="x", rotation=15)
    ax_bar.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig_bar.tight_layout()
    st.pyplot(fig_bar)
    plt.close(fig_bar)
    st.success(f"Best algorithm (highest macro F1-Score): **{best_algorithm}**")

    st.subheader("Confusion matrix")
    selected = st.selectbox("Algorithm", algorithm_names, index=default_index, key="cm_algorithm")
    cm = confusion_matrix(system["y_test"], system["predictions"][selected], labels=system["labels"])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=system["labels"], yticklabels=system["labels"], ax=ax)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("Actual category")
    ax.set_title(selected)
    st.pyplot(fig)
    plt.close(fig)
    with st.expander("Detailed classification report"):
        st.code(classification_report(system["y_test"], system["predictions"][selected], digits=4))

with tab_data:
    st.subheader("Dataset")
    st.write(f"**{system['rows_raw']:,}** rows downloaded; **{system['rows_clean']:,}** used after removing "
             f"missing values, duplicates and empty tickets.")
    st.bar_chart(system["counts"])
    st.write("First 10 tickets:")
    st.dataframe(system["sample"], width="stretch", hide_index=True)

with tab_about:
    st.markdown(f"""
**Problem:** Multi-class text classification of English customer-support tickets (unstructured text data).

**Categories:** {", ".join(f"`{c}`" for c in system["labels"])}.

**Technique:** Feature extraction with a **TF-IDF vectorizer** (2000 most frequent word uni-grams).

**Algorithms compared:** Multinomial Naive Bayes, Logistic Regression, Linear SVM, K-Nearest Neighbors,
Decision Tree and Random Forest.

**Evaluation:** 80% / 20% stratified train-test split on the full dataset; accuracy and macro precision, recall and F1-Score.

**Dataset:** [Support-Ticket-Router-12K-Cleaned](https://huggingface.co/datasets/{DATASET_NAME}) (synthetically generated, English).

**Developer:** Ameer Hamza (FA24-BSE-020), COMSATS University Islamabad, Lahore Campus.
""")
