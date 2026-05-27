"""
Sentiment Analysis NLP Dashboard
Powered by a FastText (.bin) supervised model.

Features:
  - Single text analysis with confidence scores
  - Bulk CSV upload (user picks the text column)
  - Word cloud generation
  - Sentiment distribution charts
  - Downloadable results

Run locally:
    streamlit run app.py
"""

import os
import re
import io

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import fasttext
from wordcloud import WordCloud, STOPWORDS

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
MODEL_PATH = "fasttext_improved_final_1.bin"

# Maps the raw FastText labels to clean, display-friendly names.
# Your model's labels: __label__negative, __label__positive, __label__general
LABEL_MAP = {
    "__label__positive": "Positive",
    "__label__negative": "Negative",
    "__label__general":  "General",
}

# A colour for each clean label – used in charts and result badges.
COLOR_MAP = {
    "Positive": "#16a34a",   # green
    "Negative": "#dc2626",   # red
    "General":  "#d97706",   # amber
}

EMOJI_MAP = {
    "Positive": "😊",
    "Negative": "😞",
    "General":  "😐",
}

st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="💬",
    layout="wide",
)

# --------------------------------------------------------------------------
# STYLING  (light custom CSS to lift the default Streamlit look)
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main { background-color: #f8fafc; }
        h1, h2, h3 { font-family: 'Segoe UI', sans-serif; }
        .stMetric { background:#ffffff; border:1px solid #e2e8f0;
                    border-radius:12px; padding:14px; }
        div[data-testid="stMetricValue"] { font-size: 26px; }
        .result-badge {
            display:inline-block; padding:10px 22px; border-radius:30px;
            color:#fff; font-size:22px; font-weight:700; margin-top:8px;
        }
        .footer { color:#94a3b8; font-size:13px; text-align:center;
                  margin-top:40px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# MODEL LOADING  (cached so it only loads once, not on every interaction)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading FastText model… (this can take a moment)")
def load_model(path: str):
    if not os.path.exists(path):
        return None
    return fasttext.load_model(path)


def clean_text(text: str) -> str:
    """FastText predicts on a single line, so strip newlines and tidy up."""
    text = str(text).replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def predict(model, text: str):
    """Return (clean_label, confidence_float) for one piece of text."""
    cleaned = clean_text(text)
    if not cleaned:
        return "General", 0.0
    labels, probs = model.predict(cleaned, k=1)
    raw_label = labels[0]
    clean_label = LABEL_MAP.get(raw_label, raw_label.replace("__label__", "").title())
    return clean_label, float(probs[0])


def predict_all_scores(model, text: str):
    """Return a dict of {clean_label: probability} for ALL classes."""
    cleaned = clean_text(text)
    if not cleaned:
        return {}
    labels, probs = model.predict(cleaned, k=len(LABEL_MAP))
    scores = {}
    for raw_label, prob in zip(labels, probs):
        clean_label = LABEL_MAP.get(raw_label, raw_label.replace("__label__", "").title())
        scores[clean_label] = float(prob)
    return scores


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ About")
    st.write(
        "A sentiment analysis dashboard powered by a fine-tuned **FastText** "
        "classifier. It labels text as **Positive**, **Negative**, or **General**."
    )
    st.divider()
    st.caption("Model file:")
    st.code(MODEL_PATH, language=None)
    st.divider()
    st.caption("Built with Streamlit · FastText · scikit-learn")


# --------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------
st.title("💬 Sentiment Analysis NLP Dashboard")
st.write(
    "Analyze the sentiment of any text — one sentence at a time, or thousands "
    "of rows at once via CSV upload."
)

model = load_model(MODEL_PATH)

if model is None:
    st.error(
        f"❌ Model file **{MODEL_PATH}** not found.\n\n"
        f"Place the `.bin` file in the same folder as `app.py` and refresh."
    )
    st.stop()

# --------------------------------------------------------------------------
# TABS
# --------------------------------------------------------------------------
tab_single, tab_bulk = st.tabs(["🔍  Single Text Analysis", "📂  Bulk CSV Analysis"])


# ==========================================================================
# TAB 1 — SINGLE TEXT
# ==========================================================================
with tab_single:
    st.subheader("Analyze a single piece of text")

    user_text = st.text_area(
        "Enter your text below:",
        height=150,
        placeholder="e.g. The product quality is amazing and delivery was fast!",
    )

    if st.button("Analyze Sentiment", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            label, confidence = predict(model, user_text)
            all_scores = predict_all_scores(model, user_text)
            color = COLOR_MAP.get(label, "#475569")
            emoji = EMOJI_MAP.get(label, "")

            st.markdown(
                f'<div class="result-badge" style="background:{color}">'
                f"{emoji}&nbsp; {label}</div>",
                unsafe_allow_html=True,
            )
            st.metric("Confidence", f"{confidence * 100:.1f}%")

            # Show the probability for every class as a bar chart.
            st.write("**Score breakdown across all classes:**")
            score_df = (
                pd.DataFrame(
                    {"Sentiment": list(all_scores.keys()),
                     "Probability": list(all_scores.values())}
                )
                .set_index("Sentiment")
                .sort_values("Probability", ascending=False)
            )
            st.bar_chart(score_df, color="#6366f1")


# ==========================================================================
# TAB 2 — BULK CSV
# ==========================================================================
with tab_bulk:
    st.subheader("Analyze a whole CSV file")
    st.write(
        "Upload a CSV, choose which column holds the text, and the dashboard "
        "will label every row."
    )

    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded is not None:
        # Try to read the CSV; handle the common encoding problem gracefully.
        try:
            df = pd.read_csv(uploaded)
        except UnicodeDecodeError:
            uploaded.seek(0)
            df = pd.read_csv(uploaded, encoding="latin-1")
        except Exception as e:
            st.error(f"Could not read the CSV: {e}")
            st.stop()

        if df.empty:
            st.warning("The uploaded CSV is empty.")
            st.stop()

        st.success(f"Loaded **{len(df)}** rows and **{len(df.columns)}** columns.")
        st.write("Preview:")
        st.dataframe(df.head(), use_container_width=True)

        # USER PICKS THE TEXT COLUMN — works with any CSV layout.
        text_column = st.selectbox(
            "Which column contains the text to analyze?",
            options=list(df.columns),
        )

        if st.button("Analyze All Rows", type="primary"):
            progress = st.progress(0.0, text="Analyzing…")
            labels, confidences = [], []

            texts = df[text_column].fillna("").astype(str).tolist()
            total = len(texts)

            for i, txt in enumerate(texts):
                lbl, conf = predict(model, txt)
                labels.append(lbl)
                confidences.append(round(conf * 100, 1))
                if i % 25 == 0 or i == total - 1:
                    progress.progress((i + 1) / total, text=f"Analyzing… {i + 1}/{total}")

            progress.empty()

            result_df = df.copy()
            result_df["Sentiment"] = labels
            result_df["Confidence (%)"] = confidences

            st.session_state["result_df"] = result_df
            st.session_state["text_column"] = text_column

    # Show results if they exist (kept in session so charts persist on reruns).
    if "result_df" in st.session_state:
        result_df = st.session_state["result_df"]
        text_column = st.session_state["text_column"]

        st.divider()
        st.subheader("📊 Results")

        # ---- summary metrics ------------------------------------------------
        counts = result_df["Sentiment"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", len(result_df))
        c2.metric("😊 Positive", int(counts.get("Positive", 0)))
        c3.metric("😞 Negative", int(counts.get("Negative", 0)))
        c4.metric("😐 General", int(counts.get("General", 0)))

        # ---- results table --------------------------------------------------
        st.dataframe(result_df, use_container_width=True)

        # ---- download button ------------------------------------------------
        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️  Download results as CSV",
            data=csv_bytes,
            file_name="sentiment_results.csv",
            mime="text/csv",
        )

        st.divider()

        # ---- charts side by side -------------------------------------------
        col_chart, col_cloud = st.columns(2)

        with col_chart:
            st.write("**Sentiment Distribution**")
            fig, ax = plt.subplots(figsize=(5, 5))
            chart_colors = [COLOR_MAP.get(lbl, "#475569") for lbl in counts.index]
            ax.pie(
                counts.values,
                labels=counts.index,
                autopct="%1.1f%%",
                colors=chart_colors,
                startangle=90,
                textprops={"fontsize": 12},
            )
            ax.axis("equal")
            st.pyplot(fig)

        with col_cloud:
            st.write("**Word Cloud**")
            all_text = " ".join(
                clean_text(t) for t in result_df[text_column].fillna("").astype(str)
            )
            if all_text.strip():
                wc = WordCloud(
                    width=600,
                    height=500,
                    background_color="white",
                    stopwords=set(STOPWORDS),
                    colormap="viridis",
                ).generate(all_text)
                fig_wc, ax_wc = plt.subplots(figsize=(5, 5))
                ax_wc.imshow(wc, interpolation="bilinear")
                ax_wc.axis("off")
                st.pyplot(fig_wc)
            else:
                st.info("Not enough text to build a word cloud.")


st.markdown(
    '<div class="footer">Sentiment Analysis NLP Dashboard · '
    "FastText + Streamlit</div>",
    unsafe_allow_html=True,
)
