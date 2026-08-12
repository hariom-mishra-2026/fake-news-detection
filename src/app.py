import streamlit as st
import joblib
import re
import pandas as pd

from verifier import verify_news
from ai_verifier import analyze_news


# =========================================================
# PAGE
# =========================================================

st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰",
    layout="centered"
)


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        "model/fake_news_model.pkl"
    )

    vectorizer = joblib.load(
        "model/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


try:

    model, vectorizer = load_model()

except Exception as e:

    st.error(
        "❌ Model loading failed"
    )

    st.code(str(e))

    st.stop()


# =========================================================
# CLEAN TEXT
# =========================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-z\s]",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# =========================================================
# HISTORY
# =========================================================

if "history" not in st.session_state:

    st.session_state.history = []


# =========================================================
# HEADER
# =========================================================

st.title(
    "📰 AI Fake News Detection System"
)

st.write(
    "Machine Learning + Live News Verification "
    "+ Local AI"
)

st.divider()


# =========================================================
# INPUT
# =========================================================

st.subheader(
    "📝 Enter News Article"
)


col1, col2 = st.columns(2)


with col1:

    if st.button(
        "🟢 Real Sample",
        use_container_width=True
    ):

        st.session_state.news_text = (
            "India has launched a new national "
            "program to promote artificial "
            "intelligence research and development."
        )


with col2:

    if st.button(
        "🔴 Fake Sample",
        use_container_width=True
    ):

        st.session_state.news_text = (
            "Scientists have invented a machine "
            "that can make every person invisible "
            "instantly."
        )


if "news_text" not in st.session_state:

    st.session_state.news_text = ""


news = st.text_area(
    "News Text",
    value=st.session_state.news_text,
    height=250,
    placeholder="Paste complete news article here..."
)


# =========================================================
# CHECK BUTTON
# =========================================================

if st.button(
    "🔍 Check News",
    use_container_width=True
):

    if not news.strip():

        st.warning(
            "⚠️ Please enter news."
        )

        st.stop()


    # =====================================================
    # ML
    # =====================================================

    cleaned_news = clean_text(
        news
    )

    news_tfidf = vectorizer.transform(
        [cleaned_news]
    )

    prediction = model.predict(
        news_tfidf
    )[0]

    probability = model.predict_proba(
        news_tfidf
    )[0]

    fake_probability = (
        probability[0] * 100
    )

    real_probability = (
        probability[1] * 100
    )

    confidence = max(
        fake_probability,
        real_probability
    )


    if confidence < 60:

        ml_result = "UNCERTAIN"

    elif prediction == 0:

        ml_result = "FAKE"

    else:

        ml_result = "REAL"


    # =====================================================
    # ML RESULT
    # =====================================================

    st.divider()

    st.subheader(
        "🤖 Machine Learning Prediction"
    )


    if ml_result == "FAKE":

        st.error(
            "🔴 FAKE NEWS"
        )

    elif ml_result == "REAL":

        st.success(
            "🟢 REAL NEWS"
        )

    else:

        st.warning(
            "⚠️ UNCERTAIN"
        )


    st.metric(
        "Model Confidence",
        f"{confidence:.2f}%"
    )


    st.subheader(
        "📊 Prediction Probability"
    )


    st.write(
        f"🔴 Fake News: "
        f"{fake_probability:.2f}%"
    )

    st.progress(
        int(fake_probability)
    )


    st.write(
        f"🟢 Real News: "
        f"{real_probability:.2f}%"
    )

    st.progress(
        int(real_probability)
    )


    # =====================================================
    # GNEWS
    # =====================================================

    st.divider()

    st.subheader(
        "🌐 Live News Verification"
    )


    try:

        verification = verify_news(
            news
        )

    except Exception as e:

        verification = {
            "status": "ERROR",
            "message": str(e),
            "sources": []
        }


    status = verification.get(
        "status",
        "ERROR"
    )

    message = verification.get(
        "message",
        ""
    )

    sources = verification.get(
        "sources",
        []
    )


    if status == "FOUND":

        st.success(
            f"✅ {message}"
        )

    elif status == "ERROR":

        st.error(
            f"❌ {message}"
        )

    else:

        st.warning(
            f"⚠️ {message}"
        )


    # =====================================================
    # SOURCES
    # =====================================================

    if sources:

        st.subheader(
            "📰 Related Live News Sources"
        )


        for i, source in enumerate(
            sources,
            1
        ):

            st.markdown(
                f"### {i}. "
                f"{source.get('title', 'No title')}"
            )

            st.write(
                f"**Source:** "
                f"{source.get('source', 'Unknown')}"
            )


            description = source.get(
                "description",
                ""
            )

            if description:

                st.write(
                    description
                )


            url = source.get(
                "url",
                ""
            )


            if url:

                st.markdown(
                    f"[🔗 Read Full Article]({url})"
                )


            st.divider()


    else:

        st.info(
            "No matching live sources were found. "
            "The AI will still analyze the claim."
        )


    # =====================================================
    # OLLAMA
    # =====================================================

    st.divider()

    st.subheader(
        "🧠 Local AI Evidence Analysis"
    )


    with st.spinner(
        "AI is analyzing the news..."
    ):

        ai_result = analyze_news(
            news,
            sources
        )


    ai_status = ai_result.get(
        "status",
        "ERROR"
    )

    ai_verdict = ai_result.get(
        "verdict",
        "UNVERIFIED"
    )

    ai_reason = ai_result.get(
        "reason",
        ""
    )


    if ai_status == "SUCCESS":

        if ai_verdict == "LIKELY REAL":

            st.success(
                "🟢 AI Verdict: LIKELY REAL"
            )

        elif ai_verdict == "LIKELY FAKE":

            st.error(
                "🔴 AI Verdict: LIKELY FAKE"
            )

        else:

            st.warning(
                "🟡 AI Verdict: UNVERIFIED"
            )

        st.write(
            ai_reason
        )

    else:

        st.warning(
            "⚠️ AI verification unavailable."
        )

        st.write(
            ai_reason
        )


    # =====================================================
    # FINAL VERDICT
    # =====================================================

    st.divider()

    st.subheader(
        "⚖️ Final Verdict"
    )


    # Strong agreement

    if (
        ml_result == "REAL"
        and ai_verdict == "LIKELY REAL"
        and len(sources) >= 2
    ):

        final = "MORE LIKELY REAL"

        st.success(
            "🟢 MORE LIKELY REAL"
        )


    elif (
        ml_result == "FAKE"
        and ai_verdict == "LIKELY FAKE"
    ):

        final = "LIKELY FAKE"

        st.error(
            "🔴 LIKELY FAKE"
        )


    elif (
        ml_result == "REAL"
        and ai_verdict == "LIKELY REAL"
    ):

        final = "POSSIBLY REAL"

        st.warning(
            "🟡 POSSIBLY REAL"
        )


    elif (
        ml_result == "FAKE"
        and ai_verdict == "LIKELY FAKE"
    ):

        final = "POSSIBLY FAKE"

        st.warning(
            "🟡 POSSIBLY FAKE"
        )


    else:

        final = "UNVERIFIED"

        st.warning(
            "🟡 UNVERIFIED"
        )


    st.write(
        "This verdict combines the ML prediction, "
        "available live evidence and local AI analysis."
    )


    # =====================================================
    # HISTORY
    # =====================================================

    st.session_state.history.append(
        {
            "news": news[:100],
            "ml": ml_result,
            "ai": ai_verdict,
            "final": final,
            "confidence": f"{confidence:.2f}%",
            "sources": len(sources)
        }
    )


# =========================================================
# CSV
# =========================================================

st.divider()

with st.expander(
    "📁 Upload CSV"
):

    uploaded_file = st.file_uploader(
        "Choose CSV",
        type=["csv"]
    )


    if uploaded_file:

        csv_data = pd.read_csv(
            uploaded_file
        )

        st.dataframe(
            csv_data.head()
        )


        text_column = None


        if "text" in csv_data.columns:

            text_column = "text"

        elif "content" in csv_data.columns:

            text_column = "content"

        elif "title" in csv_data.columns:

            text_column = "title"


        if text_column is None:

            st.error(
                "CSV must contain text, "
                "content or title column."
            )

        elif st.button(
            "🔍 Classify CSV",
            key="csv_button"
        ):

            predictions = []


            for text in csv_data[
                text_column
            ].fillna(""):

                cleaned = clean_text(
                    str(text)
                )

                tfidf = vectorizer.transform(
                    [cleaned]
                )

                pred = model.predict(
                    tfidf
                )[0]


                predictions.append(
                    "Fake"
                    if pred == 0
                    else "Real"
                )


            csv_data[
                "Prediction"
            ] = predictions


            st.success(
                "✅ Classification completed!"
            )


            st.dataframe(
                csv_data
            )


            output = csv_data.to_csv(
                index=False
            ).encode(
                "utf-8"
            )


            st.download_button(
                "⬇️ Download Results",
                output,
                "news_predictions.csv",
                "text/csv"
            )


# =========================================================
# PERFORMANCE
# =========================================================

st.divider()

with st.expander(
    "📊 Model Performance"
):

    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Accuracy",
            "98.96%"
        )


    with col2:

        st.metric(
            "Precision",
            "99%"
        )


    with col3:

        st.metric(
            "Recall",
            "99%"
        )


    col4, col5 = st.columns(2)


    with col4:

        st.metric(
            "F1 Score",
            "99%"
        )


    with col5:

        st.metric(
            "Test Articles",
            "8,980"
        )


# =========================================================
# HISTORY
# =========================================================

with st.expander(
    "🕒 Prediction History"
):

    if not st.session_state.history:

        st.info(
            "No predictions made yet."
        )

    else:

        for i, item in enumerate(
            reversed(
                st.session_state.history
            ),
            1
        ):

            st.write(
                f"**{i}. {item['news']}**"
            )

            st.write(
                f"ML: **{item['ml']}** | "
                f"AI: **{item['ai']}** | "
                f"Final: **{item['final']}**"
            )

            st.write(
                f"Confidence: "
                f"**{item['confidence']}** | "
                f"Sources: **{item['sources']}**"
            )

            st.divider()


# =========================================================
# ABOUT
# =========================================================

with st.expander(
    "ℹ️ About"
):

    st.write(
        """
        This Fake News Detection System combines:

        • TF-IDF
        • Logistic Regression
        • Machine Learning
        • GNews live search
        • Ollama local AI
        • Evidence-based analysis

        The system provides an indication rather than
        absolute proof that a news article is true or false.
        """
    )