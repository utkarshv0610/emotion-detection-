import streamlit as st
import pandas as pd
import plotly.express as px
from transformers import pipeline

st.set_page_config(
    page_title="EmotionAI | Text Emotion Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMOTION_GROUPS = {
    "Joy": [
        "joy", "amusement", "excitement", "gratitude", "optimism",
        "pride", "relief", "love", "admiration", "approval", "caring", "desire",
    ],
    "Sadness": ["sadness", "grief", "disappointment", "remorse", "embarrassment"],
    "Anger": ["anger", "annoyance", "disapproval"],
    "Fear": ["fear", "nervousness"],
    "Surprise": ["surprise", "realization", "confusion", "curiosity"],
    "Disgust": ["disgust"],
    "Neutral": ["neutral"],
}

EMOJI = {
    "Joy": "😊", "Sadness": "😢", "Anger": "😠",
    "Fear": "😨", "Surprise": "😲", "Disgust": "🤢",
    "Neutral": "😐",
}

MAX_INPUT_CHARS = 4000
MAX_MODEL_TOKENS = 512


@st.cache_resource(show_spinner="Loading the AI emotion model. First download may take a few minutes...")
def load_model():
    # GoEmotions is a multi-label emotion model, not a simple positive/negative classifier.
    return pipeline(
        task="text-classification",
        model="SamLowe/roberta-base-go_emotions",
        tokenizer="SamLowe/roberta-base-go_emotions",
        top_k=None,
        function_to_apply="sigmoid",
    )


def classify_text(classifier, text):
    trimmed = text[:MAX_INPUT_CHARS]
    was_char_truncated = len(text) > MAX_INPUT_CHARS

    tokenizer = getattr(classifier, "tokenizer", None)
    was_token_truncated = False
    if tokenizer is not None:
        encoded = tokenizer(
            trimmed,
            truncation=True,
            max_length=MAX_MODEL_TOKENS,
            return_overflowing_tokens=True,
        )
        was_token_truncated = len(encoded["input_ids"]) > 1

    predictions = classifier(trimmed, truncation=True, max_length=MAX_MODEL_TOKENS)
    # Transformers versions may return either a list of dicts or a nested list.
    if predictions and isinstance(predictions[0], list):
        predictions = predictions[0]
    if not predictions:
        raise ValueError("The model returned no emotion predictions for the provided text.")

    raw = {item["label"].lower(): float(item["score"]) for item in predictions}

    grouped = {}
    for group, labels in EMOTION_GROUPS.items():
        # Use the strongest member label as the group confidence.
        grouped[group] = max((raw.get(label, 0.0) for label in labels), default=0.0)

    best = max(grouped, key=grouped.get)
    return best, grouped, raw, (was_char_truncated or was_token_truncated)


st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 1.5rem 1.8rem; border-radius: 18px;
       background: linear-gradient(120deg, #172554, #4338ca); color: white; margin-bottom: 1rem;}
.hero h1 {color: white; margin-bottom: .3rem;}
.hero p {color: #e0e7ff; margin-bottom: 0;}
.small-note {color: var(--text-color); opacity: 0.7; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("🧠 EmotionAI")
    st.caption("AI-powered text emotion analysis")
    page = st.radio("Navigation", ["Single Text Analysis", "Batch Analysis", "About Project"])
    st.divider()
    st.markdown("**Emotion categories**")
    for name, emoji in EMOJI.items():
        st.write(f"{emoji} {name}")

st.markdown("""
<div class="hero">
  <h1>Emotion Detection from Text</h1>
  <p>Understand the emotional signals hidden in written communication using Artificial Intelligence and NLP.</p>
</div>
""", unsafe_allow_html=True)

if page == "Single Text Analysis":
    st.subheader("Analyze your text")
    text_input = st.text_area(
        "Enter a sentence or paragraph",
        placeholder="Example: I worked very hard for this achievement and I am so happy today!",
        height=150,
    )
    analyze = st.button("✨ Detect Emotion", type="primary", width="stretch")

    if analyze:
        cleaned = text_input.strip()
        if not cleaned:
            st.warning("Please enter some text before starting the analysis.")
            st.session_state.pop("single_result", None)
        else:
            try:
                model = load_model()
                with st.spinner("Analyzing emotional patterns..."):
                    emotion, scores, raw, was_truncated = classify_text(model, cleaned)
                st.session_state["single_result"] = {
                    "emotion": emotion,
                    "scores": scores,
                    "raw": raw,
                    "was_truncated": was_truncated,
                }
            except Exception as exc:
                st.session_state.pop("single_result", None)
                st.error("The model could not be loaded or the text could not be analyzed.")
                st.exception(exc)

    single_result = st.session_state.get("single_result")
    if single_result:
        emotion = single_result["emotion"]
        scores = single_result["scores"]
        raw = single_result["raw"]

        st.success("Analysis completed")
        if single_result["was_truncated"]:
            st.info(
                f"Input exceeded the model's {MAX_MODEL_TOKENS}-token limit and was truncated for analysis."
            )

        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Dominant emotion", f"{EMOJI[emotion]} {emotion}")
            st.metric("Model confidence", f"{scores[emotion] * 100:.1f}%")
        with c2:
            chart_data = pd.DataFrame({
                "Emotion": list(scores.keys()),
                "Confidence": [v * 100 for v in scores.values()],
            }).sort_values("Confidence", ascending=True)
            fig = px.bar(
                chart_data, x="Confidence", y="Emotion", orientation="h",
                text=chart_data["Confidence"].map(lambda x: f"{x:.1f}%"),
                title="Emotion confidence by category",
                range_x=[0, 100],
            )
            fig.update_layout(height=360, xaxis_title="Model score (%)", yaxis_title="")
            st.plotly_chart(fig, width="stretch")

        with st.expander("View detailed model scores"):
            detail = pd.DataFrame(
                [{"Emotion": k, "Score (%)": round(v * 100, 2)} for k, v in scores.items()]
            ).sort_values("Score (%)", ascending=False)
            st.dataframe(detail, width="stretch", hide_index=True)

            top_raw = pd.DataFrame(
                [
                    {"Fine-grained Label": k.title(), "Score (%)": round(v * 100, 2)}
                    for k, v in sorted(raw.items(), key=lambda item: item[1], reverse=True)[:10]
                ]
            )
            st.markdown("**Top fine-grained GoEmotions signals**")
            st.dataframe(top_raw, width="stretch", hide_index=True)

        st.caption("The model can assign multiple emotional signals. The displayed dominant emotion is the category with the highest grouped score.")

elif page == "Batch Analysis":
    st.subheader("Analyze multiple text entries")
    st.write("Enter one sentence per line. Each line will be analyzed separately.")
    batch_text = st.text_area(
        "Multiple sentences",
        placeholder="I am excited about my new job!\nI feel lonely today.\nThat sudden noise scared me.",
        height=220,
    )
    if st.button("Analyze all sentences", type="primary"):
        entries = [line.strip() for line in batch_text.splitlines() if line.strip()]
        if not entries:
            st.warning("Enter at least one sentence.")
            st.session_state.pop("batch_results", None)
        else:
            try:
                model = load_model()
                results = []
                truncated_count = 0
                progress = st.progress(0, text="Starting batch analysis...")
                for i, entry in enumerate(entries):
                    emotion, scores, _, was_truncated = classify_text(model, entry)
                    if was_truncated:
                        truncated_count += 1
                    results.append({
                        "Text": entry,
                        "Dominant Emotion": f"{EMOJI[emotion]} {emotion}",
                        "Confidence (%)": round(scores[emotion] * 100, 2),
                    })
                    progress.progress(
                        (i + 1) / len(entries),
                        text=f"Analyzed {i + 1} of {len(entries)} entries...",
                    )
                progress.empty()
                st.session_state["batch_results"] = {
                    "df": pd.DataFrame(results),
                    "truncated_count": truncated_count,
                }
            except Exception as exc:
                st.session_state.pop("batch_results", None)
                st.error("Batch analysis failed.")
                st.exception(exc)

    batch_results = st.session_state.get("batch_results")
    if batch_results is not None:
        df = batch_results["df"]
        truncated_count = batch_results["truncated_count"]
        st.success(f"Batch analysis completed ({len(df)} entries).")
        if truncated_count > 0:
            st.info(
                f"{truncated_count} entry/entries exceeded the {MAX_MODEL_TOKENS}-token limit and were truncated."
            )
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button(
            "Download results as CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="emotion_analysis_results.csv",
            mime="text/csv",
        )

else:
    st.subheader("About the project")
    st.markdown("""
    **Emotion Detection from Text Using AI** is an NLP application that estimates
    emotional signals in written text.

    **Workflow**
    1. User enters text.
    2. The application sends the text to a pre-trained transformer model.
    3. The model produces scores for fine-grained emotion labels.
    4. Related labels are grouped into seven categories.
    5. The application displays the dominant category and a confidence chart.

    **Technologies:** Python, Streamlit, Hugging Face Transformers, PyTorch, Pandas and Plotly.

    **Model:** `SamLowe/roberta-base-go_emotions`, trained for multi-label emotion classification.

    **Limitations:** Emotion prediction is an estimate, not a psychological assessment.
    Sarcasm, cultural context, mixed emotions, long texts and languages other than English
    can reduce accuracy. The application truncates very long inputs for model processing.
    """)

st.divider()
st.markdown(
    '<p class="small-note">Academic demonstration project · Emotion classification is probabilistic and should not be treated as a clinical diagnosis.</p>',
    unsafe_allow_html=True
)
