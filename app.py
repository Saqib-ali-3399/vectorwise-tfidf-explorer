import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_utils import load_default_dataset, validate_dataset
from src.model_utils import top_tfidf_terms, train_and_evaluate


st.set_page_config(page_title="VectorWise TF-IDF Explorer", layout="wide")


STYLE = """
<style>
    .main .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
    }
    h1, h2, h3 {
        letter-spacing: 0;
    }
    .hero {
        border: 1px solid #dbe3ef;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        background: linear-gradient(135deg, #f8fafc 0%, #eef7f2 50%, #fff7ed 100%);
    }
    .note-box {
        border-left: 4px solid #0f766e;
        background: #f8fafc;
        border-radius: 6px;
        padding: 1rem;
    }
</style>
"""


@st.cache_data(show_spinner=False)
def cached_training(
    dataset: pd.DataFrame,
    test_size: float,
    max_features: int,
    ngram_max: int,
    remove_stop_words: bool,
):
    return train_and_evaluate(
        dataset,
        test_size=test_size,
        max_features=max_features,
        ngram_max=ngram_max,
        remove_stop_words=remove_stop_words,
    )


@st.cache_data(show_spinner=False)
def cached_terms(
    dataset: pd.DataFrame,
    max_features: int,
    ngram_max: int,
    remove_stop_words: bool,
    top_n: int,
):
    return top_tfidf_terms(dataset, max_features, ngram_max, remove_stop_words, top_n)


def load_dataset_from_ui() -> pd.DataFrame:
    uploaded_file = st.sidebar.file_uploader("Upload CSV dataset", type=["csv"])
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return load_default_dataset()


def draw_confusion_matrix(matrix: pd.DataFrame, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Greens", cbar=False, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    st.pyplot(fig, clear_figure=True)


st.markdown(STYLE, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
        <h1>VectorWise TF-IDF Explorer</h1>
        <p>
            Text classification using TF-IDF with Naive Bayes, Support Vector Machine,
            and Logistic Regression — interactive explorer and model comparison.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("Dataset")
raw_df = load_dataset_from_ui()

st.sidebar.header("TF-IDF Settings")
test_size = st.sidebar.slider("Test set size", 0.15, 0.40, 0.25, 0.05)
max_features = st.sidebar.slider("Maximum TF-IDF features", 500, 8000, 3000, 500)
ngram_max = st.sidebar.select_slider("N-gram range", options=[1, 2], value=2, format_func=lambda value: f"1 to {value}")
remove_stop_words = st.sidebar.checkbox("Remove English stop words", value=True)

try:
    df = validate_dataset(raw_df)
except ValueError as error:
    st.error(str(error))
    st.stop()

label_counts = df["label"].value_counts().sort_index()

summary_columns = st.columns(4)
summary_columns[0].metric("Text Samples", f"{len(df):,}")
summary_columns[1].metric("Classes", label_counts.shape[0])
summary_columns[2].metric("TF-IDF Features", f"{max_features:,}")
summary_columns[3].metric("N-gram Range", f"1-{ngram_max}")

with st.spinner("Training models and calculating metrics..."):
    result = cached_training(df, test_size, max_features, ngram_max, remove_stop_words)

best_model = result.metrics.iloc[0]["Model"]
best_f1 = result.metrics.iloc[0]["F1-score"]

data_tab, compare_tab, report_tab, matrix_tab, terms_tab, predict_tab, notes_tab = st.tabs(
    [
        "Dataset",
        "Model Comparison",
        "Reports",
        "Confusion Matrix",
        "TF-IDF Terms",
        "Try Prediction",
        "Lab Notes",
    ]
)

with data_tab:
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True, hide_index=True)
    with right:
        st.subheader("Class Distribution")
        st.bar_chart(label_counts)

with compare_tab:
    st.subheader("Performance Comparison")
    st.dataframe(
        result.metrics.style.format(
            {
                "Accuracy": "{:.3f}",
                "Precision": "{:.3f}",
                "Recall": "{:.3f}",
                "F1-score": "{:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.bar_chart(result.metrics.set_index("Model")[["Accuracy", "F1-score"]])
    st.info(f"Best model by weighted F1-score: {best_model} ({best_f1:.3f})")

with report_tab:
    st.subheader("Classification Report")
    selected_report_model = st.selectbox("Select model", result.metrics["Model"].tolist())
    report_df = pd.DataFrame(result.reports[selected_report_model]).transpose()
    st.dataframe(report_df, use_container_width=True)

with matrix_tab:
    st.subheader("Confusion Matrix")
    selected_matrix_model = st.selectbox(
        "Select model",
        result.metrics["Model"].tolist(),
        key="matrix_model",
    )
    draw_confusion_matrix(
        result.confusion_matrices[selected_matrix_model],
        f"{selected_matrix_model} Confusion Matrix",
    )

with terms_tab:
    st.subheader("Top TF-IDF Terms")
    top_n = st.slider("Number of terms", 5, 30, 15)
    terms_df = cached_terms(df, max_features, ngram_max, remove_stop_words, top_n)
    st.dataframe(
        terms_df.style.format({"Average TF-IDF": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )
    st.bar_chart(terms_df.set_index("Term"))

with predict_tab:
    st.subheader("Classify New Text")
    selected_prediction_model = st.selectbox(
        "Prediction model",
        result.metrics["Model"].tolist(),
        key="prediction_model",
    )
    user_text = st.text_area(
        "Enter text",
        value="The university introduced a new online learning platform for students.",
        height=130,
    )
    if st.button("Predict Class", type="primary"):
        if user_text.strip():
            prediction = result.models[selected_prediction_model].predict([user_text.strip()])[0]
            st.success(f"Predicted label: {prediction}")
        else:
            st.warning("Please enter text before prediction.")

with notes_tab:
    st.subheader("Lab Explanation")
    st.markdown(
        """
        <div class="note-box">
        <strong>TF-IDF</strong> converts text into numerical values by measuring how
        important a term is in a document compared with the full dataset.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        **Model behavior**

        - Naive Bayes is fast and often strong for text classification.
        - SVM works well with high-dimensional sparse TF-IDF features.
        - Logistic Regression is a reliable linear baseline and can perform very well.

        **Evaluation**

        Accuracy gives the overall correct prediction rate. Precision, recall, and
        F1-score provide a more detailed view, especially when classes are not balanced.
        """
    )
