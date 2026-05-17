from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


@dataclass
class TrainingResult:
    models: dict[str, Pipeline]
    metrics: pd.DataFrame
    reports: dict[str, dict]
    confusion_matrices: dict[str, pd.DataFrame]
    labels: list[str]
    feature_names: list[str]
    test_texts: pd.Series
    test_labels: pd.Series


def build_vectorizer(
    max_features: int,
    ngram_max: int,
    remove_stop_words: bool,
) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english" if remove_stop_words else None,
        ngram_range=(1, ngram_max),
        max_features=max_features,
        sublinear_tf=True,
    )


def build_models(
    max_features: int,
    ngram_max: int,
    remove_stop_words: bool,
) -> dict[str, Pipeline]:
    def vectorizer() -> TfidfVectorizer:
        return build_vectorizer(max_features, ngram_max, remove_stop_words)

    return {
        "Naive Bayes": Pipeline(
            [
                ("tfidf", vectorizer()),
                ("classifier", MultinomialNB()),
            ]
        ),
        "Support Vector Machine": Pipeline(
            [
                ("tfidf", vectorizer()),
                ("classifier", LinearSVC(random_state=42)),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("tfidf", vectorizer()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float,
    max_features: int,
    ngram_max: int,
    remove_stop_words: bool,
) -> TrainingResult:
    labels = sorted(df["label"].unique())
    stratify = df["label"] if df["label"].value_counts().min() >= 2 else None

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    trained_models: dict[str, Pipeline] = {}
    metric_rows = []
    reports: dict[str, dict] = {}
    matrices: dict[str, pd.DataFrame] = {}
    feature_names: list[str] = []

    for model_name, model in build_models(max_features, ngram_max, remove_stop_words).items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        if not feature_names:
            feature_names = list(model.named_steps["tfidf"].get_feature_names_out())

        trained_models[model_name] = model
        reports[model_name] = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        )
        matrices[model_name] = pd.DataFrame(
            confusion_matrix(y_test, predictions, labels=labels),
            index=labels,
            columns=labels,
        )
        metric_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values("F1-score", ascending=False)
    return TrainingResult(
        models=trained_models,
        metrics=metrics,
        reports=reports,
        confusion_matrices=matrices,
        labels=labels,
        feature_names=feature_names,
        test_texts=x_test,
        test_labels=y_test,
    )


def top_tfidf_terms(df: pd.DataFrame, max_features: int, ngram_max: int, remove_stop_words: bool, top_n: int) -> pd.DataFrame:
    vectorizer = build_vectorizer(max_features, ngram_max, remove_stop_words)
    matrix = vectorizer.fit_transform(df["text"])
    scores = matrix.mean(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    term_df = pd.DataFrame({"Term": terms, "Average TF-IDF": scores})
    return term_df.sort_values("Average TF-IDF", ascending=False).head(top_n)
