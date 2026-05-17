# VectorWise TF-IDF Explorer — Text Classification using TF-IDF with Multiple Models

## Course Information

Course: Natural Language Processing Lab  
Batch: AI-23

## Objective

After using this project, you will be able to:

- Understand TF-IDF feature extraction.
- Implement multiple classifiers:
  - Naive Bayes
  - Support Vector Machine
  - Logistic Regression
- Compare performance of different models.
- Evaluate models using standard metrics.

## Theory

Text classification is the task of assigning a category or label to a piece of text. Since machine learning models cannot directly understand raw text, the text must first be converted into numerical form.

## TF-IDF

TF-IDF stands for Term Frequency-Inverse Document Frequency.

Term Frequency measures how frequently a word appears in a document. Inverse Document Frequency reduces the importance of words that appear too commonly across all documents.

TF-IDF gives higher weight to words that are important in one document but not common in every document.

## Models

### Naive Bayes

Naive Bayes is a probabilistic classifier based on Bayes' theorem. It is fast and commonly used for text classification.

### Support Vector Machine

SVM finds a decision boundary that separates classes. Linear SVM often performs well on high-dimensional TF-IDF features.

### Logistic Regression

Logistic Regression is a linear classification model that predicts class probabilities. It is strong, interpretable, and useful as a baseline.

## Methodology

1. Load the text dataset.
2. Clean empty text and label values.
3. Split the dataset into training and testing sets.
4. Convert text into TF-IDF features.
5. Train Naive Bayes, SVM, and Logistic Regression.
6. Evaluate each model using accuracy, precision, recall, F1-score, and confusion matrix.
7. Compare the results.

## Expected Output

The application displays a comparison table and charts for all three models. The best model is selected based on weighted F1-score.

## Conclusion

This lab demonstrates that the same TF-IDF feature representation can be used with different classifiers. Model performance may vary depending on the dataset, class distribution, and feature settings.
