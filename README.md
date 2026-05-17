# VectorWise TF-IDF Explorer

Course: Natural Language Processing Lab  
Batch: AI-23  
Lab No. 7: Text Classification using TF-IDF with Multiple Models

VectorWise is a complete VS Code project for learning TF-IDF feature extraction and comparing text classification models.

## Models Implemented

- Multinomial Naive Bayes
- Support Vector Machine
- Logistic Regression

## Features

- Streamlit user interface
- Upload your own CSV dataset
- Built-in sample text dataset
- TF-IDF feature extraction with adjustable settings
- Accuracy, precision, recall, and F1-score comparison
- Confusion matrix visualization
- Classification report table
- Top TF-IDF terms explorer
- Custom text prediction panel

## Project Structure

```text
VectorWise TF-IDF Explorer/
├── app.py
├── requirements.txt
├── README.md
├── lab_report.md
├── .python-version
├── .gitignore
├── .vscode/
│   └── launch.json
├── data/
│   └── sample_text_dataset.csv
└── src/
    ├── __init__.py
    ├── data_utils.py
    └── model_utils.py
```

## How to Run in VS Code

1. Open this folder in VS Code.
2. Use Python 3.10, 3.11, or 3.12. Python 3.12 is recommended.
3. Open the terminal in VS Code.
4. Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the app:

```bash
streamlit run app.py
```

The app usually opens at `http://localhost:8501`.

## Dataset Format

Use a CSV file with these columns:

```text
text,label
```

Example:

```text
"The cricket team won the match",sports
"The new processor improves performance",technology
```

## Learning Outcome

Students will understand how TF-IDF converts text into numerical features, how multiple classifiers can be trained on the same feature representation, and how model performance is compared using standard metrics.
