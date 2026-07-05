# 🧠 Mental Health Detection from Social Media Posts

A machine learning project that analyzes social media posts / text statements and predicts the likely mental health category (Anxiety, Depression, Stress, Suicidal, etc.) using models trained on labeled social media text data. Includes an interactive Streamlit web app with multilingual support, OCR-based screenshot analysis, risk scoring, explainable AI, and personal history tracking.



## Overview

This project classifies social media text into **7 mental health categories** using classical machine learning and deep learning approaches, then wraps the best-performing models in a full-featured Streamlit application for real-world, interactive use.

**Categories detected:**

| Label | Category |
|---|---|
| 0 | Anxiety |
| 1 | Bipolar |
| 2 | Depression |
| 3 | Normal |
| 4 | Personality disorder |
| 5 | Stress |
| 6 | Suicidal |

---

## Features

### Modeling
- **3 trained models compared:** SVM, Logistic Regression, and LSTM
- Consistent 70/30 train-validation split (`random_state=42`) across all models for fair comparison
- Full evaluation suite: per-class Precision, Recall, Specificity, F-measure, plus overall Accuracy, Cohen's Kappa, and Macro/Micro/Weighted F1

### Web Application (Streamlit)
- **✍️ Type a post** — predict directly from typed text
- **📁 Upload posts** — batch predictions from a `.csv` or `.txt` file, with downloadable results
- **🖼️ Upload Screenshot** — OCR-based text extraction from social media screenshots (via Tesseract)
- **🔗 Social Media Link** — best-effort text extraction and analysis from a public URL
- **📊 My History & Trend** — per-user login, saved prediction history, and daily/weekly/monthly mood trend charts
- **📈 Analytics Dashboard** — category distribution, risk-level breakdown, and source breakdown visualizations
- **🌐 Multilingual input** — English, Marathi, and Hindi (auto-translated to English before prediction)
- **🎯 Risk Meter** — a 0–100 gauge estimating mental health risk level (Low / Moderate / High / Critical)
- **🔍 Explainable AI** — shows the top contributing words behind each prediction (for linear models)
- **🎭 Emotion breakdown** — heuristic, keyword-based emotional tone estimate (Joy, Sadness, Fear, Anger)
- **🚫 Toxic language detection** — flags potentially abusive/toxic language in the input
- **🚨 Crisis support** — automatically surfaces India-based mental health helplines when a "Suicidal" prediction is made
- **💬 Supportive chatbot replies** — contextual, category-specific supportive messages and self-care suggestions

---

## Dataset

**Source:** [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) (Kaggle, by suchintikasarkar)

- **Size:** 51,074 statements
- **Columns:** `statement` (text) and `status` (mental health label)
- A curated combination of multiple public mental health datasets, including Reddit mental health data, depression/anxiety/stress datasets, and suicidal ideation datasets.

---

## Models & Results

| Model | Accuracy | F1 (Weighted) | Cohen's Kappa |
|---|---|---|---|
| **Logistic Regression** 🏆 | **77.22%** | 0.7724 | 0.7064 |
| SVM | 77.14% | 0.7681 | 0.7003 |
| LSTM | 72.05% | 0.7101 | 0.6241 |

**Key findings:**
- Logistic Regression and SVM performed almost identically (~77%), with Logistic Regression achieving marginally higher accuracy and F1 — while being extremely fast to train (a few seconds), making it a strong choice for lightweight deployment.
- LSTM performed reasonably well (72%) despite using a reduced training configuration (5 epochs, truncated sequence length) to keep CPU training time practical.
- **"Normal"** was the easiest class to detect across all models (90%+ recall).
- **"Personality disorder"** and **"Stress"** were the most challenging categories to classify accurately, likely due to class imbalance and overlapping linguistic patterns with other categories.


## Project Structure

```
mental-health-detection/
├── data.csv                     # Dataset (statement + status)
├── svm.py                       # SVM training script
├── logistic_regression.py       # Logistic Regression training script
├── lstm.py                      # LSTM training script (with checkpoint/resume support)
├── evaluate.py                  # Evaluation across all trained models
├── main.py                      # Streamlit web application
├── requirements.txt             # Python dependencies
├── app_data.db                  # SQLite DB for user accounts & prediction history
├── preds/                       # Validation predictions per model
│   ├── val_predictions_svm.csv
│   ├── val_predictions_logreg.csv
│   └── val_predictions_lstm.csv
├── results/                     # Saved trained models
│   ├── SVM/
│   ├── LogisticRegression/
│   └── LSTM/
└── README.md
```

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd mental-health-detection
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Install Tesseract-OCR engine
Required only for the **Upload Screenshot (OCR)** feature.

- **Windows:**
  ```powershell
  winget install --id UB-Mannheim.TesseractOCR
  ```
  or download from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux:** `sudo apt install tesseract-ocr`
- **macOS:** `brew install tesseract`

If the app can't auto-detect the engine, paste the full path to `tesseract.exe` directly in the app's "Upload Screenshot" tab (e.g. `C:\Program Files\Tesseract-OCR\tesseract.exe`).

---

## Usage

### Train the models
```bash
python svm.py
python logistic_regression.py
python lstm.py
```

### Evaluate and compare all models
```bash
python evaluate.py
```

### Run the web application
```bash
streamlit run main.py
```
Then open the local URL shown in the terminal (typically `http://localhost:8501`).

---

## Tech Stack

- **Language:** Python
- **ML/DL:** scikit-learn, PyTorch (LSTM)
- **Web App:** Streamlit
- **Visualization:** Plotly, native Streamlit charts
- **Database:** SQLite (user accounts & prediction history)
- **NLP utilities:** deep-translator (multilingual support), better-profanity (toxicity detection)
- **OCR:** pytesseract + Tesseract-OCR engine
- **Web scraping:** requests + BeautifulSoup4


## Acknowledgments

- Dataset by [suchintikasarkar](https://www.kaggle.com/suchintikasarkar) on Kaggle
- Base model architecture adapted from open-source mental health text classification research
- Crisis helpline information sourced from publicly available Government of India and NGO mental health resources