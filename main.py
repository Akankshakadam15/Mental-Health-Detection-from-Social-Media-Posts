import streamlit as st
import joblib
import re
import pandas as pd
import numpy as np
import os
import sqlite3
import hashlib
import io
from datetime import datetime

import plotly.graph_objects as go
import plotly.express as px

# ---- Optional feature libraries (app still runs if some are missing) ----
try:
    from deep_translator import GoogleTranslator
    TRANSLATION_AVAILABLE = True
except ImportError:
    TRANSLATION_AVAILABLE = False

try:
    import pytesseract
    from PIL import Image
    import shutil as _shutil
    import platform as _platform
    OCR_AVAILABLE = True

    def _auto_detect_tesseract():
        """Try to find the Tesseract-OCR executable automatically."""
        found = _shutil.which("tesseract")
        if found:
            return found
        if _platform.system() == "Windows":
            candidates = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
                os.path.expanduser(r"~\AppData\Local\Tesseract-OCR\tesseract.exe"),
            ]
            for path in candidates:
                if path and os.path.exists(path):
                    return path
        return None

    _detected_path = _auto_detect_tesseract()
    if _detected_path:
        pytesseract.pytesseract.tesseract_cmd = _detected_path
except ImportError:
    OCR_AVAILABLE = False

try:
    from better_profanity import profanity
    profanity.load_censor_words()
    TOXICITY_AVAILABLE = True
except ImportError:
    TOXICITY_AVAILABLE = False

try:
    import requests
    from bs4 import BeautifulSoup
    URL_FETCH_AVAILABLE = True
except ImportError:
    URL_FETCH_AVAILABLE = False

st.set_page_config(page_title="Mental Health Detection from Social Media Posts", page_icon="🧠", layout="centered")

# =========================================================
# ---------------------- CONSTANTS -----------------------
# =========================================================

LABEL_MAP = {
    0: "Anxiety",
    1: "Bipolar",
    2: "Depression",
    3: "Normal",
    4: "Personality disorder",
    5: "Stress",
    6: "Suicidal"
}

LANGUAGE_CODES = {
    "English": "en",
    "Marathi (मराठी)": "mr",
    "Hindi (हिंदी)": "hi",
}

DB_PATH = "app_data.db"

# India-based mental health crisis helplines. These are shown automatically
# whenever a "Suicidal" prediction is made. Verify/update periodically since
# helpline numbers can change.
CRISIS_RESOURCES = [
    ("Tele MANAS (Govt. of India, 24x7, multilingual)", "14416 / 1-800-891-4416"),
    ("KIRAN Mental Health Helpline (Govt. of India, 24x7)", "1800-599-0019"),
    ("Vandrevala Foundation (24x7)", "1860-266-2345 / 1800-233-3330"),
    ("AASRA (24x7)", "+91-9820466726"),
]

CHATBOT_RESPONSES = {
    "Anxiety": (
        "It sounds like you might be feeling anxious. Slow breathing, grounding "
        "exercises, and talking to someone you trust can help in the moment. "
        "If this continues, consider speaking with a counsellor or therapist."
    ),
    "Bipolar": (
        "Mood shifts like these can be hard to navigate alone. A psychiatrist or "
        "mental health professional can help you understand what you're "
        "experiencing and find the right support."
    ),
    "Depression": (
        "Thank you for sharing this. Depression can make everything feel heavier "
        "than it is. You deserve support — please consider reaching out to a "
        "mental health professional or someone you trust."
    ),
    "Normal": (
        "Nothing concerning was detected in this post. Still, checking in with "
        "yourself regularly is always a good habit."
    ),
    "Personality disorder": (
        "What you're going through sounds difficult. A licensed mental health "
        "professional can offer proper guidance and long-term support tailored "
        "to you."
    ),
    "Stress": (
        "It looks like you may be under stress. Short breaks, physical activity, "
        "and talking things through with someone can help. If stress feels "
        "unmanageable, a counsellor can help you build coping strategies."
    ),
    "Suicidal": (
        "I'm really concerned about what you shared. You don't have to go "
        "through this alone — please reach out to one of the helplines below "
        "right now, or contact someone you trust. Your life matters."
    ),
}

# Personalized, non-clinical self-care suggestions shown alongside every prediction.
# These are general wellbeing pointers, NOT a substitute for professional care.
SUGGESTIONS_MAP = {
    "Anxiety": ["😴 Prioritize consistent sleep", "🧘 Try 10 minutes of slow breathing / meditation",
                "🚶 A short walk or light exercise", "📞 Talk to a friend or family member",
                "🩺 Consider a counsellor if anxiety persists"],
    "Bipolar": ["😴 Keep a regular sleep schedule", "🧘 Mindfulness / grounding practice",
                "🚶 Gentle, regular physical activity", "📞 Stay connected with trusted people",
                "🩺 Check in with a psychiatrist regularly"],
    "Depression": ["😴 Try to keep a steady sleep routine", "🧘 Short meditation or quiet time",
                   "🚶 Light exercise, even a 10-minute walk", "📞 Reach out to someone you trust",
                   "🩺 Consider speaking with a mental health professional"],
    "Normal": ["😴 Keep up good sleep habits", "🧘 Occasional mindfulness helps maintain balance",
               "🚶 Stay active", "📞 Keep nurturing your relationships", "🩺 Regular check-ins are still healthy"],
    "Personality disorder": ["😴 Maintain a stable routine", "🧘 Grounding / mindfulness exercises",
                              "🚶 Light regular activity", "📞 Lean on trusted support systems",
                              "🩺 Long-term support from a licensed professional is recommended"],
    "Stress": ["😴 Protect your sleep", "🧘 Short breathing or meditation breaks",
               "🚶 Physical activity to release tension", "📞 Talk things through with someone",
               "🩺 A counsellor can help build coping strategies"],
    "Suicidal": ["🩺 Please contact a crisis helpline right now (see below)",
                 "📞 Reach out to someone you trust immediately",
                 "😴 Try not to be alone right now if possible",
                 "🧘 Focus on the next few minutes, not the whole day",
                 "🚑 If in immediate danger, contact local emergency services"],
}

# Lightweight keyword-based emotion lexicon (heuristic, NOT a trained/validated
# emotion classifier). Used only to give an approximate emotional-tone breakdown.
EMOTION_LEXICON = {
    "Joy": {"happy", "joy", "glad", "excited", "great", "good", "love", "fun", "wonderful",
            "grateful", "hopeful", "peaceful", "calm", "content", "smile", "blessed", "proud"},
    "Sadness": {"sad", "depressed", "down", "hopeless", "lonely", "cry", "crying", "tired",
                "empty", "numb", "worthless", "miserable", "upset", "hurt", "broken", "alone"},
    "Fear": {"scared", "afraid", "fear", "anxious", "worried", "nervous", "panic", "terrified",
             "dread", "insecure", "unsafe", "overwhelmed", "helpless"},
    "Anger": {"angry", "mad", "furious", "hate", "rage", "irritated", "annoyed", "frustrated",
              "resent", "bitter"},
}

# Base risk score per category (0-100), later nudged up/down by model confidence.
RISK_BASE_SCORE = {
    "Normal": 8,
    "Anxiety": 42,
    "Stress": 42,
    "Personality disorder": 55,
    "Bipolar": 62,
    "Depression": 68,
    "Suicidal": 88,
}

# =========================================================
# --------------------- DATABASE LAYER --------------------
# =========================================================

def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            post_text TEXT NOT NULL,
            language TEXT,
            category TEXT NOT NULL,
            risk_level TEXT,
            risk_score REAL,
            source TEXT,
            timestamp TEXT NOT NULL
        )
    """)
    conn.commit()
    # Upgrade older DBs that may be missing the newer columns
    for col, coltype in [("risk_level", "TEXT"), ("risk_score", "REAL"), ("source", "TEXT")]:
        try:
            cur.execute(f"ALTER TABLE history ADD COLUMN {col} {coltype}")
            conn.commit()
        except sqlite3.OperationalError:
            pass  # column already exists
    conn.close()

def hash_password(password):
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def register_user(username, password):
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, hash_password(password))
        )
        conn.commit()
        return True, "Account created successfully. Please log in."
    except sqlite3.IntegrityError:
        return False, "That username is already taken."
    finally:
        conn.close()

def verify_user(username, password):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT password_hash FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return False
    return row[0] == hash_password(password)

def save_history(username, post_text, language, category, risk_level, risk_score, source):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO history (username, post_text, language, category, risk_level, risk_score, source, timestamp) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (username, post_text, language, category, risk_level, risk_score, source,
         datetime.now().isoformat(timespec="seconds"))
    )
    conn.commit()
    conn.close()

def load_history(username):
    conn = get_connection()
    df = pd.read_sql_query(
        "SELECT post_text AS Post, language AS Language, category AS Category, "
        "risk_level AS Risk, risk_score AS RiskScore, source AS Source, timestamp AS Timestamp "
        "FROM history WHERE username = ? ORDER BY timestamp DESC",
        conn, params=(username,)
    )
    conn.close()
    return df

init_db()

# =========================================================
# -------------------- TEXT / TRANSLATION ------------------
# =========================================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def translate_to_english(text, source_lang_code):
    """Translate Marathi/Hindi text to English before feeding it to the model,
    since the model was trained on English social media text."""
    if source_lang_code == "en" or not TRANSLATION_AVAILABLE:
        return text
    try:
        return GoogleTranslator(source=source_lang_code, target="en").translate(text)
    except Exception as e:
        st.warning(f"Translation failed, using original text instead. ({e})")
        return text

# =========================================================
# ----------------------- MODELS ---------------------------
# =========================================================

@st.cache_resource
def load_svm():
    model = joblib.load('results/SVM/svm_model.joblib')
    vectorizer = joblib.load('results/SVM/tfidf_vectorizer.joblib')
    return model, vectorizer

@st.cache_resource
def load_logreg():
    model = joblib.load('results/LogisticRegression/logreg_model.joblib')
    vectorizer = joblib.load('results/LogisticRegression/tfidf_vectorizer.joblib')
    return model, vectorizer

available_models = []
if os.path.exists('results/SVM/svm_model.joblib'):
    available_models.append("SVM")
if os.path.exists('results/LogisticRegression/logreg_model.joblib'):
    available_models.append("Logistic Regression")

if not available_models:
    st.error("No trained model found. Please run svm.py or logistic_regression.py first.")
    st.stop()

def get_model(model_choice):
    if model_choice == "SVM":
        return load_svm()
    return load_logreg()

def predict_detailed(text, model_choice):
    """Runs prediction and returns everything needed for downstream features
    (category, probabilities/confidence, and the raw vector for XAI)."""
    model, vectorizer = get_model(model_choice)
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    pred_label = model.predict(X)[0]
    category = LABEL_MAP.get(pred_label, f"Unknown ({pred_label})")

    probs_df = None
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            probs_df = pd.DataFrame({
                "Category": [LABEL_MAP[i] for i in range(len(probs))],
                "Score": probs
            }).sort_values("Score", ascending=False)
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X)[0]
            probs_df = pd.DataFrame({
                "Category": [LABEL_MAP[i] for i in range(len(scores))],
                "Score": scores
            }).sort_values("Score", ascending=False)
    except Exception:
        pass

    return {
        "category": category,
        "pred_label": pred_label,
        "probs_df": probs_df,
        "model": model,
        "vectorizer": vectorizer,
        "X": X,
        "cleaned_text": cleaned,
    }

def predict_batch(texts, model_choice):
    model, vectorizer = get_model(model_choice)
    cleaned_posts = [clean_text(t) for t in texts]
    X = vectorizer.transform(cleaned_posts)
    preds = model.predict(X)
    return [LABEL_MAP.get(p, f"Unknown ({p})") for p in preds]

def get_confidence(probs_df, category):
    """Returns a 0-1 confidence estimate for the predicted category,
    working for both predict_proba (already 0-1) and decision_function (raw scores)."""
    if probs_df is None:
        return 0.5
    row = probs_df[probs_df["Category"] == category]
    if row.empty:
        return 0.5
    val = float(row["Score"].values[0])
    scores = probs_df["Score"].values
    looks_like_probability = scores.min() >= 0 and scores.max() <= 1 and abs(scores.sum() - 1) < 0.05
    if looks_like_probability:
        return val
    lo, hi = scores.min(), scores.max()
    if hi == lo:
        return 0.5
    return float((val - lo) / (hi - lo))

# ---------------------------------------------------------
# Risk Meter
# ---------------------------------------------------------
def compute_risk(category, confidence):
    base = RISK_BASE_SCORE.get(category, 50)
    score = base + (confidence - 0.5) * 24
    score = max(0, min(100, score))
    if category == "Suicidal":
        score = max(score, 80)  # never show a low score for suicidal risk
    if score < 30:
        level, color = "Low", "#2ecc71"
    elif score < 55:
        level, color = "Moderate", "#f1c40f"
    elif score < 80:
        level, color = "High", "#e67e22"
    else:
        level, color = "Critical", "#e74c3c"
    return level, round(score, 1), color

def show_risk_gauge(level, score, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={'suffix': "/100"},
        title={'text': f"Mental Health Risk Meter — {level}"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 30], 'color': '#d5f5e3'},
                {'range': [30, 55], 'color': '#fdebd0'},
                {'range': [55, 80], 'color': '#fad7a0'},
                {'range': [80, 100], 'color': '#f5b7b1'},
            ],
        }
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# Explainable AI (XAI) — works for linear models (coef_)
# ---------------------------------------------------------
def explain_prediction(result, top_n=5):
    model = result["model"]
    vectorizer = result["vectorizer"]
    X = result["X"]
    pred_label = result["pred_label"]

    if not hasattr(model, "coef_"):
        return None  # not a linear model, no simple explanation available

    classes = list(model.classes_)
    if pred_label not in classes:
        return None
    class_idx = classes.index(pred_label)
    coef_row = model.coef_[class_idx] if model.coef_.shape[0] > 1 else model.coef_[0]

    feature_names = vectorizer.get_feature_names_out()
    nonzero_idx = X.nonzero()[1]
    contributions = []
    for idx in nonzero_idx:
        weight = coef_row[idx] * X[0, idx]
        if weight > 0:
            contributions.append((feature_names[idx], weight))

    if not contributions:
        return None

    contributions.sort(key=lambda x: x[1], reverse=True)
    top = contributions[:top_n]
    total = sum(w for _, w in top) or 1
    return [(word, round(100 * w / total, 1)) for word, w in top]

def show_explanation(explanation):
    st.markdown("**🔍 Why this prediction? (top contributing words)**")
    if not explanation:
        st.caption("Explanation isn't available for this model / this text had no strongly weighted words.")
        return
    for word, pct in explanation:
        st.markdown(f"- `{word}` (**+{pct}%**)")

# ---------------------------------------------------------
# Emotion breakdown (heuristic keyword-based estimate)
# ---------------------------------------------------------
def compute_emotions(cleaned_text):
    words = cleaned_text.split()
    counts = {emo: 0 for emo in EMOTION_LEXICON}
    for w in words:
        for emo, lexicon in EMOTION_LEXICON.items():
            if w in lexicon:
                counts[emo] += 1
    total = sum(counts.values())
    if total == 0:
        return None
    return {emo: round(100 * c / total, 1) for emo, c in counts.items()}

def show_emotions(emotions):
    st.markdown("**🎭 Emotional tone (approximate, keyword-based)**")
    if not emotions:
        st.caption("Not enough emotion-related keywords detected in this text.")
        return
    emoji_map = {"Joy": "😊", "Sadness": "😢", "Fear": "😨", "Anger": "😡"}
    fig = px.bar(
        x=list(emotions.values()),
        y=[f"{emoji_map[k]} {k}" for k in emotions.keys()],
        orientation="h",
        labels={"x": "Percentage", "y": ""},
        text=[f"{v}%" for v in emotions.values()],
    )
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("⚠️ Heuristic keyword-based estimate — not a clinically validated emotion model.")

# ---------------------------------------------------------
# Toxic language detection
# ---------------------------------------------------------
def check_toxicity(text):
    if not TOXICITY_AVAILABLE:
        return None
    is_toxic = profanity.contains_profanity(text)
    censored = profanity.censor(text) if is_toxic else text
    return is_toxic, censored

def show_toxicity(toxicity_result):
    if toxicity_result is None:
        return
    is_toxic, censored = toxicity_result
    st.markdown("**🚫 Toxic language check**")
    if is_toxic:
        st.warning("Potentially toxic / abusive language detected in this text.")
        st.caption(f"Censored preview: _{censored}_")
    else:
        st.success("No toxic language detected.")

# ---------------------------------------------------------
# OCR — extract text from an uploaded screenshot / image
# ---------------------------------------------------------
def extract_text_from_image(uploaded_image_file):
    if not OCR_AVAILABLE:
        return None, "OCR libraries not installed. Run: pip install pytesseract pillow (and install the Tesseract-OCR engine)."
    try:
        image = Image.open(uploaded_image_file)
        text = pytesseract.image_to_string(image)
        text = text.strip()
        if not text:
            return "", "No readable text was found in this image."
        return text, None
    except Exception as e:
        return None, f"OCR failed: {e}"

# ---------------------------------------------------------
# Social media link analysis — best-effort text extraction from a URL
# ---------------------------------------------------------
def fetch_text_from_url(url):
    if not URL_FETCH_AVAILABLE:
        return None, "requests / beautifulsoup4 not installed."
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; MentalHealthDetectionBot/1.0)"}
        resp = requests.get(url, headers=headers, timeout=8)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        candidates = []
        for meta_name in [("property", "og:description"), ("name", "twitter:description"), ("name", "description")]:
            tag = soup.find("meta", {meta_name[0]: meta_name[1]})
            if tag and tag.get("content"):
                candidates.append(tag["content"].strip())

        paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
        paragraphs = [p for p in paragraphs if len(p) > 20]
        if paragraphs:
            candidates.append(" ".join(paragraphs[:3]))

        text = max(candidates, key=len) if candidates else ""
        if not text:
            return "", ("Couldn't find readable post text on this page. Many social platforms "
                         "(Instagram, X/Twitter, Facebook) render content with JavaScript or require "
                         "login, so public scraping often fails — try pasting the post text directly instead.")
        return text, None
    except Exception as e:
        return None, f"Couldn't fetch this URL: {e}"

# ---------------------------------------------------------
# Shared display helpers
# ---------------------------------------------------------
def show_crisis_alert():
    st.error("⚠️ This post may indicate suicidal risk. Please reach out for help immediately.")
    st.markdown("**Crisis helplines (India):**")
    for name, number in CRISIS_RESOURCES:
        st.markdown(f"- **{name}:** {number}")

def show_chatbot_reply(category):
    with st.chat_message("assistant"):
        st.write(CHATBOT_RESPONSES.get(category, "Thank you for sharing. Take care of yourself."))
        if category == "Suicidal":
            for name, number in CRISIS_RESOURCES:
                st.write(f"📞 {name}: {number}")

def show_suggestions(category):
    st.markdown("**✅ Personalized suggestions**")
    for item in SUGGESTIONS_MAP.get(category, []):
        st.markdown(f"- {item}")
    st.caption("These are general wellbeing pointers, not a substitute for professional care.")

def run_full_analysis(raw_text, lang_code, lang_label, model_choice, source_label, username):
    """Shared pipeline used by Type-a-post, Screenshot-OCR, and Social-media-link tabs."""
    text_for_model = translate_to_english(raw_text, lang_code)
    if lang_code != "en":
        st.caption(f"Translated text used for prediction: _{text_for_model}_")

    result = predict_detailed(text_for_model, model_choice)
    category = result["category"]
    confidence = get_confidence(result["probs_df"], category)
    risk_level, risk_score, risk_color = compute_risk(category, confidence)

    st.success(f"**Predicted Category: {category}**  (confidence ≈ {confidence*100:.0f}%)")

    if result["probs_df"] is not None:
        st.bar_chart(result["probs_df"].set_index("Category"))

    show_risk_gauge(risk_level, risk_score, risk_color)

    col1, col2 = st.columns(2)
    with col1:
        show_explanation(explain_prediction(result))
    with col2:
        show_emotions(compute_emotions(result["cleaned_text"]))

    show_toxicity(check_toxicity(text_for_model))

    if category == "Suicidal":
        show_crisis_alert()

    show_suggestions(category)
    show_chatbot_reply(category)

    if username:
        save_history(username, raw_text, lang_label, category, risk_level, risk_score, source_label)
        st.caption("Saved to your history.")
    else:
        st.caption("Log in from the sidebar to save this to your history and track trends over time.")

# =========================================================
# ------------------------ AUTH UI --------------------------
# =========================================================

if "username" not in st.session_state:
    st.session_state.username = None

def login_sidebar():
    st.sidebar.header("👤 Account")

    if st.session_state.username:
        st.sidebar.success(f"Logged in as **{st.session_state.username}**")
        if st.sidebar.button("Log out"):
            st.session_state.username = None
            st.rerun()
        return

    auth_tab = st.sidebar.radio("Choose action", ["Login", "Register"])
    username = st.sidebar.text_input("Username", key="auth_username")
    password = st.sidebar.text_input("Password", type="password", key="auth_password")

    if auth_tab == "Login":
        if st.sidebar.button("Log in"):
            if verify_user(username, password):
                st.session_state.username = username
                st.rerun()
            else:
                st.sidebar.error("Invalid username or password.")
    else:
        if st.sidebar.button("Create account"):
            if not username or not password:
                st.sidebar.warning("Please enter a username and password.")
            else:
                ok, msg = register_user(username, password)
                if ok:
                    st.sidebar.success(msg)
                else:
                    st.sidebar.error(msg)

    st.sidebar.caption("Logging in lets you track your history and mood trend over time. You can also use the app without logging in.")

login_sidebar()

# =========================================================
# ------------------------- MAIN UI --------------------------
# =========================================================

st.title("🧠 Mental Health Detection from Social Media Posts")
st.write(
    "This tool analyzes social media posts / statements and predicts the likely mental health "
    "category using machine learning models trained on labeled social media text data. "
    "Supports English, Marathi, and Hindi input."
)

model_choice = st.selectbox("Choose a model:", available_models)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "✍️ Type a post", "📁 Upload posts", "🖼️ Upload Screenshot",
    "🔗 Social Media Link", "📊 My History & Trend", "📈 Analytics Dashboard"
])

# ---------------- TAB 1: Single text input ----------------
with tab1:
    lang_choice = st.selectbox("Input language:", list(LANGUAGE_CODES.keys()), key="tab1_lang")
    user_text = st.text_area(
        "Paste or type a social media post / statement:",
        placeholder="Example: I feel so anxious and can't sleep at night, my thoughts keep racing...",
        height=120
    )

    if not TRANSLATION_AVAILABLE and lang_choice != "English":
        st.warning("Translation library not installed. Run: pip install deep-translator")

    if st.button("Predict", type="primary", key="single_predict"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            run_full_analysis(
                user_text, LANGUAGE_CODES[lang_choice], lang_choice,
                model_choice, "Typed post", st.session_state.username
            )

# ---------------- TAB 2: File upload (batch of posts) ----------------
with tab2:
    st.write(
        "Upload a **.csv** file with a column named `post` (or `statement`), "
        "or a **.txt** file with one post per line."
    )

    batch_lang_choice = st.selectbox(
        "Language of the uploaded posts:",
        list(LANGUAGE_CODES.keys()),
        key="batch_lang_choice",
        help="All posts in the file are assumed to be in this language. "
             "Non-English posts are auto-translated to English before prediction."
    )

    if not TRANSLATION_AVAILABLE and batch_lang_choice != "English":
        st.warning("Translation library not installed. Run: pip install deep-translator")

    uploaded_file = st.file_uploader("Upload social media posts", type=["csv", "txt"])

    if uploaded_file is not None:
        posts = []

        if uploaded_file.name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)
            col = None
            for candidate in ["post", "statement", "text"]:
                if candidate in data.columns:
                    col = candidate
                    break
            if col is None:
                st.error("Couldn't find a 'post', 'statement', or 'text' column in this CSV.")
            else:
                posts = data[col].dropna().astype(str).tolist()
        else:  # .txt file
            content = uploaded_file.read().decode("utf-8", errors="ignore")
            posts = [line.strip() for line in content.splitlines() if line.strip()]

        if posts:
            st.info(f"Found {len(posts)} post(s). Click below to run predictions on all of them.")
            if st.button("Predict on uploaded posts", type="primary", key="batch_predict"):
                batch_lang_code = LANGUAGE_CODES[batch_lang_choice]

                if batch_lang_code != "en":
                    with st.spinner(f"Translating {len(posts)} post(s) from {batch_lang_choice} to English..."):
                        posts_for_model = [translate_to_english(p, batch_lang_code) for p in posts]
                else:
                    posts_for_model = posts

                categories = predict_batch(posts_for_model, model_choice)

                results_df = pd.DataFrame({
                    "Post": posts,
                    "Language": [batch_lang_choice] * len(posts),
                    "Predicted Category": categories
                })
                if batch_lang_code != "en":
                    results_df.insert(1, "Translated Text (used for prediction)", posts_for_model)

                st.dataframe(results_df, use_container_width=True)

                st.subheader("Category distribution")
                pie_fig = px.pie(results_df, names="Predicted Category", title="Batch category breakdown")
                st.plotly_chart(pie_fig, use_container_width=True)

                suicidal_count = (results_df["Predicted Category"] == "Suicidal").sum()
                if suicidal_count > 0:
                    st.error(f"⚠️ {suicidal_count} post(s) in this batch were flagged as Suicidal.")
                    show_crisis_alert()

                csv_out = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download results as CSV",
                    data=csv_out,
                    file_name="mental_health_predictions.csv",
                    mime="text/csv"
                )

                if st.session_state.username:
                    for post, cat in zip(posts, categories):
                        risk_level, risk_score, _ = compute_risk(cat, 0.6)
                        save_history(st.session_state.username, post, batch_lang_choice, cat,
                                     risk_level, risk_score, "Batch upload")
                    st.caption("Saved all results to your history.")

# ---------------- TAB 3: Upload Screenshot (OCR) ----------------
with tab3:
    st.write(
        "Upload a **screenshot / image** of a social media post (PNG, JPG). "
        "The app will extract the text using OCR, then run the same prediction pipeline."
    )

    if not OCR_AVAILABLE:
        st.warning("OCR not available. Run: `pip install pytesseract pillow` and install the "
                   "Tesseract-OCR engine (e.g. `sudo apt install tesseract-ocr` on Linux, or the "
                   "Windows/Mac installer from the Tesseract project).")
    else:
        current_cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
        tesseract_found = _shutil.which(current_cmd) or os.path.exists(current_cmd)
        if tesseract_found:
            st.caption(f"✅ Tesseract engine found at: `{current_cmd}`")
        else:
            st.error(
                "⚠️ Tesseract-OCR engine not found on this system. Install it from "
                "https://github.com/UB-Mannheim/tesseract/wiki (Windows) or your OS package "
                "manager (Linux: `sudo apt install tesseract-ocr`, Mac: `brew install tesseract`), "
                "then either restart the app or paste the exact path to `tesseract.exe` below."
            )
            manual_path = st.text_input(
                "Full path to tesseract.exe (only needed if auto-detect failed):",
                placeholder=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                key="manual_tesseract_path"
            )
            if manual_path:
                if os.path.exists(manual_path):
                    pytesseract.pytesseract.tesseract_cmd = manual_path
                    st.success("Path set for this session. Try uploading and predicting now.")
                else:
                    st.error("That path doesn't exist. Double-check it and try again.")

    ocr_lang_choice = st.selectbox("Language of text in the screenshot:", list(LANGUAGE_CODES.keys()), key="ocr_lang")
    uploaded_image = st.file_uploader("Upload screenshot", type=["png", "jpg", "jpeg"], key="ocr_uploader")

    if uploaded_image is not None:
        st.image(uploaded_image, caption="Uploaded screenshot", use_container_width=True)

        if st.button("Extract text & Predict", type="primary", key="ocr_predict"):
            with st.spinner("Reading text from image (OCR)..."):
                extracted_text, error = extract_text_from_image(uploaded_image)

            if error and extracted_text is None:
                st.error(error)
            elif not extracted_text:
                st.warning(error or "No text found in this image.")
            else:
                st.session_state["ocr_extracted_text"] = extracted_text

        if "ocr_extracted_text" in st.session_state:
            st.markdown("**📝 Extracted text:**")
            edited_text = st.text_area("You can edit the extracted text before predicting:",
                                       value=st.session_state["ocr_extracted_text"], height=100, key="ocr_edit_text")
            if st.button("Confirm & Run Prediction", key="ocr_confirm_predict"):
                run_full_analysis(
                    edited_text, LANGUAGE_CODES[ocr_lang_choice], ocr_lang_choice,
                    model_choice, "Screenshot (OCR)", st.session_state.username
                )

# ---------------- TAB 4: Social Media Link Analysis ----------------
with tab4:
    st.write(
        "Paste a **public post/article URL** and the app will try to extract the text and analyze it. "
        "⚠️ Many platforms (Instagram, X/Twitter, Facebook) load content via JavaScript or require "
        "login, so extraction may fail for those — public blogs, news pages, and simple pages work best. "
        "If extraction fails, just copy-paste the post text into the **Type a post** tab instead."
    )

    if not URL_FETCH_AVAILABLE:
        st.warning("URL fetching not available. Run: pip install requests beautifulsoup4")

    link_lang_choice = st.selectbox("Language of the linked content:", list(LANGUAGE_CODES.keys()), key="link_lang")
    post_url = st.text_input("Post / article URL:", placeholder="https://example.com/some-post")

    if st.button("Fetch & Predict", type="primary", key="link_predict"):
        if not post_url.strip():
            st.warning("Please paste a URL first.")
        else:
            with st.spinner("Fetching page content..."):
                fetched_text, error = fetch_text_from_url(post_url.strip())

            if fetched_text is None:
                st.error(error)
            elif not fetched_text:
                st.warning(error)
            else:
                st.markdown("**📝 Extracted text:**")
                st.caption(fetched_text)
                run_full_analysis(
                    fetched_text, LANGUAGE_CODES[link_lang_choice], link_lang_choice,
                    model_choice, f"Link: {post_url.strip()}", st.session_state.username
                )

# ---------------- TAB 5: History & trend ----------------
with tab5:
    if not st.session_state.username:
        st.info("Log in from the sidebar to view your prediction history and mood trend over time.")
    else:
        hist_df = load_history(st.session_state.username)
        if hist_df.empty:
            st.info("No history yet. Make a prediction in one of the other tabs to get started.")
        else:
            st.subheader(f"History for {st.session_state.username}")
            st.dataframe(hist_df, use_container_width=True)

            hist_df["Timestamp_dt"] = pd.to_datetime(hist_df["Timestamp"])
            hist_df["Date"] = hist_df["Timestamp_dt"].dt.date

            st.subheader("📅 Daily mood trend")
            daily = hist_df.groupby(["Date", "Category"]).size().unstack(fill_value=0)
            st.line_chart(daily)

            st.subheader("📆 Weekly mood trend")
            weekly = hist_df.set_index("Timestamp_dt").groupby(
                [pd.Grouper(freq="W"), "Category"]
            ).size().unstack(fill_value=0)
            st.line_chart(weekly)

            st.subheader("🗓️ Monthly mood trend")
            monthly = hist_df.set_index("Timestamp_dt").groupby(
                [pd.Grouper(freq="M"), "Category"]
            ).size().unstack(fill_value=0)
            st.line_chart(monthly)

            st.subheader("🚨 Suicide alert timeline")
            suicidal_hist = hist_df[hist_df["Category"] == "Suicidal"]
            if suicidal_hist.empty:
                st.success("No posts flagged as Suicidal in your history. 🎉")
            else:
                timeline_fig = px.scatter(
                    suicidal_hist, x="Timestamp_dt", y=[1] * len(suicidal_hist),
                    hover_data={"Post": True, "Timestamp_dt": True}, color_discrete_sequence=["red"]
                )
                timeline_fig.update_traces(marker=dict(size=14, symbol="diamond"))
                timeline_fig.update_yaxes(visible=False)
                timeline_fig.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(timeline_fig, use_container_width=True)
                st.warning(f"{len(suicidal_hist)} post(s) in your history were flagged as Suicidal.")
                show_crisis_alert()

# ---------------- TAB 6: Analytics Dashboard ----------------
with tab6:
    if not st.session_state.username:
        st.info("Log in from the sidebar to view your personal analytics dashboard.")
    else:
        hist_df = load_history(st.session_state.username)
        if hist_df.empty:
            st.info("No data yet. Make a few predictions to populate your dashboard.")
        else:
            st.subheader("Category distribution")
            pie_fig = px.pie(hist_df, names="Category", title="Your overall category breakdown", hole=0.35)
            st.plotly_chart(pie_fig, use_container_width=True)

            if "Risk" in hist_df.columns and hist_df["Risk"].notna().any():
                st.subheader("Risk level distribution")
                risk_fig = px.pie(hist_df.dropna(subset=["Risk"]), names="Risk", title="Risk level breakdown",
                                  color="Risk",
                                  color_discrete_map={"Low": "#2ecc71", "Moderate": "#f1c40f",
                                                      "High": "#e67e22", "Critical": "#e74c3c"})
                st.plotly_chart(risk_fig, use_container_width=True)

            if "Source" in hist_df.columns and hist_df["Source"].notna().any():
                st.subheader("Where your entries came from")
                source_counts = hist_df["Source"].fillna("Typed post").value_counts()
                st.bar_chart(source_counts)

st.divider()
st.caption(
    "⚠️ Disclaimer: This is a research/educational project for detecting mental health signals "
    "in social media posts, not a tool for clinical diagnosis. Risk scores, emotion breakdowns, and "
    "explanations are heuristic/model-based estimates, not clinical assessments. If you or someone "
    "you know is struggling, please reach out to a mental health professional or one of the helplines above."
)