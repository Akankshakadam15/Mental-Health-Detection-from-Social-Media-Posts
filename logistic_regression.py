import pandas as pd
import re
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# 1. Load dataset
df = pd.read_csv('data.csv')
df = df.dropna(subset=['statement']).reset_index(drop=True)
df['statement'] = df['statement'].astype(str)

# 2. Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df['cleaned'] = df['statement'].apply(clean_text)

# 3. Encode labels
label_encoder = LabelEncoder()
df['label_encoded'] = label_encoder.fit_transform(df['status'])

# 4. Split data (same split as SVM/LSTM for fair comparison)
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['cleaned'], df['label_encoded'], test_size=0.3, random_state=42
)

# 5. TF-IDF vectorization
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train = vectorizer.fit_transform(train_texts)
X_val = vectorizer.transform(val_texts)

# 6. Train Logistic Regression
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, train_labels)

# 7. Predict and evaluate
preds = model.predict(X_val)
val_acc = accuracy_score(val_labels, preds)
print(f"Validation Accuracy: {val_acc:.4f}")

# 8. Save predictions
df_preds = pd.DataFrame({
    'true_label': val_labels,
    'predicted_label': preds
})
df_preds.to_csv('preds/val_predictions_logreg.csv', index=False)
print(df_preds.head())

# 9. Save model
os.makedirs('results/LogisticRegression', exist_ok=True)
joblib.dump(model, 'results/LogisticRegression/logreg_model.joblib')
joblib.dump(vectorizer, 'results/LogisticRegression/tfidf_vectorizer.joblib')