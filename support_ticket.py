# SUPPORT TICKET CLASSIFICATION & PRIORITIZATION

import pandas as pd
import re
import nltk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

nltk.download('stopwords')
from nltk.corpus import stopwords

# ---------------- SAMPLE DATA ----------------
data = {
    "ticket_text": [
        "Payment failed but money deducted",
        "App is crashing again and again",
        "I forgot my password",
        "Refund not received urgently",
        "Login issue in my account",
        "Slow application performance",
        "Unable to update my profile",
        "Money deducted twice urgent help",
        "Technical error while using app",
        "Need help with account verification"
    ],
    "category": [
        "Billing",
        "Technical",
        "Account",
        "Billing",
        "Account",
        "Technical",
        "Account",
        "Billing",
        "Technical",
        "Account"
    ]
}

df = pd.DataFrame(data)

# ------------- TEXT CLEANING -------------
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z ]", "", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["clean_text"] = df["ticket_text"].apply(clean_text)

# ------------- TF-IDF ---------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_text"])
y = df["category"]

# ------------- SPLIT DATA -----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------- MODEL ----------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# ------------- EVALUATION -----------------
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# ------------- PRIORITY -------------------
def assign_priority(text):
    if "urgent" in text or "refund" in text:
        return "High"
    elif "slow" in text or "delay" in text:
        return "Medium"
    else:
        return "Low"

# ------------- USER INPUT -----------------
print("\n--- TEST NEW TICKET ---")
ticket = input("Enter ticket text: ")

clean = clean_text(ticket)
vector = vectorizer.transform([clean])

print("\nPredicted Category:", model.predict(vector)[0])
print("Predicted Priority:", assign_priority(clean))
