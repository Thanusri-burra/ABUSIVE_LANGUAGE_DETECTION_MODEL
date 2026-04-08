import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ------------------ LOAD DATASET ------------------

df = pd.read_csv("train.csv")

# Combine all toxic labels into one
df["abusive"] = df[
    ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
].max(axis=1)

# ------------------ ADD CUSTOM DATA ------------------

custom_data = pd.DataFrame({
    "comment_text": [
        "waste fellow",
    "you are useless",
    "bloody idiot",
    "stupid fellow",
    "shut up idiot",
    "i will kill you",
    "you are trash",
    "idiotic behaviour"
    ],
    "abusive": [1, 1, 1, 1, 1, 1, 1, 1]
})

# Merge with original dataset
df = pd.concat([df, custom_data], ignore_index=True)

# ------------------ FEATURES & LABELS ------------------

X = df["comment_text"]
y = df["abusive"]

# ------------------ TRAIN TEST SPLIT ------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------ VECTORIZATION ------------------

abuse_vectoriser = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_vec = abuse_vectoriser.fit_transform(X_train)
X_test_vec = abuse_vectoriser.transform(X_test)

# ------------------ MODEL TRAINING ------------------

model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

# ------------------ EVALUATION ------------------

y_pred = model.predict(X_test_vec)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

# ------------------ SAVE MODEL ------------------

pickle.dump(model, open("abusive_model.pkl", "wb"))
pickle.dump(abuse_vectoriser, open("abuse_vectoriser.pkl", "wb"))

print("\n✅ Model and vectorizer saved successfully!")

# ------------------ MANUAL TEST ------------------

while True:
    text = input("\nEnter a sentence (or type 'exit'): ")

    if text.lower() == "exit":
        break

    vec = abuse_vectoriser.transform([text])
    result = model.predict(vec)[0]

    if result == 1:
        print("⚠️ Abusive")
    else:
        print("✅ Normal")