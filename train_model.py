import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
print("Loading dataset...")
df = pd.read_csv("IMDB Dataset.csv")
df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})
X = df["review"]
y = df["sentiment"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB()
}
results = []
best_model = None
best_accuracy = 0
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_tfidf, y_train)
    predictions = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, predictions)
    results.append([name, round(accuracy, 4)])
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
metrics_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy"]
)
metrics_df.to_csv(
    "model_metrics.csv",
    index=False
)
joblib.dump(best_model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print(metrics_df)
print(f"Best Accuracy: {best_accuracy:.4f}")
print("Files Generated:")
print("model.pkl")
print("vectorizer.pkl")
print("model_metrics.csv")