import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import string

from flask import Flask, render_template_string, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix, accuracy_score
import io
import base64

nltk.download('stopwords')
from nltk.corpus import stopwords

app = Flask(__name__)

# ---------- PREPROCESS ----------
def preprocess(text):
    text = str(text).lower()
    text = ''.join([c for c in text if c not in string.punctuation])
    words = text.split()
    stop_words = set(stopwords.words('english'))
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

# ---------- LOAD DATA ----------
df = pd.read_csv("dataset.csv", encoding="latin-1")

# Rename columns
df = df.rename(columns={"v1":"label","v2":"message"})
df = df[['label','message']]

# 🔥 CLEAN DATA (IMPORTANT FIX)
df = df.dropna()
df['label'] = df['label'].str.lower().str.strip()
df['message'] = df['message'].str.strip()

# Remove empty rows
df = df[df['label'] != '']
df = df[df['message'] != '']

# Preprocess text
df['message'] = df['message'].apply(preprocess)

# Convert labels
df['label_num'] = df['label'].map({'ham':0,'spam':1})

# Remove invalid labels
df = df.dropna(subset=['label_num'])
df['label_num'] = df['label_num'].astype(int)

# Features & target
X = df['message']
y = df['label_num']

# ---------- VECTOR ----------
vectorizer = TfidfVectorizer()
X_features = vectorizer.fit_transform(X)

# ---------- SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X_features, y, test_size=0.2, random_state=42
)

# ---------- MODELS ----------
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC()
}

results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    y_pred = model.predict(X_test)
    results[name] = accuracy_score(y_test, y_pred)

best_model_name = max(results, key=results.get)
best_model = trained_models[best_model_name]

# ---------- ROUTE ----------
@app.route("/", methods=["GET","POST"])
def home():

    prediction = ""

    if request.method == "POST":
        user_input = request.form["email"]
        processed = preprocess(user_input)
        vec = vectorizer.transform([processed])
        result = best_model.predict(vec)[0]
        prediction = "Spam ❌" if result == 1 else "Not Spam ✅"

    # ---------- ACCURACY GRAPH ----------
    plt.figure(figsize=(6,4))
    names = list(results.keys())
    values = list(results.values())

    bars = plt.bar(names, values)

    # 🔥 SHOW PERCENTAGE ON GRAPH
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval,
                 f"{yval*100:.2f}%",
                 ha='center', va='bottom')

    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    acc_img = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close()

    # ---------- CONFUSION MATRIX ----------
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=['Ham','Spam'],
                yticklabels=['Ham','Spam'])
    plt.title("Confusion Matrix")

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    cm_img = base64.b64encode(buf.getvalue()).decode("utf-8")
    plt.close()

    # ---------- UI ----------
    html = """
    <html>
    <head>
    <title>Email Spam Classifier</title>
    <style>
    body {
        font-family: Arial;
        background: linear-gradient(to right, #1e3c72, #2a5298);
        color: white;
        text-align: center;
    }
    .box {
        background: white;
        color: black;
        padding: 20px;
        margin: 20px auto;
        width: 70%;
        border-radius: 15px;
    }
    textarea {
        width: 300px;
        height: 100px;
    }
    button {
        background: red;
        color: white;
        padding: 10px;
        border: none;
    }
    </style>
    </head>

    <body>

    <h1>📧 Email Spam Classifier</h1>

    <div class="box">
    <h3>Enter Email</h3>
    <form method="POST">
    <textarea name="email" placeholder="Type your message here..."></textarea><br><br>
    <button type="submit">Check</button>
    </form>
    <h2>{{prediction}}</h2>
    </div>

    <div class="box">
    <h3>📊 Model Accuracy</h3>
    <ul>
    {% for model, acc in results.items() %}
    <li>{{model}} : {{(acc*100)|round(2)}}%</li>
    {% endfor %}
    </ul>
    <h4>Best Model: {{best_model_name}}</h4>
    </div>

    <div class="box">
    <h3>📊 Accuracy Graph</h3>
    <img src="data:image/png;base64,{{acc_img}}" />
    </div>

    <div class="box">
    <h3>📉 Confusion Matrix</h3>
    <img src="data:image/png;base64,{{cm_img}}" />
    </div>

    </body>
    </html>
    """

    return render_template_string(html,
        prediction=prediction,
        results=results,
        best_model_name=best_model_name,
        acc_img=acc_img,
        cm_img=cm_img)

if __name__ == "__main__":
    app.run(debug=True)