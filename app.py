"""Antarmuka web sederhana (Flask): cari mata kuliah dari RPS, tampilkan skor tiap model."""
from flask import Flask, render_template, request
from src.index import load_index
from src.ranking import TfidfModel, BM25Model

app = Flask(__name__)
idx = load_index()
MODELS = {"bm25": BM25Model(idx), "tfidf": TfidfModel(idx)}

@app.route("/")
def home():
    q = request.args.get("q", "").strip()
    key = request.args.get("model", "bm25")
    if key not in MODELS:
        key = "bm25"
    results = []
    if q:
        for did, score in MODELS[key].search(q, k=10):
            if score <= 0:
                continue
            d = idx.docs[did]
            results.append({"nama": d["nama"], "skor": round(score, 4),
                            "deskripsi": d["deskripsi"][:300], "sumber": d["sumber"]})
    return render_template("index.html", q=q, key=key, results=results, models=MODELS)

if __name__ == "__main__":
    app.run(debug=True)