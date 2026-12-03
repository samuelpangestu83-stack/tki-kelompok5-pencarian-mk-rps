"""Dua model ranking dari nol: TF-IDF (VSM, cosine) dan BM25F-sederhana.
Bobot field dipakai untuk menggabungkan tf antar field."""
import math
from collections import defaultdict
from .preprocess import preprocess_query

FIELD_WEIGHTS = {"nama": 3.0, "deskripsi": 2.0, "cpmk": 2.0, "pokok_bahasan": 1.0}

def weighted_tf(postings_for_doc, weights):
    return sum(weights[f] * tf for f, tf in postings_for_doc.items())

def weighted_len(doc_len, weights):
    return sum(weights[f] * l for f, l in doc_len.items())

class TfidfModel:
    name = "TF-IDF (cosine)"
    def __init__(self, idx, weights=FIELD_WEIGHTS):
        self.idx, self.w = idx, weights
        self.norm = defaultdict(float)
        for term, plist in idx.index.items():
            idf = self.idf(term)
            for did, fl in plist.items():
                self.norm[did] += ((1 + math.log10(weighted_tf(fl, self.w))) * idf) ** 2
        self.norm = {d: math.sqrt(v) or 1.0 for d, v in self.norm.items()}

    def idf(self, term):
        return math.log10(self.idx.N / self.idx.df(term)) if self.idx.df(term) else 0.0

    def search(self, query, k=10):
        q_terms = preprocess_query(query)
        qtf = defaultdict(int)
        for t in q_terms: qtf[t] += 1
        scores = defaultdict(float)
        qnorm = 0.0
        for t, c in qtf.items():
            idf = self.idf(t)
            wq = (1 + math.log10(c)) * idf
            qnorm += wq ** 2
            for did, fl in self.idx.postings(t).items():
                wd = (1 + math.log10(weighted_tf(fl, self.w))) * idf
                scores[did] += wq * wd
        qnorm = math.sqrt(qnorm) or 1.0
        ranked = sorted(((s / (self.norm[d] * qnorm), d) for d, s in scores.items()), reverse=True)
        return [(d, s) for s, d in ranked[:k]]

class BM25Model:
    name = "BM25"
    def __init__(self, idx, weights=FIELD_WEIGHTS, k1=1.5, b=0.75):
        self.idx, self.w, self.k1, self.b = idx, weights, k1, b
        self.len = {d: weighted_len(l, weights) for d, l in idx.doc_len.items()}
        self.avg = sum(self.len.values()) / max(len(self.len), 1)

    def idf(self, term):
        n = self.idx.df(term)
        return math.log(1 + (self.idx.N - n + 0.5) / (n + 0.5))

    def search(self, query, k=10):
        scores = defaultdict(float)
        for t in set(preprocess_query(query)):
            idf = self.idf(t)
            for did, fl in self.idx.postings(t).items():
                tf = weighted_tf(fl, self.w)
                denom = tf + self.k1 * (1 - self.b + self.b * self.len[did] / self.avg)
                scores[did] += idf * tf * (self.k1 + 1) / denom
        ranked = sorted(((s, d) for d, s in scores.items()), reverse=True)
        return [(d, s) for s, d in ranked[:k]]