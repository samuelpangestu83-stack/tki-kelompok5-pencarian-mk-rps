"""Inverted index buatan sendiri, field-aware.

Struktur: index[term][doc_id][field] = tf
Disimpan juga panjang tiap field per dokumen (untuk normalisasi BM25).
"""
import json
from collections import defaultdict
from .preprocess import preprocess

FIELDS = ["nama", "deskripsi", "cpmk", "pokok_bahasan"]

class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self.doc_len = {}      # doc_id -> {field: jumlah token}
        self.docs = {}         # doc_id -> metadata dokumen
        self.N = 0

    def add(self, doc):
        did = doc["id"]
        self.docs[did] = doc
        self.doc_len[did] = {}
        for f in FIELDS:
            toks = preprocess(doc.get(f, ""))
            self.doc_len[did][f] = len(toks)
            for t in toks:
                self.index[t][did][f] += 1
        self.N += 1

    def build(self, docs):
        for d in docs:
            self.add(d)
        return self

    def df(self, term):
        return len(self.index.get(term, {}))

    def postings(self, term):
        return self.index.get(term, {})

    def save_stats(self, path):
        json.dump({"N": self.N, "vocab": len(self.index)}, open(path, "w"))

EXCLUDE = {  # MKU non-STI dan duplikat; sesuaikan
    "Pai", "Pancasila", "Pendidikan Pancasila", "Pendidikan Agama Hindu",
    "Pendidikan Agama Islam", "Pendidikan Agama Katolik",
    "Pendidikan Agama Kristen Protestan", "Pendidikan Kewarganegaraan",
    "Bahasa Indonesia", "Bahasa Inggris", "Wawasan Pendidikan",
    "Forensik It",   # pilih salah satu dari Forensik It/Ti setelah bandingkan isinya
}

def load_index(path="data/processed/courses.json", exclude=EXCLUDE):
    docs = [d for d in json.load(open(path, encoding="utf-8")) if d["nama"] not in exclude]
    return InvertedIndex().build(docs)
