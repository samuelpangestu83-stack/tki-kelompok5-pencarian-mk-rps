"""Demo cepat di terminal: python search_cli.py "belajar data engineering" """
import sys
from src.index import load_index
from src.ranking import TfidfModel, BM25Model
idx = load_index()
q = " ".join(sys.argv[1:]) or "belajar machine learning"
for M in (TfidfModel(idx), BM25Model(idx)):
    print(f"\n== {M.name} | query: {q}")
    found = False
    for did, s in M.search(q, k=5):
        if s <= 0:
            continue
        found = True
        print(f"  {s:.4f}  {idx.docs[did]['nama']}")
    if not found:
        print("  (tidak ada dokumen yang cocok)")