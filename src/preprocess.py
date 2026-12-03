"""Pre-processing: case folding, tokenisasi, stopword removal, stemming (Sastrawi)."""
import re
from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

_stemmer = StemmerFactory().create_stemmer()
STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) | {
    "mahasiswa", "mampu", "mata", "kuliah", "pertemuan", "minggu", "sub", "cpmk",
}

@lru_cache(maxsize=None)
def _stem(tok):
    return _stemmer.stem(tok)

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # buang tanda baca/simbol
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    return normalize(text).split()

def preprocess(text):
    toks = [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1 and not t.isdigit()]
    return [_stem(t) for t in toks]

QUERY_STOPWORDS = {"saya", "aku", "mau", "ingin", "pengen", "belajar", "mempelajari",
                   "pelajari", "soal", "tentang", "mengenai", "terkait", "bidang",
                   "menguasai", "kuasai", "bisa", "cara", "materi", "matkul"
                   "menemukan", "mencari", "cari", "temukan", "bagaimana", "sering", "dibeli"}

SYNONYMS = {
    "cybersecurity": ["keamanan", "siber", "security", "forensik"],
    "cyber": ["siber", "keamanan"],
    "ai": ["kecerdasan", "buatan"],
    "ml": ["machine", "learning", "pembelajaran", "mesin"],
    "mengelompokkan": ["clustering", "klaster", "klasterisasi"],
    "pengelompokan": ["clustering", "klaster", "klasterisasi"],
    "dibeli": ["asosiasi", "association"],
    "bersamaan": ["asosiasi", "association", "pola"], 
}

def preprocess_query(text):
    toks = [t for t in tokenize(text) if t not in QUERY_STOPWORDS]
    expanded = []
    for t in toks:
        expanded.append(t)
        expanded.extend(SYNONYMS.get(t, []))
    return preprocess(" ".join(expanded))