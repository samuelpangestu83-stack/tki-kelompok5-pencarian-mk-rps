"""Pre-processing: case folding, tokenisasi, stopword removal, stemming (Sastrawi),
serta pembersihan frasa pengantar dan ekspansi sinonim untuk kueri."""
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



QUERY_STOPWORDS = {
    "saya", "aku", "mau", "ingin", "pengen", "belajar", "mempelajari",
    "pelajari", "soal", "tentang", "mengenai", "terkait", "bidang",
    "menguasai", "kuasai", "bisa", "cara", "materi", "matkul",
    "menemukan", "mencari", "cari", "temukan", "bagaimana", "sering", "dibeli",
    # tambahan: kata kerja umum yang di-stem jadi kata ambigu (mis. memperbaiki -> baik)
    "memperbaiki", "memperbarui", "membuat", "apa", "perlu", "supaya", "agar",
}

SYNONYMS = {
    # keamanan
    "cybersecurity": ["keamanan", "siber", "security", "forensik"],
    "cyber": ["siber", "keamanan"],
    # AI / ML
    "ai": ["kecerdasan", "buatan"],
    "ml": ["machine", "learning", "pembelajaran", "mesin"],
    # data mining
    "mengelompokkan": ["clustering", "klaster", "klasterisasi"],
    "pengelompokan": ["clustering", "klaster", "klasterisasi"],
    "dibeli": ["asosiasi", "association"],
    "bersamaan": ["asosiasi", "association", "pola"],
    # basis data
    "database": ["basis", "data"],
    "tabel": ["basis", "data", "normalisasi"],
    "sql": ["basis", "data", "query"],
    # citra / visi komputer
    "gambar": ["citra"],
    "foto": ["citra", "gambar"],
    "buram": ["citra", "filtering"],
    "objek": ["segmentasi", "citra"],
    # komputasi awan
    "cloud": ["komputasi", "awan"],
    "kontainer": ["komputasi", "awan"],
    "iaas": ["komputasi", "awan"],
    "paas": ["komputasi", "awan"],
    "saas": ["komputasi", "awan"],
    # mobile
    "ponsel": ["bergerak", "mobile", "android"],
    "android": ["bergerak", "mobile"],
    # temu kembali informasi
    "pencari": ["temu", "kembali", "informasi", "search", "engine"],
    "pencarian": ["temu", "kembali", "informasi", "search", "engine"],
    "mengurutkan": ["ranking", "peringkat"],
    # kecerdasan buatan (RPS memakai ejaan "heuristik" dan "heuristic")
    "heuristik": ["heuristic"],
    # rekayasa perangkat lunak
    "kebutuhan": ["requirement"],
    # web
    "situs": ["web"],
    # forensik
    "insiden": ["forensik"],
    "bukti": ["forensik"],
    # kewirausahaan
    "bisnis": ["technopreneurship", "wirausaha"],
    "usaha": ["technopreneurship", "wirausaha"],
}


def preprocess_query(text):
    toks = [t for t in tokenize(text) if t not in QUERY_STOPWORDS]
    expanded = []
    for t in toks:
        expanded.append(t)
        expanded.extend(SYNONYMS.get(t, []))
    return preprocess(" ".join(expanded))
