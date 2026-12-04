from src.index import load_index
from src.ranking import TfidfModel, BM25Model

K = 5

QUERIES = [
    ("Q01", "Saya ingin merancang tabel supaya data pelanggan tidak berulang."),
    ("Q02", "Bagaimana cara mengambil dan memperbarui data dengan SQL?"),
    ("Q03", "Saya ingin mengelompokkan pelanggan berdasarkan pola belanjanya."),
    ("Q04", "Bagaimana menemukan produk yang sering dibeli bersamaan?"),
    ("Q05", "Saya ingin membuat program yang mencari solusi dengan heuristik."),
    ("Q06", "Bagaimana cara memperbaiki kualitas gambar yang buram?"),
    ("Q07", "Saya ingin memisahkan objek dari latar belakang foto."),
    ("Q08", "Bagaimana membuat mesin pencari yang mengurutkan dokumen?"),
    ("Q09", "Saya ingin menilai apakah hasil pencarian cocok dengan kata kunci."),
    ("Q10", "Saya ingin membuat situs dinamis yang menyimpan data pengguna."),
    ("Q11", "Bagaimana membangun aplikasi web menggunakan Laravel?"),
    ("Q12", "Saya ingin aplikasi ponsel saya bisa mengambil data dari web service."),
    ("Q13", "Bagaimana merancang pengujian sebelum perangkat lunak dirilis?"),
    ("Q14", "Saya ingin mengelola perubahan kebutuhan saat mengembangkan aplikasi."),
    ("Q15", "Apa yang perlu saya pelajari untuk menjalankan aplikasi dalam kontainer?"),
    ("Q16", "Saya ingin memahami kapan harus memakai IaaS, PaaS, atau SaaS."),
    ("Q17", "Bagaimana menyalin bukti digital untuk menyelidiki sebuah insiden?"),
    ("Q18", "Saya ingin menganalisis jejak insiden pada jaringan komputer."),
    ("Q19", "Bagaimana menilai peluang usaha dari sebuah ide aplikasi?"),
    ("Q20", "Saya ingin menyusun rencana bisnis dan strategi pemasaran produk digital."),
]


def top(model, query):
    return [(idx.docs[d]["nama"], s) for d, s in model.search(query, k=K) if s > 0]


def cell(hasil, i):
    return f"{hasil[i][0]} ({hasil[i][1]:.3f})" if i < len(hasil) else "-"


idx = load_index()
bm25, tfidf = BM25Model(idx), TfidfModel(idx)

lines = [f"# Hasil {len(QUERIES)} kueri uji (top-{K})", "",
         f"Korpus: {idx.N} dokumen. Skor TF-IDF (cosine) dan BM25 tidak dapat dibandingkan "
         "langsung antarmodel; yang dibandingkan adalah urutannya.", ""]

for qid, q in QUERIES:
    b, t = top(bm25, q), top(tfidf, q)
    lines += [f"## {qid}. {q}", "",
              "| Peringkat | BM25 | TF-IDF (cosine) |", "|---|---|---|"]
    lines += [f"| {i + 1} | {cell(b, i)} | {cell(t, i)} |" for i in range(K)]
    lines.append("")
    print(f"{qid}  BM25: {b[0][0] if b else '-':32}  TF-IDF: {t[0][0] if t else '-'}")

with open("hasil_query.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("\nTersimpan: hasil_query.md")