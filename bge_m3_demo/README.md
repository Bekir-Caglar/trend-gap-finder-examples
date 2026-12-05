# Çok Dilli Dense + Sparse Embedding Mini Proje (`BAAI/bge-m3`)

## 1. Sıfırdan Nedir ve Neden Yapıyoruz?

**Embedding (Metin Gömme)**, insan dilindeki metinleri bilgisayarların matematiksel olarak karşılaştırabileceği **sayı dizilerine (vektörlere)** çevirme işlemidir. Anlamca yakın iki cümle — farklı kelimelerle hatta **farklı dillerde (TR ↔ EN)** yazılmış olsalar bile — bu vektör uzayında birbirine yakın noktalara düşer.

**`BAAI/bge-m3`** (Beijing Academy of Artificial Intelligence — **M3**: **M**ulti-Linguality, **M**ulti-Functionality, **M**ulti-Granularity) tek bir ileri geçişte (forward pass) hem **Dense (anlamsal)** hem de **Sparse (kelime/terim ağırlıklı)** vektör üretebilen 568M parametreli açık kaynaklı bir Transformer (XLM-RoBERTa tabanlı) modeldir.

**Trend Gap Finder'da neden kritik?**
* **TR ↔ EN Çapraz Dil:** Türkçe bir kavramla İngilizce Reddit/Stack Overflow tartışmalarını aynı uzayda eşleştirir.
* **Teknik Terim Hassasiyeti (Sparse):** Yazılım dünyasındaki `Npgsql`, `42601`, `post_save`, `uv`, `MCP` gibi kısa/nadir teknik terimler klasik dense vektörlerde bulanıklaşabilir; Sparse başlığı bu terimlere yüksek ağırlık vererek tam eşleşmeyi korur.
* **Tek Hesaplama, Çoklu Kullanım:** Üretilen vektörler hem **Intent Sınıflandırıcı**, hem **BERTopic**, hem de **pgvector** semantik aramada ortak kullanılır.

---

## 2. En Temelde Nasıl Çalışır? (Adım Adım)

1. **Tokenization (`SentencePiece`, 250.002 kelime dağarcığı):** Metin alt-kelime (subword) parçalarına ve sayısal ID'lere bölünür (`<s> ... </s>`).
2. **Transformer Encoder (`XLM-RoBERTa-large`, 24 katman, 1024 gizli boyut):** Her token, cümlenin geri kalanındaki tüm tokenlarla *Self-Attention* üzerinden bağlam alışverişi yapar; çıktı `[T, 1024]` boyutunda bir matristir.
3. **Dense Başlığı (`CLS` + L2 Normalizasyon):** İlk özel token olan `<s>` (CLS) vektörü (`1024` boyut) alınıp birim uzunluğa normalize edilir. İki metnin anlamsal benzerliği basitçe **nokta çarpımı (Cosine Similarity)** ile ölçülür.
4. **Sparse Başlığı (`sparse_linear.pt` → `ReLU`):** Her token'ın `1024` boyutlu vektörü tek bir lineer katmandan (`1024 → 1`) ve `ReLU`'dan geçirilerek o token'ın **öğrenilmiş önem ağırlığı** hesaplanır. Dolgu kelimeleri (`the`, `how`, `to`) `~0` alırken teknik terimler (`Npgsql`, `42601`, `pyspark`) yüksek ağırlık alır.
5. **Hibrit Skorlama:** `0.7 × Dense + 0.3 × Sparse_norm` birleşimi hem anlamı hem kesin teknik terimleri yakalar.

---

## 3. Hangi Dille Programlanmıştır? Hangi Bilgisayarlarda Çalışır?

| Bileşen | Yazıldığı Dil | Çalışma Ortamı & Donanım |
| :--- | :--- | :--- |
| **PyTorch (`torch`)** | **C++ / CUDA / Metal (MPS)** çekirdek + Python API | NVIDIA GPU (**CUDA**), Apple Silicon (**MPS** — M1/M2/M3/M4), veya standart **CPU** (x86/ARM). |
| **Transformers & SentencePiece** | **Python + C++** (`SentencePiece` tokenizer) | Linux, macOS, Windows. |
| **Üretim Servisi (`Infinity` / `HF TEI`)** | **Rust** (`HF TEI`) veya **Python/C++** (`Infinity`, ONNX/TensorRT) | RTX 5090 (FP16, ~2.2 GB VRAM): günde 8.000 post **~15 sn**. Apple Silicon 8 GB RAM (MPS FP16): ~1.2 GB bellek ile rahatça çalışır. |

---

## 4. Veri Seti ve Dosyalar

* **Veri Seti:** [pacovaldez/stackoverflow-questions (`test` split, ilk 200 soru)](https://huggingface.co/datasets/pacovaldez/stackoverflow-questions) — Gerçek Stack Overflow yazılım geliştirici soruları (`title` + `body_snippet`).
* `bge_m3_pipeline.py` — Saf PyTorch ile `BAAI/bge-m3` Dense + Sparse çıkarımı, Sparse Token X-Ray ve 4 senaryolu benchmark (TR→EN, Sıfır Kelime Örtüşmesi, Kesin Hata Kodu, Code-Mixed Hybrid).
* `data/stackoverflow_questions_200.csv` — 200 gerçek Stack Overflow sorusu.
* `output/bge_m3_report.json` — Hız, donanım ve 4 senaryo benchmark raporu.

---

## 5. Çalıştırma

```bash
cd examples/bge_m3_demo

# 4 senaryolu benchmark (ilk çalıştırmada BAAI/bge-m3 modelini indirir)
uv run python bge_m3_pipeline.py

# Kendi Türkçe veya İngilizce sorgunla dene
uv run python bge_m3_pipeline.py --query "SQL Server tablo guncellenince trigger nasil yazilir?"

# Yalnızca CPU'da test etmek istersen
uv run python bge_m3_pipeline.py --device cpu --limit 50
```
