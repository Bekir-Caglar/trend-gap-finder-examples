# Hibrit Dil Tespiti Mini Proje (`fastText` + `lingua-py`)

## 1. Sıfırdan Nedir ve Neden Yapıyoruz?

**Dil Tespiti (Language Identification)**, eldeki metnin hangi dilde (`tr`, `en`, `de`, vb.) yazıldığını otomatik olarak belirleme işlemidir.

Trend Gap Finder'ın ana değer önerisi **TR Arbitraj** (globalde İngilizce olarak patlayan ama henüz Türkçe eğitim içeriği olmayan yazılım konularını yakalamak) olduğundan, hem talep (Reddit/X/Haber) hem de arz (YouTube/Medium) tarafında **hangi içeriğin gerçekten Türkçe, hangisinin İngilizce olduğunu** yüksek doğrulukla bilmemiz gerekir.

**Yapmasak ne olur?**
* Türkiye lokasyonundan arama yapıldığında YouTube'un döndürdüğü İngilizce videolar yanlışlıkla "Türkçe eğitim arzı var" diye sayılır; gerçek TR arbitraj fırsatı kaçar.
* `"MCP Python kurulumu"`, `"Next.js 15 App Router rehberi"` gibi yarısı İngilizce teknik terim, yarısı Türkçe olan (code-mixed) kısa başlıklar tek motorla yanlış sınıflandırılır.

---

## 2. En Temelde Nasıl Çalışır? (Hibrit 2 Aşama)

Tek bir model ya çok hızlı olup kısa metinlerde hata yapar (`fastText`), ya da kısa metinlerde çok isabetli olup uzun metinlerde görece yavaş kalır (`lingua-py`). Bu yüzden ikisini **hibrit** birleştiriyoruz:

1. **Ön Temizlik:**
   * URL'ler (`https://...`) ve fazla satır sonları/boşluklar temizlenir (çünkü URL içindeki İngilizce kelimeler Türkçe bir metni İngilizce gibi gösterebilir).
2. **Aşama 1 — `fastText` (Hızlı Ön Filtre):**
   * Meta'nın sıkıştırılmış `lid.176.ftz` (~916 KB, 176 dil) modelini kullanır.
   * Metni **karakter ve kelime n-gram'larına** ayırıp küçük bir lineer sinir ağıyla (embedding ortalaması + softmax) mikrosaniyeler içinde dil ve güven skoru üretir.
   * Metin **60+ karakter** ise **ve** güven skoru **`>= 0.85`** ise sonuç anında kabul edilir (`lingua-py` hiç çağrılmaz).
3. **Aşama 2 — `lingua-py` (Kısa / Belirsiz Metin Fallback):**
   * Metin **60 karakterden kısaysa** (YouTube başlığı, tweet, arama sorgusu) **veya** `fastText` güven skoru **`< 0.85`** ise `lingua-py` devreye girer.
   * `lingua-py`, **kural tabanlı filtreler** (alfabe/özel harfler: `ğ, ş, ı, İ, ö, ü, ç`) + **1–5 uzunluğunda karakter n-gram olasılık modelleri (Naive Bayes)** kullanır. Özellikle kısa ve teknik terim içeren başlıklarda çok yüksek doğruluk verir.

---

## 3. Hangi Dille Programlanmıştır? Hangi Bilgisayarlarda Çalışır?

| Bileşen | Yazıldığı Dil | Çalışma Ortamı & Donanım |
| :--- | :--- | :--- |
| **`fastText`** (`lid.176.ftz`) | **C++** çekirdek + Python binding (`fasttext-wheel`) | **Herhangi bir CPU** (Linux, macOS, Windows, ARM/x86). **GPU gerekmez.** ~916 KB model, ~20–40 MB RAM. |
| **`lingua-py`** (`lingua-language-detector`) | **Rust** çekirdek (`PyO3` Python binding) | **Herhangi bir CPU**, **GPU gerekmez.** Yüklenen dil sayısına göre ~50–250 MB RAM (yalnızca hedef dillerle çalıştırılırsa çok hafif). |

* **Hız:** `fastText` uzun metinlerin büyük çoğunluğunu mikrosaniyeler içinde çözdüğü için hibrit akış hem **CPU'da çok hızlı** çalışır hem de kısa başlıklarda `lingua-py` hassasiyetini korur.

---

## 4. Veri Seti ve Dosyalar

* **Veri Seti:** [papluca/language-identification (`test.csv`)](https://huggingface.co/datasets/papluca/language-identification/resolve/main/test.csv) — 10.000 gerçek çok dilli metin (20 dil × 500 örnek; Türkçe ve İngilizce dahil) + 16 zorlu kısa/code-mixed TR/EN yazılım başlığı testi (`"MCP Python kurulumu"`, `"uv package manager nedir?"` vb.).
* **Model:** `models/lid.176.ftz` — Meta `fastText` resmi sıkıştırılmış dil modeli (~916 KB).
* `lang_detect_pipeline.py` — `fastText` tek başına, `lingua-py` tek başına ve hibrit akışın hız + doğruluk karşılaştırması.
* `output/lang_detect_report.json` — Benchmark sonuç raporu.

---

## 5. Çalıştırma

```bash
cd examples/lang_detect_demo

# 10.000 çok dilli örnek + 16 kısa TR/EN yazılım başlığı benchmark'ı
uv run python lang_detect_pipeline.py

# Sadece Türkçe + İngilizce alt kümesi (1.000 örnek)
uv run python lang_detect_pipeline.py --tr-en-only

# Daha sıkı fallback eşiği ile dene
uv run python lang_detect_pipeline.py --confidence-threshold 0.92 --short-text-limit 80
```
