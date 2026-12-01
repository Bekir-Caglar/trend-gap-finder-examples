# İki Aşamalı Tekilleştirme (Dedup) Mini Proje (`xxHash` + `MinHash LSH`)

## 1. Sıfırdan Nedir ve Neden Yapıyoruz?

**Tekilleştirme (Deduplication / Dedup)**, farklı kaynaklardan veya tekrar eden API çağrılarından gelen **birebir aynı** ya da **neredeyse aynı (kopya/syndication)** metinleri yakalayıp tek bir olayda birleştirme işlemidir.

Haber ajansları (Reuters, AP, Bloomberg vb.) aynı haberi 30–40 farklı teknoloji sitesine dağıtır; siteler de başlığa sadece `(Reuters)` ekler, bir kelimeyi değiştirir veya HTML entity'leri bozar.

**Yapmasak ne olur?**
* Aynı basın bülteni 40 farklı haber gibi sayılır ve sistemde **sahte trend patlaması (false spike)** oluşur.
* Embedding (`BGE-M3`), NER (`GLiNER`) ve LLM katmanları aynı metni defalarca işleyerek gereksiz CPU/GPU harcar.
* Fırsat Skoru (Opportunity Score) haber gürültüsüyle bozulur.

---

## 2. En Temelde Nasıl Çalışır? (3 Adım)

Her dokümanı diğer tüm dokümanlarla tek tek karşılaştırmak $O(N^2)$ maliyetlidir (10.000 haberde ~50 milyon karşılaştırma). Bunun yerine **iki aşamalı eleme** kullanılır:

1. **Normalizasyon:**
   * Metin küçük harfe çevrilir, HTML kaçış karakterleri (`&amp;`, `#39;`), noktalama işaretleri ve fazla boşluklar temizlenir.
2. **Aşama 1 — Exact Dedup (`xxHash` 64-bit):**
   * Normalize edilmiş metnin 64-bit hızlı hash özeti (`xxh64`) alınır ve bir `set` içinde tutulur.
   * Birebir aynı metinler **$O(1)$ sürede** (mikrosaniyeler içinde) elenir.
   * **Sınırı:** Tek bir harf veya `(Reuters)` eki bile değişse hash tamamen farklı çıkar.
3. **Aşama 2 — Near Dedup (`Shingling` + `MinHash` + `LSH` + Kesin Jaccard):**
   * **Shingling (3-gram):** Metin 3'er kelimelik kayan dilimlere bölünür (`"openai yeni model duyurdu"` → `{"openai yeni model", "yeni model duyurdu"}`). Böylece kelime sırası korunur.
   * **MinHash (128 Permütasyon):** Her dokümanın shingle kümesi 128 farklı hash fonksiyonundan geçirilip minimum değerleri alınarak ~1 KB'lık sabit uzunlukta bir **imzaya** sıkıştırılır. İki imzanın eşleşme oranı, matematiksel olarak **Jaccard benzerliğini** ($|A \cap B| / |A \cup B|$) tahmin eder.
   * **LSH (Locality-Sensitive Hashing):** 128'lik imza bantlara bölünür; benzer imzalar aynı kovalara (bucket) düşer. Böylece $O(N^2)$ karşılaştırma yerine yalnızca aynı kovaya düşen adaylar karşılaştırılır.
   * **Kesin Jaccard Doğrulaması:** LSH olasılıksal olduğu için aday çiftlerin gerçek shingle kümeleri üzerinde kesin Jaccard skoru hesaplanır; eşiği (`0.65` haber / `0.80` sosyal medya) aşanlar elenir.

---

## 3. Hangi Dille Programlanmıştır? Hangi Bilgisayarlarda Çalışır?

| Bileşen | Yazıldığı Dil | Çalışma Ortamı & Donanım |
| :--- | :--- | :--- |
| **`xxhash`** (`xxHash`) | **C** çekirdek + Python binding | **Herhangi bir CPU** (Linux, macOS, Windows, ARM/x86). **GPU gerekmez.** RAM belleği hızında (~10+ GB/sn) hash üretir. |
| **`datasketch`** (`MinHash` / `MinHashLSH`) | **Python + NumPy (C/Fortran)** | **Herhangi bir CPU**, ~50–150 MB RAM. **GPU gerekmez.** |

* **Ölçülen Hız (7.600 haber, standart CPU):**
  * Aşama 1 (`xxHash`): **~70 ms**
  * Aşama 2 (`MinHash LSH`): **~2.8 sn**

---

## 4. Veri Seti ve Dosyalar

* **Veri Seti:** [AG News (`test.csv`)](https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv) — 7.600 gerçek İngilizce haber (World, Sports, Business, Sci/Tech).
* `dedup_pipeline.py` — Normalizasyon, `xxHash` exact dedup, `MinHash LSH` near dedup ve kesin Jaccard doğrulama akışı.
* `data/ag_news_test.csv` — Ham veri seti.
* `output/dedup_report.json` — Metrikler ve yakalanan kopya çiftlerinin raporu.

---

## 5. Çalıştırma

```bash
cd examples/dedup_demo

# Varsayılan (eşik = 0.65, 128 permütasyon, 3-gram)
uv run python dedup_pipeline.py

# Daha gevşek eşik ile dene (daha fazla benzer haber yakalar)
uv run python dedup_pipeline.py --threshold 0.50

# Sosyal medya eşiği gibi daha sıkı dene
uv run python dedup_pipeline.py --threshold 0.80
```

**Örnek Çıktı (`threshold=0.65`):**
* `7.600` haber → `1` exact kopya (`xxHash`) + `21` near kopya (`MinHash LSH`) elendi → `7.578` benzersiz haber.
* Yakalanan gerçek kopya örneği: `"AL Wrap: Ortiz Fuels Red Sox Fire as Blue Jays Go Down (Reuters)"` vs `"AL Wrap: Ortiz Fuels Red Sox Fire as Blue Jays Go Down"` (`Jaccard = 0.8696`).
