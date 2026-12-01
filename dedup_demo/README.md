# Dedup Mini Proje (`xxHash` + `MinHash LSH`)

**Veri Seti:** [AG News (`test.csv`)](https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv) — 7.600 gerçek İngilizce haber (World, Sports, Business, Sci/Tech).

## Akış
1. **Normalizasyon:** Küçük harf, HTML entity temizliği, noktalama ve fazla boşluk temizliği.
2. **Aşama 1 – Exact Dedup (`xxHash` 64-bit):** Birebir aynı metinleri $O(1)$ sürede eler.
3. **Aşama 2 – Near Dedup (`Shingling` + `MinHash` + `LSH`):** Haber ajanslarının (AP, Reuters vb.) ufak değişikliklerle tekrarlanan kopyalarını yakalar ve kesin Jaccard doğrulamasıyla eler.

## Çalıştırma

```bash
cd examples/dedup_demo

# Varsayılan (eşik = 0.65, 128 permütasyon, 3-gram)
uv run python dedup_pipeline.py

# Daha gevşek eşik ile dene (daha fazla benzer haber yakalar)
uv run python dedup_pipeline.py --threshold 0.50

# Sosyal medya eşiği gibi daha sıkı dene
uv run python dedup_pipeline.py --threshold 0.80
```
