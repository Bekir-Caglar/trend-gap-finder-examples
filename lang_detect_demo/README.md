# Hibrit Dil Tespiti Mini Proje (`fastText` + `lingua-py`)

**Veri Seti:** [papluca/language-identification (`test.csv`)](https://huggingface.co/datasets/papluca/language-identification/resolve/main/test.csv) — 10.000 gerçek çok dilli metin (20 dil × 500 örnek; Türkçe ve İngilizce dahil) + 16 kısa TR/EN yazılım başlığı testi.

**Model:** Meta `fastText` resmi sıkıştırılmış dil modeli (`lid.176.ftz`, ~916 KB, 176 dil).

## Akış
1. **Ön Temizlik:** URL ve fazla satır sonu/boşluk temizliği.
2. **Aşama 1 – `fastText` (C++):** Uzun ve net metinleri mikrosaniyeler içinde sınıflandırır.
3. **Aşama 2 – `lingua-py` (Rust Fallback):** Metin 60 karakterden kısaysa **veya** `fastText` güven skoru `< 0.85` ise `lingua-py` devreye girer.

## Çalıştırma

```bash
cd examples/lang_detect_demo

# 10.000 çok dilli örnek + 16 kısa TR/EN yazılım başlığı benchmark'ı
uv run python lang_detect_pipeline.py

# Sadece Türkçe + İngilizce alt kümesi (1.000 örnek)
uv run python lang_detect_pipeline.py --tr-en-only

# Daha sıkı fallback eşiği ile dene
uv run python lang_detect_pipeline.py --confidence-threshold 0.92 --short-text-limit 80
```
