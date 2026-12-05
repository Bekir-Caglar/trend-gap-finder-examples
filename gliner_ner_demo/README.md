# Zero-Shot Teknoloji Varlık Çıkarımı Mini Proje (`GLiNER ONNX INT8` + `Alias Bilgi Tabanı`)

## 1. Sıfırdan Nedir ve Neden Yapıyoruz?

**Varlık Çıkarımı (NER — Named Entity Recognition)**, düz bir metnin içindeki özel kavramları bulup etiketleme işidir.
Klasik NER modelleri (`spaCy`, klasik BERT-NER) yalnızca eğitimde gördükleri sabit sınıfları (`PERSON`, `ORG`, `LOC`) tanır; yarın çıkan `MCP`, `FastMCP`, `DuckDB` veya `vLLM` gibi yeni yazılım teknolojilerini tanıyamaz.

**GLiNER (Generalist and Lightweight Model for NER)**, `DeBERTa-v3` tabanlı **Zero-Shot** bir NER modelidir: modeli yeniden eğitmeden (fine-tune yapmadan) çalışma anında verdiğimiz etiket listesine (`programming language`, `framework`, `library`, `database`, `software tool`, `operating system`, `protocol`) göre metindeki yeni teknolojileri yakalar.

**Alias Bilgi Tabanı (Alias KB)** ise GLiNER'ın bulduğu farklı yazımları tek bir kanonik kimlik (`topic_slug`) altında birleştirir:
* `"MCP"`, `"Model Context Protocol"`, `"Anthropic MCP"`, `"FastMCP"` → `model-context-protocol`
* `"PostgreSQL"`, `"Postgres"`, `"psql"`, `"pgvector"` → `postgresql`
* `"K8s"`, `"Kubernetes"` → `kubernetes`

Sözlükte henüz olmayan yepyeni varlıklar **OOV (Out-of-Vocabulary)** olarak işaretlenir ve üretim sisteminde günde bir kez `Qwen3.5` LLM'ine doğrulatılarak sözlüğe eklenir.

---

## 2. En Temelde Nasıl Çalışır? (4 Adım)

1. **Çift Yönlü Kodlama (`DeBERTa-v3`):** Verdiğimiz etiketler ve metin `<<ENT>> framework <<ENT>> database <<SEP>> Metin...` formatında birleştirilip ayrıştırılmış dikkat (disentangled attention) mekanizmasından geçirilir.
2. **Span (Kelime Aralığı) Skorlama:** Metindeki 1–12 kelimelik olası tüm bloklar vektörleştirilir, etiket vektörleriyle nokta çarpım + sigmoid ile `0.0 – 1.0` arası puanlanır. Eşiği (`0.40`) aşanlar çıkarılır.
3. **ONNX Runtime + INT8 Quantization:** Model PyTorch (`FP32`, ~700 MB+) yerine saf C++ çalışan standart `.onnx` grafiğine ve 8-bit tam sayılara (`INT8`, ~183 MB) indirgenir. CPU'daki AVX2 / Apple NEON SIMD komutlarıyla **0 GB GPU VRAM** kullanarak çalışır.
4. **Alias KB & OOV Ayrımı:** Çıkarılan varlıklar $O(1)$ hash tablosuyla `topic_slug`'a bağlanır; eşleşmeyenler OOV kuyruğuna ayrılır.

---

## 3. Hangi Dille Programlanmıştır? Hangi Bilgisayarlarda Çalışır?

| Bileşen | Yazıldığı Dil | Çalışma Ortamı & Donanım |
| :--- | :--- | :--- |
| **`ONNX Runtime`** (inference motoru) | **C++** (AVX2 / AVX-512 / ARM NEON) | **Herhangi bir CPU** (Mac Apple Silicon, Intel/AMD laptop, Linux VPS). **GPU gerekmez (0 VRAM).** |
| **`tokenizers`** (metin parçalama) | **Rust** (Python binding) | Çok çekirdekli CPU |
| **`gliner` & Pipeline kodu** | **Python** | Python 3.12+ |
| **Alias Bilgi Tabanı** | **Python `dict`** (prod'da PostgreSQL + Redis) | `<1 MB` RAM, $O(1)$ lookup |

---

## 4. Kod Mimarisi (`gliner_ner_pipeline.py`)

Pipeline tek bir temiz akış halinde 5 ana yapıdan oluşur:

* **`load_gliner_onnx_int8()`:** Hugging Face Hub'daki tüm multi-GB repoyu indirmek yerine `snapshot_download(..., allow_patterns=...)` ile yalnızca `onnx/model_int8.onnx` (~183 MB) ve tokenizer/config dosyalarını çeker; ardından `GLiNER.from_pretrained(..., load_onnx_model=True, local_files_only=True)` ile CPU üzerinde başlatır.
* **`AliasKnowledgeBase`:** `CANONICAL_ALIAS_KB` sözlüğünden ters indeks (`alias -> topic_slug`) oluşturur. `normalize_key()` metni küçük harfe indirgeyip kenar noktalamalarını temizler; `resolve()` metni $O(1)$ sürede kanonik slug'a çevirir, `NOISE_TERMS` içindeki genel kelimeleri (`app`, `code`, `server`, `api` vb.) eler, eşleşmeyen yeni terimleri `is_oov=True` olarak işaretler.
* **`extract_and_resolve()`:** Tek bir cümlede GLiNER çıkarımını koşturur, gecikmeyi (ms) ölçer, tekrar eden `(span, label)` çiftlerini tekilleştirir ve her varlığı `ExtractedEntity` (immutable dataclass) nesnesine dönüştürür.
* **`evaluate_against_gold()`:** StackOverflowNER veri setindeki insan etiketleriyle (`gold_entities`) esnek eşleşme (case-insensitive / substring) yaparak zero-shot recall oranını hesaplar.
* **`main()`:** İki aşamalı koşum yapar:
  1. `[1/2]` Gerçek `StackOverflowNER` (100 cümle) benchmark'ı + en sık teknolojiler + OOV aday listesi.
  2. `[2/2]` `TR_EN_SHOWCASE_POSTS` (5 TR/EN geliştirici cümlesi) üzerinde çok dilli Alias birleştirme vitrini.
  3. Tüm metrik ve örnekleri `output/ner_report.json` dosyasına yazar.

---

## 5. Ölçülen Çıktılar ve Mühendislik Yorumlaması

### Gerçek Ölçüm Özeti (`threshold=0.40`, Apple Silicon CPU · 0 VRAM)

| Metrik | Ölçülen Değer |
| :--- | :--- |
| **Model** | `onnx-community/gliner_small-v2.1` (`onnx/model_int8.onnx`, 183 MB) |
| **Model Yükleme Süresi** | `1.20 sn` |
| **100 Gerçek StackOverflow Cümlesi** | `2.58 sn` toplam (**`25.8 ms / cümle`**) |
| **Çıkarılan Toplam Varlık** | `83` (`30` Alias KB eşleşti · `53` OOV adayı) |
| **Zero-Shot Recall (Hiç Eğitim Olmadan)** | **`%53.2`** (`67 / 126` gold tech varlık) |

### TR + EN Showcase'den Gerçek Örnekler
* `tr_01` (`36.8 ms`): *"MCP (Model Context Protocol) ile FastAPI sunucusunu Python uzerinde baglarken stdio hatasi aldim."*
  → `MCP` + `Model Context Protocol` ikisi de **`model-context-protocol`** altında tekilleşti; `FastAPI` → `fastapi`, `Python` → `python`.
* `en_01` (`21.3 ms`): *"Migrated our backend from Django and PostgreSQL to FastAPI with pgvector and FastMCP."*
  → `PostgreSQL` + `pgvector` → **`postgresql`**, `FastMCP` → **`model-context-protocol`**, `Django` → `django`, `FastAPI` → `fastapi`.
* `en_02` (`20.7 ms`): *"Running DuckDB and Polars inside a Rust CLI tool — zero Python overhead on Linux."*
  → Sözlükte olmayan **`DuckDB`** ve **`Polars`** otomatik olarak **`OOV(LLM)`** kuyruğuna ayrıldı; `Rust`, `Python`, `Linux` kanonik slug'lara bağlandı.

### Çıktının Dürüst Mühendislik Yorumu
1. **Hız ve Maliyet Hedefin Üzerinde:** `~25.8 ms/cümle` ve `0 VRAM` ile günlük ~8.000 post çok çekirdekli CPU'da ~1 dakikada biter; RTX 5090 tamamen `Qwen3.5` ve `BGE-M3`'e kalır.
2. **Span Tespiti Güçlü, Alt-Etiket (Label) Karışıklığı Var:** `Docker` (`[database, 0.55]`) veya `NextJS` (`[database, 0.52]`) gibi alt sınıf şaşmaları görüldü. **Neden sorun değil?** Çünkü prod mimarisinde kategoriyi GLiNER'ın tahminine bırakmıyoruz; GLiNER yalnızca aday metni (`span`) çıkarıyor, kesin kategori `Alias KB` (`tech_entities`) ve `Qwen3.5` tarafından atanıyor.
3. **Türkçe Kısaltma Boşluğu (`gliner_small` sınırı):** `tr_02` ve `tr_03`'teki `K8s`, `Valkey`, `vLLM` terimleri `gliner_small` (İngilizce ağırlıklı küçük model) tarafından kaçırıldı.
4. **OOV Kuyruğu Gürültüsü:** `django rest framework`, `activex`, `rvm`, `brew` gibi gerçek araçların yanında `view` gibi tekil genel kelimeler de OOV'ye düştü; bu yüzden prod'da frekans kapısı şarttır.
5. **Önemli Teknik Not (Dependency & Export):** Denemelerde `transformers v5`'in DeBERTa fast tokenizer regex'ini bozduğu (`transformers>=4.46.0,<5.0.0` ile sabitlendi) ve `onnx-community/gliner_multi-v2.1` hazır `model_int8.onnx` dosyasının logit'lerinin bozuk olduğu tespit edildi.

---

## 6. Gelecek Planları (Üretime Geçiş Yol Haritası)

1. **Çok Dilli Model & Temiz ONNX Export:**
   * Hazır bozuk topluluk export'u yerine resmi **`urchade/gliner_multi-v2.1`** (`mDeBERTa-v3-base`, Apache 2.0) modelinden kendi temiz ONNX (`FP16` veya yalnızca `MatMul` dinamik INT8) export'umuzu alıp `K8s`, `Valkey`, `vLLM` gibi TR+EN karışık terimlerdeki recall'u yükseltmek.
2. **`Qwen3.5` Silver-Labeling ile 10 Dakikalık Domain Fine-Tune (En Büyük Sıçrama):**
   * On-premise RTX 5090'daki `Qwen3.5-35B-A3B` ile kendi Reddit/X/Medium verimizden **500–1.000 TR+EN yazılım postunu** otomatik etiketleyip `gliner_multi-v2.1`'i ~10 dakika fine-tune etmek.
   * **Hedef:** Zero-shot `%53.2` olan recall'u **`%85–90+`** bandına çekmek ve `Docker → database` tipi alt-etiket hatalarını tamamen ortadan kaldırmak.
3. **OOV Frekans Kapısı & Kendi Kendini Güncelleyen Sözlük:**
   * OOV kuyruğuna düşen her terimi hemen LLM'e sormak yerine, son 24 saatte **en az 3–5 farklı postta geçen** adayları 3 örnek cümleyle günlük batch'te `Qwen3.5`'e doğrulatmak ve onaylananları otomatik `tech_entities` / `entity_aliases` tablolarına yazmak.
4. **Kalıcı Depolama & Pipeline Birleşimi:**
   * Bellek içi `CANONICAL_ALIAS_KB` sözlüğünü PostgreSQL (`tech_entities` + `entity_aliases`) + Redis cache'e taşımak.
   * Bu katmanın ürettiği `topic_slug` etiketlerini doğrudan sonraki halkalara (**`Intent LogReg`** + **`Sliding-Window BERTopic`** + **`Opportunity Score`**) bağlamak.

---

## 7. Dosya Yapısı ve Çalıştırma

* `gliner_ner_pipeline.py` — Ana NER + Alias KB + OOV + Gold Eval akışı.
* `data/stackoverflow_ner_100.json` — [ACL StackOverflowNER (`jeniyat/StackOverflowNER`)](https://github.com/jeniyat/StackOverflowNER) test setinden alınmış 100 gerçek geliştirici cümlesi + gold etiketler.
* `output/ner_report.json` — Koşum metrikleri, kanonik sayımlar, OOV adayları ve örnek tahminler.

```bash
cd examples/gliner_ner_demo

# Varsayılan (100 StackOverflow cümlesi + TR/EN vitrin, threshold=0.40)
uv run python gliner_ner_pipeline.py

# Daha sıkı eşik ile dene (daha yüksek kesinlik)
uv run python gliner_ner_pipeline.py --threshold 0.55

# Daha hızlı kısa test (ilk 30 cümle)
uv run python gliner_ner_pipeline.py --limit 30
```
