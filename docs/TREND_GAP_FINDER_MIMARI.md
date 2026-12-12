# Trend Gap Finder — Yazılım Mimarisi

> Proje tanımı için bkz. `TREND_GAP_FINDER_PROJE_TANIMI.md`. Bu doküman sistemin nasıl kurulacağını tanımlar.
> Veri kaynakları: Reddit, NewsAPI, SerpApi, Medium, X, GNews, Mediastack. LLM: yerelde çalışan **Qwen3.5-35B-A3B**.

---

## 1. Yaklaşım

Tek bir Python paketi olarak kurulan **modüler monolit**. Mikroservise gerek yok: ekip küçük, veri hacmi orta seviyede ve işler zamanlanmış batch olarak çalışıyor. Modül sınırları net tutulur, ileride gerekirse bir modül ayrı servise çıkarılabilir.

**Temel kurallar:**

1. **Önce ham veri, sonra işleme.** Her API yanıtı önce değiştirilmeden diske yazılır. Sonraki tüm adımlar bu arşivden yeniden üretilebilir. Parser'da bir hata çıkarsa API kotası harcamadan veri yeniden işlenir.
2. **Her iş idempotent ve tarih bölümlü.** Örneğin `tgf aggregate --date 2026-12-12` iki kez çalışsa sonuç aynı kalır.
3. **Kotalar merkezi yönetilir.** Hiçbir modül API'yi doğrudan çağırmaz, her çağrı `QuotaManager` üzerinden geçer.
4. **LLM bir arayüzün arkasında durur.** Model, sunucu ve endpoint config ile değişir; kod modele bağımlı değildir.
5. **Her kararın izi tutulur.** LLM kararları, skor bileşenleri ve insan onayları veritabanında saklanır.

---

## 2. Genel Yapı

```
            ┌──────────── Zamanlayıcı (cron → sonra Prefect) ────────────┐
            ▼                                                            ▼
  DISCOVER (keşif)     PROBE (doğrulama)                        REPORT (haftalık)
     │                     ▲                                         ▲
     ▼                     │                                         │
 Ham arşiv  ──►  Normalize ──► Varlık çıkarımı ──► Sinyal ──► Trend ──► Fırsat skoru
 (JSONL.gz)       (document)    (mention/entity)   (daily)    (stage)    + müfredat
                                       │                                    │
                                       ▼                                    │
                              Onay kuyruğu ◄──── Qwen3.5 (yerel LLM) ───────┘
                                       │
                    PostgreSQL ◄───────┴──────► Streamlit dashboard
```

---

## 3. Paket Yapısı

```
trend_gap_finder/
├── core/            config, logging, db (SQLAlchemy), quota, http_client
├── sources/         her API için bir adapter
│   ├── base.py      SourceAdapter: discover(since) / probe(entity, terms)
│   └── reddit.py  newsapi.py  serpapi.py  medium.py  x.py  gnews.py  mediastack.py
├── ingest/          ham arşiv yazıcı, normalize → document, dedup, dil tespiti
├── llm/             LLMClient arayüzü, Qwen backend, mock backend, prompt şablonları, önbellek
├── entities/        registry (CRUD + alias), matcher, candidate extractor, resolver
├── signals/         günlük metrik üretimi (aggregate)
├── trends/          yenilik, hız, ivme, teyit, aşama etiketleme
├── probe/           eşiği geçen adaylar için doğrulama planı + bütçe dağıtımı
├── scoring/         fırsat skoru, gerekçe metni, müfredat çıkarımı
├── pipelines/       uçtan uca işler (daily_discover, daily_probe, weekly_report)
├── dashboard/       Streamlit (fırsat listesi, teknoloji kartı, onay kuyruğu)
└── cli.py           tgf discover|extract|aggregate|detect|probe|score|report
```

---

## 4. Kaynak Katmanı

### 4.1 Sözleşme

```python
class SourceAdapter(ABC):
    name: str
    def discover(self, since: datetime) -> Iterable[RawRecord]: ...          # sorgusuz akış
    def probe(self, entity: Entity, terms: SearchTerms) -> Iterable[RawRecord | Metric]: ...
    def cost(self, op: str) -> int: ...                                       # QuotaManager için
```

Ortak HTTP katmanı (`core/http_client`) şunları sağlar: yeniden deneme (429/5xx, üstel bekleme + jitter), zaman aşımı, loglarda gizli anahtar maskeleme ve **fixture modu**. Fixture modunda ham arşivden kayıtlı yanıtlar oynatılır; testler ve geliştirme API'siz yapılabilir.

### 4.2 Kaynakların iki moddaki kullanımı

| Kaynak | `discover` (sorgusuz) | `probe` (aday için) |
|---|---|---|
| Reddit | subreddit `/new`, `/rising`, popüler yorumlar | `search`: bahsedilme sayısı, sancı yorumları |
| NewsAPI | seçili teknik domain akışı | `q` ile günlük haber sayısı |
| Mediastack | teknoloji akışı (sadece EN) | `keywords` |
| Medium | kök etiketlerde `topfeeds/new` | `tag` istatistiği, TR/EN makale arzı |
| SerpApi | `trending_now`, kök terimlerin `related_queries` (rising) | Trends global/TR, YouTube EN/TR, kurs araması, autocomplete TR |
| GNews | `lang=tr` teknoloji akışı | EN/TR arama |
| X | — (kota dar) | hedefli arama: hız, etkileşim, şikâyetler |

---

## 5. Veri Modeli (PostgreSQL)

| Tablo | İçerik |
|---|---|
| `raw_fetch` | kaynak, endpoint, parametreler, arşiv dosya yolu, maliyet, zaman |
| `document` | normalize metin, dil, yayın tarihi, URL, kaynak, metrikler (JSONB) |
| `entity` | kanonik ad, kategori, aşama, durum (candidate/approved/rejected), first_seen |
| `entity_alias` | eş ad → entity (Medium etiketi, subreddit, arama terimi dahil) |
| `mention` | document × entity (eşleşme yöntemi, güven) |
| `signal_daily` | entity × gün × kaynak × metrik × değer |
| `trend_state` | entity × gün: hız, ivme, z-skoru, teyit sayısı, aşama |
| `probe_result` | entity × gün × ölçüm (yt_tr_6m, courses_tr, trends_tr…) |
| `opportunity` | entity × hafta: skor, bileşenler, gerekçe, müfredat |
| `llm_call` | görev, prompt sürümü, girdi hash'i, çıktı (JSON), model, süre |
| `review` | insan kararları (onay/red/birleştir, "içerik üretelim") |
| `quota_ledger` | kaynak × gün: kullanılan ve kalan kota |

Şema Alembic migration'ları ile yönetilir. Ham yanıtlar veritabanına değil diske (`raw/{kaynak}/{yyyy-mm-dd}/*.jsonl.gz`) yazılır; `raw_fetch` sadece referans tutar.

---

## 6. Varlık Çıkarımı: Üç Katman, Ucuzdan Pahalıya

1. **Sözlük eşleştirme:** Onaylı varlıkların tüm eş adları Aho-Corasick ile taranır. Hızlı ve kesin; dokümanların büyük kısmı burada biter.
2. **Aday çıkarımı:** Eşleşmeyen metinlerde GLiNER çalışır. Buna ani artan n-gram'lar, yeni Medium etiketleri ve Trends rising sorguları eklenir. Bir aday, en az birkaç dokümanda ve birden fazla günde görünmeden kuyruğa girmez.
3. **LLM kararı:** Kuyruktaki aday Qwen3.5'e bağlamıyla (örnek cümleler, kaynaklar, benzer mevcut varlıklar) gönderilir. Model yapılandırılmış JSON döndürür; ardından insan onaylar.

---

## 7. LLM Katmanı (Qwen3.5-35B-A3B, yerel)

### 7.1 Neden bu model uygun
MoE mimarisi sayesinde toplam 35B parametreye rağmen token başına ~3B parametre aktif. Bu nedenle yerelde hızlı çalışır. Yerel olduğu için token maliyeti yok ve veri dışarı çıkmıyor (KVKK açısından avantaj). Bu da LLM'in daha geniş kullanılabilmesini sağlıyor.

### 7.2 Sunum
- **Sunucu:** GPU varsa **vLLM**, yoksa **llama.cpp / Ollama** (quantize edilmiş, ör. Q4/Q5).
- **Arayüz:** Her ikisi de **OpenAI uyumlu HTTP endpoint** sunar. Uygulama sadece bu endpoint'i bilir: `LLM_BASE_URL`, `LLM_MODEL`.
- **Yapılandırılmış çıktı:** vLLM'de `guided_json`, llama.cpp'de JSON şeması/grammar ile çıktı şemaya zorlanır. Uygulama tarafında Pydantic ile doğrulanır; geçersiz çıktıda bir kez yeniden denenir, yine olmazsa "belirsiz" olarak insan kuyruğuna düşer.
- **Düşünme modu:** Sınıflandırma gibi kısa görevlerde kapalı (hız), müfredat ve gerekçe gibi sentez görevlerinde açık.

### 7.3 Arayüz

```python
class LLMClient(Protocol):
    def complete_json(self, task: str, prompt: str, schema: type[BaseModel]) -> BaseModel: ...
    def complete_text(self, task: str, prompt: str) -> str: ...
```

- `QwenBackend`: OpenAI uyumlu endpoint'e istek atar.
- `MockBackend`: Model henüz kurulu değilken geliştirme ve test için. Kayıtlı yanıtları veya basit kurallarla üretilmiş çıktıları döndürür. Model geldiğinde sadece config değişir.
- **Önbellek:** `(görev, prompt sürümü, girdi hash'i)` anahtarıyla `llm_call` tablosunda. Aynı soru iki kez sorulmaz, sonuçlar tekrarlanabilir.
- **Prompt'lar** sürümlü şablonlar olarak `llm/prompts/` altında tutulur.

### 7.4 LLM görevleri

| Görev | Girdi | Çıktı (JSON) | Sıklık |
|---|---|---|---|
| `classify_candidate` | aday adı, örnek cümleler, kaynaklar | `is_technology`, `canonical_name`, `category`, `confidence` | günlük, aday başına |
| `resolve_alias` | aday + en benzer 5 mevcut varlık | `same_as` (id veya null), `reason` | günlük |
| `filter_relevance` | haber başlığı + özet | `is_software_related` | keşif akışında, gerekirse |
| `extract_pain_points` | Reddit/X yorum kümeleri | sorun başlıkları listesi | aday başına |
| `build_curriculum` | TR autocomplete soruları + sorunlar | sıralı ders başlıkları | haftalık, fırsat başına |
| `write_rationale` | skor bileşenleri + metrikler | 2–3 cümlelik TR gerekçe | haftalık |

> Kural: **sayısal kararları LLM vermez.** Trend tespiti ve fırsat skoru istatistiksel olarak hesaplanır; LLM sınıflandırır, birleştirir ve metne döker.

---

## 8. Sinyal, Trend ve Skor

**Sinyal (`signal_daily`):** `reddit_mentions`, `reddit_comment_score`, `news_count_en/tr`, `medium_tag_articles_delta`, `trends_global`, `trends_tr`, `x_mentions`, `x_engagement`.

**Trend motoru (`trend_state`):**
- Yenilik: ilk görülme tarihi
- Hız: 7 günlük ortalamanın 28 günlük ortalamaya oranı; ivme: haftalık eğim değişimi
- Anomali: kendi geçmişine göre robust z-skoru
- Teyit: aynı pencerede yükselen bağımsız kaynak sayısı (en az 2)
- Aşama: `emerging` → `rising` → `mainstream` → `declining`

**Fırsat skoru (`opportunity`):**

```
Fırsat = Momentum × TR Talebi × EN Olgunluğu × TR Kıtlığı
```

Bileşenler ayrı ayrı saklanır. Gerekçe metnini LLM bu bileşenlerden yazar.

---

## 9. Kota ve Bütçe Yönetimi

- `QuotaManager` iki şeyi uygular: **anlık hız sınırı** (ör. GNews 1 istek/sn) ve **aylık bütçe** (`quota_ledger`).
- Her kaynağın günlük bütçesi iki havuza bölünür: **keşif havuzu** (sabit) ve **doğrulama havuzu** (adaylara öncelik sırasına göre dağıtılır).
  - Örnek: SerpApi günlük ~500 arama → ~50 keşif, ~450 doğrulama (aday başına ~10).
- Bütçe biterse iş hata vermez; düşük öncelikli adaylar ertesi güne kalır.
- Free tier ve ücretli plan arasında sadece config'teki kota değerleri değişir.

---

## 10. Zamanlanmış İşler

| İş | Sıklık | Adımlar |
|---|---|---|
| `discover` | saatlik / günlük | kaynaklar → ham arşiv → normalize → dedup → dil tespiti |
| `extract` | günlük | sözlük eşleştirme → aday çıkarımı → LLM kararı → onay kuyruğu |
| `aggregate` + `detect` | günlük | `signal_daily` → `trend_state` → eşiği geçen adaylar |
| `probe` | günlük | adaylara bütçe dağıtımı → `probe_result` |
| `score` + `report` | haftalık | fırsat skoru, gerekçe, müfredat → rapor + dashboard |

---

## 11. Teknoloji Seçimleri

| Konu | Seçim | Neden |
|---|---|---|
| Dil / paket yönetimi | Python 3.12, `uv` | NLP ekosistemi, hızlı bağımlılık yönetimi |
| HTTP | httpx + tenacity | Senkron/asenkron, yeniden deneme |
| Veritabanı | PostgreSQL + SQLAlchemy + Alembic | Şema evrimi, dashboard ile eşzamanlı erişim |
| Ham arşiv | Yerel disk JSONL.gz (sonra S3/MinIO) | Ucuz, yeniden oynatılabilir |
| Veri işleme | polars / pandas | Sinyal tablosu küçük kalır |
| Dil tespiti | lingua | Kısa metinlerde de güvenilir; sadece `en`/`tr` tutulur |
| Dedup | URL kanonikleştirme + xxHash, haberlerde MinHash | Ajans kopyalarını eler |
| Sözlük eşleştirme | pyahocorasick | Binlerce eş adı tek geçişte tarar |
| NER | GLiNER (small) | Sadece eşleşmeyen metinlerde çalışır |
| LLM | Qwen3.5-35B-A3B (vLLM veya llama.cpp) | Yerel, maliyetsiz, veri dışarı çıkmaz |
| Zamanlama | cron + CLI → sonra Prefect | Basit başlar, ihtiyaç olunca büyür |
| Arayüz | Streamlit + Plotly | Hızlı, Python içinde kalır |
| Paketleme | docker-compose (app + postgres + llm) | Turkcell ortamına taşınabilir |
| Test | pytest + fixture modu + MockBackend | API ve model olmadan tam test |

**KVKK:** Yazar adları saklanmaz. Sadece kamuya açık teknik içerik tutulur. LLM yerel olduğu için hiçbir metin üçüncü tarafa gönderilmez.

---

## 12. Kurulum Sırası

1. **İskelet:** paket yapısı, docker-compose, Postgres şeması, `QuotaManager`, `SourceAdapter`, ham arşiv, `LLMClient` + `MockBackend`
2. **Keşif:** NewsAPI, Medium, SerpApi trending adapter'ları ve normalize adımı; Reddit erişimi gelince eklenir
3. **Varlıklar:** ~50 elle girilmiş varlıkla sözlük eşleştirme; ardından aday çıkarımı ve LLM kararı (önce mock)
4. **Sinyal ve trend:** aggregate + detect; Google Trends'in 5 yıllık geçmişiyle bilinen teknolojilerde geriye dönük test
5. **Doğrulama ve skor:** probe, fırsat skoru, gerekçe metni
6. **Arayüz:** Streamlit'te fırsat listesi, teknoloji kartı ve onay kuyruğu
7. **Model geçişi:** Qwen3.5 sunucusu ayağa kalkınca `MockBackend` → `QwenBackend` (sadece config değişikliği); prompt'lar gerçek çıktılarla ayarlanır
