# Trend Gap Finder — Ön Çalışma Deposu

Turkcell için geliştirdiğimiz **Trend Gap Finder** projesinin ön çalışma deposu. Burada proje belgeleri, ücretsiz API planlarıyla topladığımız ham veriler ve ön işleme adımları için yaptığım küçük çaplı denemeler yer alıyor.

## Proje ne yapıyor?

Yazılım dünyasında yeni çıkan ve hızla yükselen teknolojileri (ör. MCP, vLLM, DuckDB) **erken** fark etmek ve bu konularda **Türkçe eğitim içeriği açığı** olup olmadığını ölçmek.

Temel soru: *"Global olarak (İngilizce) hızla konuşulmaya başlanan ama Türkçe eğitim içeriği henüz olmayan konu hangisi?"*

Sistem bunu üç adımda yanıtlar:

1. **Talep / sinyal:** Haber, Reddit, X ve Medium'da bir teknolojinin ne kadar ve ne hızla konuşulduğunu ölçer.
2. **Arz:** Aynı teknoloji için İngilizce ve Türkçe eğitim içeriğini (YouTube, Medium, web) sayar.
3. **Fırsat skoru:** `Momentum × TR Talep × EN Olgunluk × TR Kıtlık` formülüyle konuları sıralar ve her skorun gerekçesini gösterir.

Kullanılacak veri kaynakları yalnızca şu 7 API'dir: Mediastack, GNews, NewsAPI, SerpApi (Google, YouTube, Trends), Unofficial Medium API, X API ve Reddit Data API. Yorumlama ve sınıflandırma işlerinde yerelde çalışan **Qwen3.5-35B-A3B** dil modeli kullanılacak. Sayısal kararları (skor, trend aşaması) model değil, istatistiksel motor verir.

---

## Depo yapısı

```
.
├── docs/                    Proje belgeleri ve API katalogları
├── collected_data/          Free tier API'lerden toplanan ham JSON yanıtları
├── dedup_demo/              Tekrar eden haberleri ayıklama
├── lang_detect_demo/        Türkçe / İngilizce dil tespiti
├── pii_scrub_demo/          Kişisel verileri temizleme (KVKK)
├── bge_m3_demo/             Çok dilli embedding (TR ↔ EN eşleştirme)
└── gliner_ner_demo/         Metinden teknoloji adı çıkarma
```

---

## 1. Belgeler (`docs/`)

Önerilen sırayla okunmalı:

| Belge | İçerik |
| :--- | :--- |
| [`TREND_GAP_FINDER_PROJE_TANIMI.md`](docs/TREND_GAP_FINDER_PROJE_TANIMI.md) | **Projenin ne olduğu.** Problem ve hedef, 7 API'nin her birinin sistemdeki rolü, uçtan uca akış, ana bileşenler, ücretsiz planla yapılan ön çalışma ve başarı ölçütleri. |
| [`TREND_GAP_FINDER_MIMARI.md`](docs/TREND_GAP_FINDER_MIMARI.md) | **Yazılımın nasıl kurulacağı.** Modüler monolit yapısı (Python + PostgreSQL/pgvector), her API için ortak kaynak arayüzü, veri modeli (tablolar), yerel Qwen LLM katmanı, API kota yönetimi, zamanlanmış işler ve kurulum sırası. |
| [`TREND_GAP_FINDER_MOTOR_PLANI.md`](docs/TREND_GAP_FINDER_MOTOR_PLANI.md) | **Trend motorunun detayı.** Embedding (bge-m3), BERTopic ve BERTrend araştırması; iki izli tasarım (teknoloji adı izi + konu keşif izi), trend aşamaları (doğan / yükselen / ana akım / düşen), değerlendirme yöntemi ve kaynaklar. |

### API katalogları (`docs/api_katalog/`)

Her API için hangi uç noktaları (endpoint) kullanacağımızı, parametrelerini ve dönen alanları anlatan PDF'ler:

- [`Medium_API_Katalogu.pdf`](docs/api_katalog/Medium_API_Katalogu.pdf)
- [`SerpApi_API_Katalogu.pdf`](docs/api_katalog/SerpApi_API_Katalogu.pdf)
- [`Reddit_API_Katalogu.pdf`](docs/api_katalog/Reddit_API_Katalogu.pdf)

---

## 2. Toplanan Veriler (`collected_data/`)

Ücretsiz API planlarıyla yaptığımız deneme çekimlerinin **değiştirilmemiş ham JSON yanıtları**. Amaç, her API'nin gerçekte ne döndürdüğünü, hangi alanların işe yaradığını ve verinin kalitesini görmek. API anahtarları yanıtlardan temizlenmiştir.

| Klasör | Kaynak API | İçerik | Kayıt |
| :--- | :--- | :--- | ---: |
| `medium/` | Unofficial Medium API | Makaleler, etiket istatistikleri, etiket akışları ve arşivler | 52 makale, 10 etiket, 9 akış |
| `x_tweets/` | SerpApi (Google üzerinden X araması) | Teknoloji konulu tweetler | 102 tweet |
| `newsapi/` | NewsAPI | Teknoloji haberleri | 697 haber |
| `gnews/` | GNews | Teknoloji haberleri | 58 haber |
| `mediastack/` | Mediastack | Teknoloji haberleri | 52 haber |
| `youtube/` | SerpApi (YouTube) | Eğitim videosu arama sonuçları (TR ve EN) | 307 video |
| `google_web_courses_forums/` | SerpApi (Google Web, News) | Kurs, forum ve akademik sonuçlar; Google News | 112 web + 84 haber |
| `google_trends_and_autocomplete/` | SerpApi (Trends, Autocomplete) | Arama ilgisi zaman serileri ve otomatik tamamlama önerileri | 13 trend, 144 öneri |

Her klasörde iki tür dosya var:

- **`*_raw.json`**: O kaynağın tüm kayıtlarının tek dosyada birleştirilmiş hali. İncelemeye buradan başlamak en kolayı.
- **`raw_responses/`**: Her API isteğinin yanıtı, ayrı bir dosya olarak (toplam ~310 dosya).

Klasör kökündeki dosyalar:

- [`00_MANIFEST.json`](collected_data/00_MANIFEST.json): Kategori bazında kayıt ve dosya sayıları.
- [`01_API_PARAMETERS_AND_FIELDS.md`](collected_data/01_API_PARAMETERS_AND_FIELDS.md): **Veri sözlüğü.** Her kaynak için gönderdiğimiz istek parametreleri ve dönen JSON alanlarının ne anlama geldiği.

> **Not:** Bu veriler birkaç günlük, sınırlı kotalı bir ön çalışmadan geliyor. Trend tespiti için değil, API'lerin yeteneklerini ve veri yapısını anlamak için toplandı. Reddit API onayı henüz alınmadığı için Reddit verisi yok. X verisi X API yerine Google araması üzerinden toplandı.
>
> Veriler kullanıcı adı ve yazar adı içeriyor. Depo bu yüzden gizli tutuluyor; dışarıyla paylaşılmadan önce temizlenmesi gerekir (bkz. `pii_scrub_demo`).

---

## 3. Ön İşleme Denemeleri (Demolar)

Veri trend motoruna girmeden önce temizlenip hazırlanmalı. Bu adımlar için hangi yöntemlerin uygun olduğunu araştırdım ve her birini **küçük çaplı veri setleriyle** (birkaç yüz ile birkaç bin kayıt arası) ayrı ayrı denedim. Bunlar üretim kodu değil, yöntem seçimini desteklemek için yapılmış küçük denemeler. Her klasörde ayrıntılı bir README var: yöntemin ne olduğu, neden gerektiği, nasıl çalıştığı, donanım ihtiyacı, kullanılan veri ve ölçülen sonuçlar.

Adımlar, bir dokümanın sistemde izleyeceği sırayla aşağıda listelenmiştir:

```
Ham veri → [PII temizliği] → [Tekilleştirme] → [Dil tespiti] → [Teknoloji adı çıkarma] → [Embedding] → Trend motoru
```

### `pii_scrub_demo/` — Kişisel veri temizliği
- **Sorun:** Reddit, X ve forum metinlerinde e-posta, telefon, TCKN, IBAN veya yanlışlıkla paylaşılmış API anahtarları olabilir. Bunlar veritabanına ve LLM'e girmemeli (KVKK).
- **Çözüm:** Microsoft Presidio + Türkiye'ye özel kurallar (TCKN checksum doğrulaması, TR IBAN, TR telefon) + geliştirici anahtarları için regex. Yazar adları silinmez, `HMAC-SHA256` ile geri döndürülemez ama tutarlı bir kimliğe çevrilir. Böylece "kaç farklı kişi bu konuyu konuştu?" sorusu hâlâ yanıtlanabilir.
- **Sonuç:** 200 kayıtta doküman başına ~5,7 ms; GPU gerekmez.

### `dedup_demo/` — Tekrar eden haberleri ayıklama
- **Sorun:** Ajanslar aynı haberi onlarca siteye dağıtır. Ayıklanmazsa tek bir basın bülteni sahte bir "trend patlaması" gibi görünür.
- **Çözüm:** İki aşama. Önce birebir aynı metinler `xxHash` ile anında elenir. Sonra küçük farklarla kopyalanmış metinler `MinHash + LSH` ile yakalanır ve kesin Jaccard benzerliğiyle doğrulanır.
- **Sonuç:** 7.600 haberde 1. aşama ~70 ms, 2. aşama ~2,8 sn; sıradan bir CPU yeterli.

### `lang_detect_demo/` — Türkçe / İngilizce dil tespiti
- **Sorun:** Projenin özü "Türkçe içerik var mı?" sorusu. Türkiye'den yapılan YouTube aramaları bile çoğunlukla İngilizce video döndürüyor. Başlıklar kısa ve karışık dilli ("MCP Python kurulumu"); tek bir model bunlarda hata yapıyor.
- **Çözüm:** Hibrit yapı. Uzun metinlerde hızlı `fastText`; kısa veya belirsiz metinlerde daha isabetli `lingua-py`.
- **Veri:** 10.000 çok dilli metin + 16 zor TR/EN yazılım başlığı.

### `gliner_ner_demo/` — Metinden teknoloji adı çıkarma
- **Sorun:** Klasik NER modelleri yeni çıkan teknoloji adlarını tanımaz. Aynı teknoloji farklı yazılır ("MCP", "Model Context Protocol", "FastMCP").
- **Çözüm:** `GLiNER`, eğitim gerektirmeden verdiğimiz etiketlere ("framework", "database" vb.) göre teknoloji adı bulur. Bulunan adlar bir eş ad sözlüğüyle tek kimlikte birleştirilir. Sözlükte olmayan yeni adlar "aday" olarak ayrılır ve LLM + insan onayına gider.
- **Sonuç:** 100 gerçek Stack Overflow cümlesinde cümle başına ~26 ms; hiç eğitim yapmadan insan etiketlerinin %53'ünü yakaladı. Model 183 MB, GPU gerekmez.

### `bge_m3_demo/` — Çok dilli embedding
- **Sorun:** Türkçe bir içeriği İngilizce karşılığıyla eşleştirmek gerekiyor ("Türkçe kaynak bu İngilizce konuyu karşılıyor mu?"). `Npgsql` veya `42601` gibi teknik terimler ve hata kodları da kaybolmamalı.
- **Çözüm:** `BAAI/bge-m3` tek geçişte iki vektör üretir. **Dense** vektör anlamı yakalar ve dil fark etmez. **Sparse** vektör teknik terimlere yüksek ağırlık verir. İkisi birleştirilerek hibrit benzerlik skoru hesaplanır.
- **Veri:** 200 gerçek Stack Overflow sorusu; TR→EN, kelime örtüşmesi olmayan, kesin hata kodu ve karışık dil senaryoları.

### Demoları çalıştırma

Gereksinim: Python 3.12 ve [`uv`](https://docs.astral.sh/uv/). Her demonun kendi bağımlılıkları var. Örnek:

```bash
cd dedup_demo
uv run python dedup_pipeline.py
```

Her demonun çalıştırma komutları ve seçenekleri kendi README'sinin "Çalıştırma" bölümünde. Sonuç raporları her demonun `output/` klasörüne JSON olarak yazılır.

---

## Sonraki adımlar

- Free tier'da tüm API'lerden günlük düzenli veri toplamaya başlamak
- Ücretli planlara geçince mimari belgesindeki iskeleti kurmak (kaynak adaptörleri → veritabanı → trend motoru → panel)
- Eksik API katalogları: NewsAPI, GNews, Mediastack ve X
