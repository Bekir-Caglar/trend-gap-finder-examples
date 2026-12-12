# Trend Gap Finder — Proje Tanımı

> Yalnızca aşağıdaki 7 API ile tasarlanmıştır. Kotalar ücretli planlara göredir; free tier ön çalışmasında aynı yapı küçük ölçekte çalıştırılır.

| API / Paket | Kapsam |
|---|---|
| Mediastack Standard | Ayda 10.000 çağrı, canlı veri |
| GNews Essential | Günde 1.000 istek, istek başına 25 makale |
| NewsAPI Business | Ayda 250.000 istek, gerçek zamanlı |
| SerpApi Production | Ayda 15.000 arama |
| Unofficial Medium API – Ultra | Ayda 25.000 çağrı |
| X (Twitter) API | Kullanıma göre; ayda en fazla 30.000 gönderi okuma |
| Reddit Data API | Ticari erişim; ayda yaklaşık 150.000 çağrı |

---

## 1. Problem ve Hedef

Yazılım dünyasında **yeni çıkan ve talep görmeye başlayan teknolojileri** erken tespit etmek ve her biri için **Türkçe eğitim içeriği boşluğunu** ölçmek. Sonuçta Turkcell'e şu listeyi vermek: *"Şu konularda şimdi TR içerik üretirsen ilk sen olursun."*

**Ana çıktılar:**

1. **Haftalık Fırsat Listesi:** teknoloji, aşaması, fırsat skoru ve skorun gerekçesi.
2. **Teknoloji Kartı:** zaman serisi, EN/TR arz karşılaştırması, TR talebi, geliştiricilerin zorlandığı noktalar.
3. **Müfredat Taslağı:** Türkiye'de sorulan sorular ve Reddit/X'te dile getirilen sorunlardan otomatik çıkarılır.

---

## 2. Temel Tasarım İlkeleri

- **Merkezde teknoloji varlıkları olur, metin kümeleri değil.** Her teknolojinin (ör. "Model Context Protocol") kanonik bir kaydı ve eş adları olur. Bütün metrikler bu varlığa bağlanır.
- **Keşif sorgusuz, ölçüm sorgulu.** Sabit konu listesi kullanılmaz. Adaylar geniş akışlardan çıkar, sadece eşiği geçenler hedefli olarak ölçülür.
- **Trend tek bir kaynaktaki yükselişe değil, kaynaklar arası teyide dayanır.** Tek kaynaktaki artış PR veya bot olabilir.
- **Her skor açıklanabilir olur.** "Neden bu konu?" sorusunun yanıtı her zaman gösterilir.

---

## 3. API'lerin Rolleri

| API | Kota | Günlük bütçe | Rol | Kullanım |
|---|---|---|---|---|
| **Reddit Data API** | ~150k/ay | ~5.000 | **Ana keşif + sancı** | 30–40 yazılım subreddit'inde (r/programming, r/LocalLLaMA, r/rust, r/devops, r/webdev, r/ExperiencedDevs, TR yazılım toplulukları vb.) `/new`, `/rising` ve popüler yorum ağaçları. Yeni adların ilk görüldüğü yer. Aday teknoloji için `search` ile bahsedilme serisi. |
| **NewsAPI Business** | 250k/ay | ~8.000 | **Keşif (teknik yayın) + ana akım teyidi** | Sorgusuz çekim, filtre olarak seçilmiş teknik domain'ler (infoq, thenewstack, theregister, devclass, techcrunch, webrazzi…). Gerçek zamanlı ve tam metinli. Aday için `q` ile günlük haber sayısı serisi. |
| **SerpApi Production** | 15k/ay | ~500 | **Talep keşfi + arz ölçümü** | **Keşif:** `google_trends_trending_now` (teknoloji kategorisi, US ve TR) ve izlenen kök terimlerin `related_queries` → *rising* listesi. **Ölçüm:** `google_trends` (global ve `geo=TR`), `youtube` (EN ve TR arz), `google` ile `site:udemy.com` / `coursera` / `btkakademi` (kurs arzı), `google_autocomplete` `hl=tr` (TR soruları). |
| **Medium Ultra** | 25k/ay | ~800 | **Keşif (yazar sinyali) + yazılı arz** | Kök etiketlerin (`programming`, `ai`, `devops`, `software-engineering`…) `topfeeds/new` akışı. Aday etiketler için günlük `tag` istatistiği; makale sayısındaki günlük artış güçlü bir büyüme sinyali. TR makale arzının ölçümü. |
| **X API** | 30k okuma/ay | ~1.000 | **Teyit + erken nabız** | Keşif için kullanılmaz (kota dar). Sadece eşiği geçen adaylar için hedefli arama: bahsedilme hızı, etkileşim, geliştirici şikâyetleri. EN ve TR. |
| **GNews Essential** | 1.000/gün × 25 | ~1.000 | **TR haber + EN yedek** | `lang=tr` ile TR teknoloji gündemi: konu Türkiye'de ana akıma girdi mi? Adaylar için EN/TR haber sayısı. Sorguda `.` HTTP 400 verdiği için normalize edilmiş ad kullanılır. |
| **Mediastack Standard** | 10k/ay | ~330 | **EN haber genişliği / yedek** | Sadece EN. NewsAPI'nin kapsamadığı kaynaklar için ek akış. Kaynak çeşitliliği teyit skoruna katkı yapar. NewsAPI kesilirse yedek. |

**Sinyal türüne göre dağılım:**

| Sinyal | Kaynak |
|---|---|
| Erken sinyal | Reddit, Medium |
| Talep | SerpApi (Trends, autocomplete) |
| Ana akım | NewsAPI, Mediastack, GNews |
| Nabız / sancı | X, Reddit yorumları |
| Arz | SerpApi (YouTube, kurslar), Medium |

---

## 4. Akış

```
 ┌── 1. KEŞİF (sorgusuz, sürekli) ─────────────────────────────┐
 │ Reddit /new,/rising · Medium topfeeds · NewsAPI domain akışı │
 │ Mediastack teknoloji · Trends trending_now + rising queries  │
 └──────────────────────────────┬───────────────────────────────┘
                                ▼
 2. NORMALİZASYON   ortak doküman şeması · tekilleştirme · dil (en/tr)
                                ▼
 3. ADAY ÇIKARIMI   GLiNER (teknoloji adları) + ani artan n-gram'lar
                    + Trends rising sorguları + yeni Medium etiketleri
                                ▼
 4. TEKNOLOJİ KAYDI eş ad birleştirme · LLM sınıflandırma · insan onayı
                                ▼
 5. SİNYAL TABLOSU  varlık × gün × kaynak × metrik
                                ▼
 6. TREND MOTORU    yenilik · hız · ivme · kaynaklar arası teyit → aşama
                                ▼ (eşiği geçenler: günde ~20–40 aday)
 7. DOĞRULAMA       SerpApi (YouTube EN/TR, kurslar, Trends TR,
                    autocomplete TR) · X · GNews TR · Medium etiketi · Reddit arama
                                ▼
 8. FIRSAT SKORU + MÜFREDAT  →  haftalık rapor + dashboard + geri bildirim
```

---

## 5. Ana Bileşenler

### 5.1 Teknoloji Kaydı (sistemin çekirdeği)

```
technology: id, canonical_name, aliases[], category, first_seen_at, stage, status
            medium_tags[], subreddits[], search_terms{en, tr}
```

- "MCP", "Model Context Protocol" ve `model-context-protocol` aynı kayda bağlanır. Bu yapılmazsa metrikler bölünür. Örneğin Medium'da `mcp` etiketi 3 makale gösterirken `model-context-protocol` ~3.000 gösteriyor.
- Yeni bir aday için LLM'e şu sorulur: *"Bu bir yazılım teknolojisi mi? Kanonik adı ne? Kategorisi ne? Mevcut bir kayıtla aynı mı?"* Ardından insan onay kuyruğuna düşer.
- `search_terms` doğrulama aşamasında API sorgularını üretir (GNews için nokta temizliği de burada yapılır).

### 5.2 Sinyal Tablosu

Dar ve uzun yapı: `(technology_id, date, source, metric, value)`. Örnek metrikler:

- `reddit_mentions`, `reddit_comment_score`
- `news_count_en`, `news_count_tr`
- `medium_tag_articles_delta`
- `trends_global`, `trends_tr`
- `x_mentions`, `x_engagement`
- `yt_videos_en_6m`, `yt_videos_tr_6m`, `courses_en`, `courses_tr`

### 5.3 Trend Motoru

- **Yenilik:** İlk görülme tarihi (yeni varlıklar öne çıkar).
- **Hız:** 7 günlük ortalamanın 28 günlük ortalamaya oranı. **İvme:** haftalık eğim değişimi.
- **Anomali:** Kendi geçmişine göre robust z-skoru.
- **Teyit:** Aynı pencerede yükselen bağımsız kaynak sayısı (en az 2 şart).
- **Aşama:** `emerging` (Reddit/Medium'da var, haberde yok) → `rising` (haberlere ve Trends'e geçiyor) → `mainstream` → `declining`.

> BERTopic/BERTrend ana motor değildir. Kayıtta karşılığı olmayan yeni kavram kümelerini bulmak için haftalık yardımcı araç olarak kullanılabilir.

### 5.4 Fırsat Skoru

```
Fırsat = Momentum × TR Talebi × EN Olgunluğu × TR Kıtlığı
```

| Bileşen | Kaynak |
|---|---|
| Momentum | Trend motoru (hız, ivme, teyit) |
| TR Talebi | Trends `geo=TR`, TR autocomplete hacmi, GNews TR, X TR |
| EN Olgunluğu | YouTube EN, Medium EN, EN kurs sayısı. Hiç içerik yoksa konu öğretilemeyecek kadar erken. |
| TR Kıtlığı | Son 6 ayda yayınlanmış TR video/kurs/makale sayısı ve izlenmeleri |

Her skorun yanında bir gerekçe metni olur. Örnek:

> *"Reddit'te 3 haftada 5 kat artış, TR Trends yükselişte, EN'de 140 video var, TR'de son 6 ayda yalnızca 2 video."*

### 5.5 Müfredat Çıkarımı

- TR autocomplete soruları ("X nedir", "X kurulumu", "X vs Y")
- Reddit ve X'teki şikâyet ve soru kümeleri ("X ile Y entegrasyonu çalışmıyor")

Bunlar LLM ile kümelenip sıralı bir **ders başlıkları listesine** dönüştürülür.

---

## 6. Altyapı

| Katman | Tercih |
|---|---|
| Dil | Python |
| Kaynak katmanı | Her kaynak bir `Provider` sınıfı. Oran sınırlama, kota sayacı ve yeniden deneme ortak katmanda. |
| Ham veri | Gün ve kaynağa göre bölümlenmiş, değişmez JSON/Parquet |
| Analitik veritabanı | Prototipte DuckDB/SQLite, üretimde PostgreSQL |
| Zamanlama | Keşif saatlik/günlük, doğrulama günlük, rapor haftalık. Başlangıçta cron, sonra Prefect. |
| Ön işleme | URL/hash tekilleştirme (haberlerde MinHash), lingua ile dil tespiti (sadece `en`/`tr`) |
| KVKK | Yazar adı saklanmaz; kamuya açık teknik içerik dışında kişisel veri tutulmaz |
| Arayüz | Streamlit + Plotly: fırsat listesi, teknoloji kartı, onay kuyruğu |

---

## 7. Free Tier Ön Çalışması (şimdi)

Amaç ölçeklemek değil, **yaklaşımın işe yaradığını göstermek**:

1. **Keşif denemesi:** Reddit (onay gelince) + NewsAPI domain akışı + Medium topfeeds + Trends `trending_now`/rising. *"Konu vermeden aday çıkıyor mu?"*
2. **Teknoloji kaydı v0:** ~50 varlıkla elle başlanır, eş ad birleştirmesi test edilir.
3. **Geriye dönük kontrol:** Google Trends'in 5 yıllık geçmişiyle bilinen 5–10 teknolojide (MCP, Bun, uv, DeepSeek…) momentum ve aşama etiketlerinin doğru zamanda değişip değişmediği kontrol edilir.
4. **Birkaç adayda tam doğrulama:** SerpApi ile EN/TR arz ve TR talebi ölçülür, ilk fırsat skoru hesaplanır.
5. **Demo:** 10 adaylık fırsat listesi ve 2–3 teknoloji kartı.

Mevcut prototipten provider soyutlaması, ham veri arşivi ve tekilleştirme kodu taşınabilir. Sabit konu listesi ve BERTrend merkezli analiz bırakılır.

---

## 8. Mevcut Prototipten Çıkan Dersler

- Toplanan ~1.400 kaydın tamamı önceden seçilmiş 16 konuyla sorgulanmış; yani sistem şu an yeni bir şey keşfetmiyor, bilinen konuları ölçüyor.
- Haber API'lerinin sorgusuz/geniş akışlarında yazılım dışı gürültü yüksek (otomobil, film vb.). Domain filtresi şart.
- Verinin büyük kısmı son bir aya ait; zaman serisi tabanlı konu modeli (BERTrend) için yetersiz. Varlık bazlı istatistik bu veriyle daha erken sonuç verir.
- TR talebi (`geo=TR` Trends, TR autocomplete) hiç ölçülmemiş. TR arbitraj fikri için TR arzı kadar TR talebi de gerekli.

---

## 9. Başarı Ölçütleri

- **Erkenlik:** Tespit edilen bir teknoloji, ana akım haberlerden (NewsAPI) kaç gün önce `emerging` olarak işaretlendi?
- **İsabet:** İnsan onayına giden adayların kaçı gerçekten yazılım teknolojisi?
- **İş değeri:** İçerik ekibinin "üretelim" dediği fırsat oranı ve üretilen içeriklerin performansı.
