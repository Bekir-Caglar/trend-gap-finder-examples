# Tüm Veri Kaynakları ve Kategoriler — İstek & Yanıt Parametreleri Listesi

Bu belge, `collected_data/` klasöründeki **8 veri kategorisinin** her biri için:
1. **İstek Parametreleri (Request / Query & Header Parameters)** — API'ye gönderilen parametreler
2. **Yanıt Parametreleri (Response JSON Fields)** — Saf JSON dosyalarından dönen gerçek alanlar ve görevleri

listesini içerir.

---

## 1. Medium (`RapidAPI Unofficial Medium API` · `https://medium2.p.rapidapi.com`)
- **Dosyalar:** `medium/medium_articles_raw.json`, `medium/medium_tags_raw.json`, `medium/medium_feeds_and_archives_raw.json`
- **Kimlik Doğrulama (Headers):** `x-rapidapi-key`, `x-rapidapi-host: medium2.p.rapidapi.com`

### Gönderilen İstek Parametreleri
- `tag` *(path)*: Etiket slug'ı (`ai-agent`, `model-context-protocol`, `large-language-models`, `python`) → `/tag/{tag}`, `/topfeeds/{tag}/{mode}`, `/archived_articles/{tag}`
- `mode` *(path)*: Sıralama penceresi (`new`, `hot`, `top_week`, `top_month`, `top_year`, `top_all_time`) → `/topfeeds/{tag}/{mode}`
- `year`, `month`, `next` *(query)*: Geçmiş arşiv yıl (`YYYY`), ay (`MM`) ve sayfalama imleci → `/archived_articles/{tag}`
- `query` *(query)*: Anahtar kelime araması → `/search/articles?query=...`
- `article_id` *(path)*: Tekil makale kimliği → `/article/{article_id}`, `/article/{article_id}/markdown`, `/article/{article_id}/content`, `/article/{article_id}/responses`

### Dönen Yanıt Parametreleri (JSON Alanları)
- **Makale Meta (`medium_articles_raw.json` — 23 saf alan + alt uç noktalar):**
  - `id` *(str)*: Tekil makale ID'si
  - `title` *(str)*, `subtitle` *(str)*, `top_highlight` *(str)*: Başlık, alt başlık ve en çok vurgulanan cümle
  - `author` *(str)*, `publication_id` *(str)*: Yazar ID'si ve yayın ID'si
  - `published_at` *(str)*, `last_modified_at` *(str)*, `boosted_at` *(str)*: Yayın, güncelleme ve editöryal öne çıkarılma tarihleri
  - `tags` *(list[str])*, `topics` *(list[str])*: Etiketler ve konu sınıfları
  - `claps` *(int)*, `voters` *(int)*, `responses_count` *(int)*: Toplam alkış, tekil alkışlayan kişi ve yorum sayısı
  - `word_count` *(int)*, `reading_time` *(float)*, `lang` *(str)*: Kelime sayısı, okuma süresi (dk) ve dil kodu (`en`, `tr`)
  - `is_locked` *(bool)*, `is_series` *(bool)*, `is_shortform` *(bool)*: Paywall (ücretli duvar), seri ve kısa yazı bayrakları
  - `url` *(str)*, `unique_slug` *(str)*, `image_url` *(str)*: Makale bağlantısı, slug ve kapak görseli
  - `markdown_endpoint_raw` *(dict: `{id, markdown}`)*, `content_endpoint_raw` *(dict: `{id, content}`)*, `responses_endpoint_raw` *(dict: `{id, responses, count}`)*
- **Etiket Hacmi (`medium_tags_raw.json`):**
  - `tag` *(str)*, `name` *(str)*, `followers` *(int)*, `articles_count` *(int)*, `authors_count` *(int)*, `latest_articles_count` *(int)*, `latest_authors_count` *(int)*, `children` *(list)*
- **Liste & Arşiv (`medium_feeds_and_archives_raw.json`):**
  - `topfeeds` *(list[str])*, `articles` *(list[str])*, `archived_articles` *(list[str])*, `count` *(int)*, `next` *(str)*, `year` *(str)*, `month` *(str)*

---

## 2. X / Twitter Teknoloji Tweetleri (`SerpApi Google Index + Snowflake` · `https://serpapi.com/search.json`)
- **Dosya:** `x_tweets/x_tweets_raw.json`

### Gönderilen İstek Parametreleri
- `engine`: `"google"`
- `q`: `(site:x.com OR site:twitter.com) inurl:status "<konu>" ...` (son tweetler, mühendislik/SDK paylaşımları, hata/sancı tweetleri ve TR topluluk sorguları)
- `tbs`: Zaman filtresi (`qdr:w` son hafta, `qdr:m` son ay, `qdr:y` son yıl)
- `hl`, `gl`: Dil ve ülke (`en`/`us` veya `tr`/`tr`)
- `filter`: `"0"` (benzer tweetlerin Google tarafından gizlenmesini kapatır)
- `start`: Sayfalama ofseti (`0`, `10`, ...)
- `api_key`: `SERPAPI_API_KEY`

### Dönen Yanıt Parametreleri (JSON Alanları)
- `position` *(int)*: Arama sırası
- `title` *(str)*: Tweet başlığı / yazar önizlemesi (`"Kullanıcı on X: '...' / X"`)
- `link` *(str)*: Doğrudan tweet adresi (`https://x.com/<handle>/status/<tweet_id>`)
- `snippet` *(str)*: Tweet metin içeriği
- `snippet_highlighted_words` *(list[str])*: Eşleşen anahtar kelimeler
- `date` *(str | null)*: Google'ın gördüğü tarih metni
- `source` *(str)*, `displayed_link` *(str)*, `redirect_link` *(str)*, `thumbnail` *(str)*, `favicon` *(str)*, `about_this_result` *(dict)*
- `_tweet_meta` *(dict — eklenen saf çözümleme bilgisi)*:
  - `tweet_id` *(str)*: 64-bit Snowflake tweet ID'si
  - `handle` *(str | null)*: `@kullanici_adi`
  - `canonical_url` *(str)*: Temiz `https://x.com/<handle>/status/<tweet_id>`
  - `snowflake_published_at_utc` *(str)*: Snowflake ID bit kaydırmasıyla çıkarılan milisaniye hassasiyetli gerçek UTC yayın zamanı
  - `query_file` *(str)*, `hl` *(str)*

---

## 3. NewsAPI (`https://newsapi.org/v2/everything`)
- **Dosya:** `newsapi/newsapi_articles_raw.json`
- **Kimlik Doğrulama (Header):** `X-Api-Key: <NEWSAPI_KEY>`

### Gönderilen İstek Parametreleri
- `q` *(str)*: Arama sorgusu (`"AI Agents"`, `"Yapay Zeka Ajanları"`, `"Model Context Protocol"`, vb.)
- `language` *(str)*: `"en"` veya `"tr"`
- `sortBy` *(str)*: `"publishedAt"` *(alternatifler: `relevancy`, `popularity`)*
- `pageSize` *(int)*: Sayfa başına kayıt adedi (maks. `100`)
- *(Opsiyonel)* `from`, `to`, `domains`, `page`

### Dönen Yanıt Parametreleri (JSON Alanları)
- `source` *(dict: `{id, name}`)*: Haber kaynağı kimliği ve adı
- `author` *(str | null)*: Muhabir / yazar adı
- `title` *(str)*: Haber başlığı
- `description` *(str | null)*: Haber özeti
- `content` *(str | null)*: Haber metni *(ücretsiz planda ~200 karakter sonunda `[+N chars]` ile kırpılır)*
- `url` *(str)*: Haberin orijinal adresi
- `urlToImage` *(str | null)*: Görsel bağlantısı
- `publishedAt` *(str)*: ISO-8601 UTC yayın tarihi

---

## 4. GNews (`https://gnews.io/api/v4/search`)
- **Dosya:** `gnews/gnews_articles_raw.json`

### Gönderilen İstek Parametreleri
- `q` *(str)*: Arama sorgusu
- `lang` *(str)*: `"en"` veya `"tr"`
- `max` *(int)*: Kayıt sayısı *(ücretsiz planda maks. `10`; hız sınırı `1 istek/sn`)*
- `sortby` *(str)*: `"publishedAt"` *(veya `relevance`)*
- `apikey` *(str)*: `GNEWS_API_KEY`
- *(Opsiyonel)* `country`, `in` (`title,description,content`), `from`, `to`

### Dönen Yanıt Parametreleri (JSON Alanları)
- `id` *(str)*: GNews tekil haber ID'si
- `title` *(str)*: Başlık
- `description` *(str)*: Kısa özet
- `content` *(str)*: İçerik önizlemesi (`... [N chars]`)
- `url` *(str)*: Haber bağlantısı
- `image` *(str)*: Kapak görseli URL'si
- `publishedAt` *(str)*: ISO-8601 UTC yayın tarihi
- `lang` *(str)*: Dil kodu (`en`, `tr`)
- `source` *(dict: `{id, name, url, country}`)*: Yayıncı bilgisi

---

## 5. Mediastack (`APILayer Gateway` · `https://api.apilayer.net/mediastack/v1/news`)
- **Dosya:** `mediastack/mediastack_articles_raw.json`

### Gönderilen İstek Parametreleri
- `access_key` *(str)*: `MEDIASTACK_API_KEY`
- `keywords` *(str)*: Anahtar kelime sorgusu
- `languages` *(str)*: `"en"` *(Mediastack `tr` kodunu desteklemez — `422` döndürür)*
- `limit` *(int)*: Döndürülecek haber sayısı (`1`–`100`)
- `sort` *(str)*: `"published_desc"` *(veya `popularity`)*
- *(Opsiyonel)* `offset`, `categories` (`technology`, `science`), `countries`, `sources`, `date`

### Dönen Yanıt Parametreleri (JSON Alanları)
- `author` *(str | null)*: Yazar
- `title` *(str)*: Başlık
- `description` *(str)*: Haber özeti / gövdesi
- `url` *(str)*: Orijinal bağlantı
- `source` *(str)*: Kaynak site adı
- `image` *(str | null)*: Görsel URL'si
- `category` *(str)*: Kategori (`general`, `technology`, `business`, vb.)
- `language` *(str)*: Dil kodu (`en`)
- `country` *(str)*: Ülke kodu (`us`, `gb`, vb.)
- `published_at` *(str)*: ISO-8601 yayın tarihi

---

## 6. YouTube Video Arzı & Detayları (`SerpApi` · `https://serpapi.com/search.json`)
- **Dosyalar:** `youtube/youtube_videos_raw.json`, `youtube/youtube_video_details_raw.json`

### Gönderilen İstek Parametreleri
- **Arama (`engine=youtube`):** `search_query` *(str)*, `hl` (`en`/`tr`), `gl` (`us`/`tr`), `sp` *(sayfalama/filtre token'ı)*, `api_key`
- **Tekil Video Detayı (`engine=youtube_video`):** `v` *(video_id)*, `hl`, `gl`, `api_key`
- ** Çoklu Platform Video (`engine=google_videos`):** `q` *(str)*, `hl`, `gl`, `api_key`

### Dönen Yanıt Parametreleri (JSON Alanları)
- **Liste Öğesi (`youtube_videos_raw.json`):**
  - `video_id` *(str)*, `title` *(str)*, `link` *(str)*, `description` *(str)*
  - `channel` *(dict: `{name, channel_id, link, verified, thumbnail}`)*
  - `views` *(int)*, `length` *(str — `"13:25"`)*, `published_date` *(str — `"3 months ago"`)*
  - `extensions` *(list — `["CC", "4K"]`)*, `chapters` *(list)*, `thumbnail` *(dict)*, `position_on_page` *(int)*
- **Tekil Video Detayı (`youtube_video_details_raw.json`):**
  - `video_id`, `title`, `extracted_views` *(int)*, `extracted_likes` *(int)*, `extracted_comment_count` *(int)*, `published_date` *(kesin tarih: `"Jun 1, 2025"`)*, `length_seconds` *(int)*, `category` *(str)*, `description` *(dict)*, `chapters` *(list)*, `most_replayed` *(dict)*, `transcript` *(dict)*, `related_videos` *(list)*

---

## 7. Google Web, Kurslar (Udemy/Coursera), Forumlar, Scholar & Google News (`SerpApi`)
- **Dosyalar:** `google_web_courses_forums/google_web_courses_forums_raw.json`, `google_web_courses_forums/google_news_raw.json`

### Gönderilen İstek Parametreleri
- **Web & Kurslar (`engine=google`):** `q` *(örn. `'"Model Context Protocol" tutorial'` veya `'(site:udemy.com OR site:coursera.org) ...'`)*, `hl`, `gl`, `num`, `api_key`
- **Forumlar (`engine=google_forums`):** `q`, `hl`, `gl`, `api_key` *(Reddit, StackOverflow, Postman/GitHub topluluk tartışmaları)*
- **Akademik (`engine=google_scholar`):** `q`, `hl`, `as_ylo` *(başlangıç yılı)*, `api_key`
- **Google News (`engine=google_news`):** `q`, `hl`, `gl`, `api_key`

### Dönen Yanıt Parametreleri (JSON Alanları)
- **Organik Web / Kurs / Forum / Scholar (`google_web_courses_forums_raw.json`):**
  - `position` *(int)*, `title` *(str)*, `link` *(str)*, `displayed_link` *(str)*, `source` *(str)*
  - `snippet` *(str)*, `snippet_highlighted_words` *(list)*, `date` *(str)*, `displayed_meta` *(str — `"40+ comments · 1 year ago"`)*
  - `sitelinks` *(dict — alt forum soruları ve `answer_count`)*, `publication_info` *(dict — Scholar yazar/atıf özeti)*, `inline_links` *(dict — `cited_by` atıf sayısı)*, `resources` *(list — PDF bağlantıları)*
- **Google News (`google_news_raw.json`):**
  - `position` *(int)*, `title` *(str)*, `link` *(str)*, `source` *(dict: `{name, icon, authors}`)*, `date` *(str)*, `iso_date` *(str — tam UTC tarih)*, `thumbnail` *(str)*

---

## 8. Google Trends & Google Autocomplete (`SerpApi`)
- **Dosyalar:** `google_trends_and_autocomplete/google_trends_raw.json`, `google_trends_and_autocomplete/google_autocomplete_raw.json`

### Gönderilen İstek Parametreleri
- **Trends Zaman Serisi & İlgili Aramalar (`engine=google_trends`):** `q` *(str)*, `data_type` (`"TIMESERIES"` veya `"RELATED_QUERIES"`), `date` (`"today 3-m"`, `"today 12-m"`), `geo` *(opsiyonel ülke)*, `api_key`
- **Anlık Yükselenler (`engine=google_trends_trending_now`):** `geo` (`"US"`, `"TR"`), `hours` *(opsiyonel)*, `api_key`
- **Otomatik Tamamlama (`engine=google_autocomplete`):** `q` *(str)*, `hl`, `gl`, `api_key`

### Dönen Yanıt Parametreleri (JSON Alanları)
- **Trends (`google_trends_raw.json`):**
  - `interest_over_time.timeline_data[]`: `date` *(str)*, `timestamp` *(str — Unix epoch)*, `values[]` (`{query, value, extracted_value: 0..100}`)
  - `related_queries.rising[]` & `top[]`: `query` *(str)*, `value` (`"Breakout"` veya `"% artış"`), `extracted_value` *(int)*
  - `trending_searches[]`: `query` *(str)*, `start_timestamp` *(int)*, `active` *(bool)*, `search_volume` *(int)*, `increase_percentage` *(int)*, `categories` *(list)*, `trend_breakdown` *(list[str])*
- **Autocomplete (`google_autocomplete_raw.json`):**
  - `value` *(str — tamamlanan geliştirici arama ifadesi)*, `relevance` *(int — önem skoru)*, `type` *(str — `"QUERY"`)*, `serpapi_link` *(str)*
