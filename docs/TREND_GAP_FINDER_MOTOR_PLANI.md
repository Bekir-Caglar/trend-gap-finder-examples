# Trend Gap Finder — Trend Motoru Planı (Embedding, BERTopic, BERTrend)

> Kapsam: Ham veri normalize edildikten sonra başlayan ve "hangi teknoloji/kavram yükseliyor?" sorusunu yanıtlayan analiz motoru. Kaynak toplama, kota ve arayüz için bkz. `TREND_GAP_FINDER_MIMARI.md`.
> LLM: yerel Qwen3.5-35B-A3B (OpenAI uyumlu endpoint).

---

## 1. Özet Karar

Motor **iki paralel izden** oluşur ve bunlar bir **füzyon katmanında** birleşir:

| İz | Neyi yakalar | Yöntem | Rol |
|---|---|---|---|
| **A. Varlık izi** | Adı belli teknolojiler ("Bun", "MCP", "uv") | Sözlük + NER ile eşleştirme → varlık bazlı zaman serisi → istatistik | **Birincil**: fırsat listesi bu izden çıkar |
| **B. Konu izi** | Henüz adı oturmamış kavramlar ("agent memory", "vibe coding") | Embedding → zaman dilimli BERTopic → BERTrend tarzı birleştirme ve sinyal sınıflandırma | **Keşif radarı**: yeni aday varlıklar üretir, bağlam sağlar |

**Neden ikisi birden?**
- BERTopic/BERTrend isimsiz kümeler üretir ("agent, tool, memory, context"). Ürün ise isimlendirilmiş teknoloji listesi istiyor. Bu yüzden tek başına yetmez.
- Varlık izi ise sadece adı geçen şeyleri sayar. Yeni bir kavram henüz tek bir isimle anılmıyorsa onu kaçırır. Konu izi bu boşluğu kapatır.
- İki iz aynı embedding altyapısını ve aynı popülerlik/sınıflandırma mantığını paylaşır. Böylece sonuçlar karşılaştırılabilir olur.

---

## 2. Araştırmadan Çıkan Temel Bulgular

### 2.1 BERTrend (RTE France, EMNLP 2024 FuturED çalıştayı)
- **Yöntem:** Korpusu zaman dilimlerine böler, **her dilime ayrı bir BERTopic** eğitir. Yeni dilimdeki konuları, önceki konuların merkez vektörleriyle **kosinüs benzerliği** üzerinden eşleştirir. Benzerlik eşiğin üzerindeyse konu birleştirilir, değilse yeni konu açılır.
- **Makaledeki ayarlar:**
  - embedding `all-mpnet-base-v2` (**sadece İngilizce**)
  - dilim süresi 2 gün (haber) / 7 gün (arXiv)
  - UMAP 5 bileşen, `n_neighbors=15`
  - HDBSCAN `min_cluster_size=2`, `min_samples=1`
  - birleştirme eşiği **α = 0.7**: ablasyonda 0.5–0.6 konuları çöktürüyor, 0.8+ aşırı parçalıyor
- **Popülerlik:**
  - Yeni bir konu, içerdiği doküman sayısıyla başlar.
  - Güncellenen bir konuya o dilimdeki doküman sayısı eklenir.
  - Güncellenmeyen bir konu üstel olarak söner: `p · e^(−λ·Δt²)`, λ = 0.01, Δt = son güncellemeden beri geçen gün.
- **Sınıflandırma:** Kayan pencere W içindeki tüm popülerlik değerlerinin 10. persentili (P10) ve medyanı (P50) hesaplanır.
  - `p < P10` → gürültü
  - `P10 ≤ p ≤ P50` ve eğim pozitif → **zayıf sinyal**
  - `p > P50` → **güçlü sinyal**
- **Sıfır-atış izleme:** Uzmanın tanımladığı konu açıklamalarına benzerliği 0.4–0.6'nın üzerinde olan dokümanlar o konuya sayılır.
- **LLM kullanımı:** Konuyu isimlendirmek için değil, sonradan yorumlamak için. Konu özeti, "ne değişti" analizi, etki ve senaryo analizi (GPT-4o).
- **Kısıtlar (makalenin kendi ifadesi):**
  - Hiperparametrelere hassas.
  - Zayıf sinyal ile gürültü çok benzer davranıyor.
  - Hazır bir doğruluk ölçütü yok; değerlendirme nitel.
  - Deneyler çok yıllık büyük korpuslarla yapılmış (184 bin haber, 367 bin özet).
  - Not: makalede eşikler bir yerde Q1/Q3, başka bir yerde P10/P50 olarak geçiyor. Algoritma P10/P50 kullanıyor.
- **Kod:** açık kaynak, Streamlit arayüzlü (`github.com/rte-france/BERTrend`).

### 2.2 BERTopic
- `merge_models` ile ayrı dilimlerde eğitilmiş modeller birleştirilebiliyor. Belgelere göre bu yöntem `partial_fit` tabanlı online öğrenmeden daha iyi sonuç veriyor (her model kendi UMAP/HDBSCAN'ini korur).
- Birleştirme eşiği (`min_similarity`) konu sayısını ciddi biçimde değiştiriyor.
- Konu temsilleri zincirlenebiliyor (c-TF-IDF → KeyBERTInspired/MMR → LLM). LLM temsilcisi, `base_url` ile **yerel OpenAI uyumlu sunucuya** bağlanabiliyor. Bu da Qwen3.5 ile doğrudan çalışır.

### 2.3 Embedding modeli
- **bge-m3** (BAAI, ~568M parametre):
  - Tek bir hesaplamada **üç çıktı** veriyor: dense vektör, **sparse kelime ağırlıkları** (BM25 benzeri, ek maliyetsiz) ve **multi-vector** (ColBERT tarzı).
  - Çok dilli, 8192 token bağlam.
  - Makale hibrit arama + yeniden sıralama öneriyor; örnek ağırlıklar dense/sparse/ColBERT için 0.4/0.2/0.4.
- **Qwen3-Embedding** ailesi (0.6B / 4B / 8B):
  - Çok dilli; 8B, haziran 2025 itibarıyla MTEB Multilingual'da 1. sırada (70.58).
  - 32K bağlam, talimat duyarlı (sorgu tarafında görev talimatı %1–5 iyileştirme sağlıyor).
  - MRL destekli: 0.6B'de çıktı boyutu 32–1024 arasında seçilebiliyor.
  - vLLM ve sentence-transformers ile çalışıyor.
  - Sadece dense vektör üretiyor; sparse çıktısı yok.
- **Türkçeye özel modeller:** TurkEmbed, TR-MTEB projesinin modeli, embeddingmagibu-200m, bge-m3'ün Türkçe ince ayarı (`turkce-embedding-bge-m3`). TÜBİTAK BİLGEM'in Bilge ailesinde embedding modeli duyurulmuş ama Hugging Face'te henüz yayınlanmış bir model görünmüyor.
- **Türkçe özelinde** modeller arası doğrudan karşılaştırma bulamadım. TR-MTEB benchmark'ı var (EMNLP 2025 Findings) ama sonuç tablolarına erişemedim. Bu yüzden model seçimi **kendi TR/EN değerlendirme setimizle** doğrulanmalı (bkz. §9).

### 2.4 Aday çıkarımı (NER)
- GLiNER multi v2.1: 209M parametre, Apache-2.0, sıfır-atış özel etiketler. Türkçe sıfır-atış başarısına dair doğrudan benchmark yok; kendi örneklerimizle test edilmeli.

### 2.5 Erken trend tespiti literatürü
- Ortaya çıkışın iki ana özelliği **yenilik** ve **büyüme**.
- Kleinberg burst modeli yaygın bir taban yöntem.
- Basit z-skor ile karşılaştıran doğrudan bir çalışma bulamadım. İkisini de kendi geriye dönük testimizde deneyeceğiz.

---

## 3. Motor Akışı

```
document (normalize, dil=en/tr, kaynak, tarih)
   │
   ├─► [E] Embedding (bge-m3: dense + sparse) ──► pgvector
   │        │
   │        ├─► Alaka filtresi (yazılım mı?)        prototip benzerliği + gerekirse Qwen
   │        ├─► Olay tekilleştirme                  aynı haberin farklı yazımları
   │        │
   │        └─► İZ B: Konu izi
   │              dilim bazlı BERTopic → merkez benzerliğiyle birleştirme (α)
   │              → popülerlik (sönümlü) → P10/P50 → gürültü / zayıf / güçlü
   │              → Qwen ile konu adı + "bu bir teknoloji mi?"
   │              → yeni aday varlıklar ─────────────┐
   │                                                 ▼
   └─► İZ A: Varlık izi                       Teknoloji kaydı (alias, onay)
         sözlük eşleştirme (Aho-Corasick)            ▲
         + GLiNER adayları ──────────────────────────┘
         → mention → signal_daily (kaynak normalize)
         → hız, ivme, z-skor, burst, popülerlik/P10-P50
                        │
                        ▼
              FÜZYON: varlık ↔ konu bağlantısı, kaynaklar arası teyit,
                      aşama (emerging/rising/mainstream/declining)
                        │
                        ▼
              Doğrulama kuyruğu (probe) → Fırsat skoru
```

---

## 4. Embedding Katmanı (ortak altyapı)

**Model seçimi:**
- **Varsayılan: `bge-m3`.** Dense (1024 boyut) ve sparse çıktıyı aynı geçişte üretir.
  - **Neden sparse önemli:** Bu projede teknoloji adlarının tam eşleşmesi kritik. "uv", "Bun", "Go", "Deno" gibi kısa adlarda dense vektör anlamı bulanıklaştırır: "Bun" ile "Deno" anlamca çok yakın düşer ama ikisi farklı teknoloji. Sparse kelime ağırlıkları bu ayrımı korur.
  - Çok dilli olduğu için EN ve TR aynı uzayda durur. Örneğin "Model Context Protocol nedir" (TR) ile "what is MCP" (EN) yakın düşer.
  - Hafif olduğu için günlük on binlerce dokümanı rahat işler; 8192 token bağlam Medium makaleleri için yeterli.
  - Ayrı bir BM25/anahtar kelime indeksine gerek bırakmaz.
- **Aday alternatifler:** `Qwen3-Embedding-0.6B` / `4B` (dense kalitesi güçlü, sparse yok), `turkce-embedding-bge-m3` (aynı mimari; Türkçe iyileşmiş olabilir, İngilizcede kayıp olup olmadığı ölçülmeli).
- **Türkçeye özel model ana model olarak kullanılmaz.** Nedenleri:
  - Keşif verisinin büyük kısmı İngilizce.
  - Asıl ihtiyaç **diller arası eşleşme**: TR başlık ile EN teknoloji kaydı aynı uzayda yakın düşmeli. EN ve TR için ayrı model kullanmak iki ayrı uzay yaratır; EN ve TR dokümanlar ortak kümelenemez, doğrudan karşılaştırılamaz.
  - TR'nin tek başına kritik olduğu yerler dar (TR haber, TR autocomplete, TR içerik başlıkları). Buralarda sorun çıkarsa ikinci bir model eklenir.
- **Karar yöntemi:** §9.1'deki küçük değerlendirme setinde adaylar karşılaştırılır; kazanan seçilir. Bilge embedding modeli yayınlanırsa sete eklenir.

**Dense ve sparse çıktının kullanım yerleri:**

| İş | Kullanılan çıktı |
|---|---|
| Konu modelleme (BERTopic, UMAP/HDBSCAN) | Sadece dense |
| Alaka filtresi, olay tekilleştirme, sıfır-atış izleme | Dense |
| Eş ad çözümleme | **Hibrit** (dense + sparse) |
| EN↔TR arz eşleme (TR başlık → varlık) | **Hibrit** |
| Varlık arama ("bu teknolojiden bahseden dokümanlar") | **Hibrit** |
| Yeniden sıralama (gerekirse, az sayıda adayda) | Multi-vector (ColBERT) |

Hibrit skor: `s = w_d · dense_cos + w_s · sparse_skor`. Başlangıç ağırlıkları 0.6 / 0.4; değerlendirme setinde ayarlanır. Multi-vector sadece belirsiz eşleşmelerde (ör. eş ad kararında ilk 5 aday) yeniden sıralama için açılır, rutin akışta kapalı tutulur (depolama maliyeti yüksek).

**Kullanım kuralları:**
- bge-m3 talimat almaz; dokümanlar ve sorgular aynı biçimde gömülür. İzleme konuları ve varlıklar için kısa ama açıklayıcı bir metin kullanılır. Örnek: `"Bun — JavaScript runtime and package manager"`.
- Uzun metinler (Medium) BERTrend'deki gibi **paragraflara bölünür**. Her paragraf ayrı gömülür ama sayımda ana dokümana eşlenir.
- Çok kısa metinler (<~20 karakter, autocomplete) konu izine **girmez**. Sadece varlık eşleştirmede kullanılır.
- Dense vektörler PostgreSQL **pgvector** ile (`vector(1024)`), sparse ağırlıklar aynı tabloda `sparsevec` (veya `token → ağırlık` JSONB) olarak `document_embedding` tablosunda tutulur. Model adı ve sürümü de saklanır; model değişirse yeniden gömme yapılır.

**Embedding'in diğer kullanımları:**

| Kullanım | Nasıl |
|---|---|
| Alaka filtresi | Haber akışındaki dokümanın "yazılım/geliştirici" prototip vektörlerine benzerliği. Eşik altı elenir, belirsiz olanlar Qwen'e sorulur. |
| Olay tekilleştirme | Aynı gün, kosinüs > ~0.9 olan haberler tek olaya bağlanır. Popülerlikte bağımsız kaynak sayısı olarak sayılır, şişirmez. |
| Eş ad çözümleme | Aday varlık ile kayıttaki varlıklar arasında hibrit arama. En yakın 5 aday gerekirse multi-vector ile yeniden sıralanır, sonra Qwen'e "aynı mı?" diye sorulur. |
| Sıfır-atış izleme | Ekibin tanımladığı geniş alanlar ("AI agent altyapısı", "Rust ekosistemi") BERTrend'deki gibi izlenir (dense, β ≈ 0.4–0.6). |
| EN↔TR arz eşleme | TR video/makale başlıklarının hangi varlığa ait olduğu, hibrit skorla. Dense kısım anlamı (anahtar kelime tutmasa bile), sparse kısım teknoloji adının kendisini yakalar. |

---

## 5. İz B: Konu İzi (BERTopic + BERTrend mantığı)

### 5.1 Girdi kuralı (kritik)
Konu izine **sadece keşif (`discover`) dokümanları** girer: Reddit akışları, NewsAPI/Mediastack domain akışları, Medium topfeeds, GNews TR akışı.

**Doğrulama (`probe`) sonuçları asla girmez.** Onlar zaten belirli bir aday için sorgulanmış veriler. Konu izine girerlerse o adayın popülerliğini yapay olarak şişirirler; sistem kendi sorduğu soruyu trend sanar.

### 5.2 Dilimleme ve parametreler (başlangıç değerleri)

| Parametre | Başlangıç | Gerekçe |
|---|---|---|
| Dilim süresi | **1 gün** (Reddit + haber hacmi yeterliyse), değilse 2 gün | Makalede haber için 2 gün kullanılmış; Reddit ile hacmimiz daha yüksek |
| Pencere W | **14 gün** | Makaleye göre bir hafta–bir ay aralığı eşikleri çok değiştirmiyor |
| UMAP | `n_components=5`, `n_neighbors=15`, `metric=cosine` | Makale varsayılanı |
| HDBSCAN | `min_cluster_size=5`, `min_samples=2` | Makaledeki 2/1 çok gürültülü küçük konu üretir; çok kaynaklı ve gürültülü veride biraz yükseltildi, ayarlanacak |
| Birleştirme eşiği α | **0.7** (0.6–0.75 aralığında ayarlanacak) | Makale ablasyonu |
| Sönüm λ | 0.01 (Δt² ile) | Makale değeri |
| Sınıflandırma | P10 / P50 + pencere içi eğim | Makale algoritması |
| Konu temsili | c-TF-IDF (1–2 gram) → KeyBERTInspired → **Qwen3.5 etiketleme** | Anahtar kelimeler + okunabilir ad |

### 5.3 Uygulama yolu
1. **Prototip:** `rte-france/BERTrend` kütüphanesi doğrudan denenir. Embedding modeli bge-m3'ün dense çıktısıyla değiştirilir (vektörler önceden hesaplanıp verilir), veri bizim `document` tablomuzdan verilir. Amaç, yaklaşımın bizim veride anlamlı konu üretip üretmediğini hızlıca görmek.
2. **Üretim:** Ya kütüphane bir adaptörle sarılır, ya da aynı mantık (dilim başına BERTopic + merkez benzerliğiyle birleştirme + sönümlü popülerlik + P10/P50) kendi `trends/topic_track` modülümüzde yazılır. Karar prototip sonucuna göre verilir. Ölçüt: çok kaynak, kaynak ağırlığı ve varlık bağlantısı ihtiyaçlarımızı kütüphane karşılıyor mu?

### 5.4 Konu izine eklenecek iyileştirmeler
- **Kaynak çeşitliliği:** Popülerlik ham doküman sayısı yerine, **bağımsız kaynak ve yazar** sayısıyla ağırlıklandırılır. Aynı subreddit'te 50 post ile 5 farklı subreddit ve 3 haber sitesi aynı ağırlıkta olmamalı.
- **Konu kimliği kayması:** Birleştirmede, BERTrend'deki gibi ilk görülen merkez yerine **güncellenen merkez** (hareketli ortalama) denenir. Böylece yavaş evrilen konular kopmaz. Bu deneysel bir değişiklik; geriye dönük testte iki yöntem karşılaştırılır.
- **Qwen ile yorumlama** (sadece zayıf ve güçlü sinyallerde, gürültüde değil):
  - konu adı (TR + EN)
  - `is_technology` + içerdiği adlandırılmış varlıklar → teknoloji kaydına aday olarak düşer
  - "son 7 günde ne değişti?" özeti (teknoloji kartında kullanılır)

### 5.5 Konu izinin çıktısı
`topic_state` tablosu: konu id, dilim, popülerlik, sınıf (gürültü/zayıf/güçlü), eğim, anahtar kelimeler, Qwen etiketi, bağlı varlıklar.

---

## 6. İz A: Varlık İzi

### 6.1 Eşleştirme
1. **Sözlük:** Onaylı varlıkların tüm eş adları (büyük/küçük harf, tire/boşluk, `.js` gibi varyantlarla) Aho-Corasick ile taranır. Belirsiz kısa adlar ("Go", "Rust", "Bun") için **bağlam kuralı** uygulanır: yazılım bağlam kelimeleriyle birlikte geçmeli veya dokümanın varlık açıklamasına dense benzerliği eşiği geçmeli.
2. **Aday çıkarımı:** Eşleşmeyen dokümanlarda GLiNER (etiketler: `software`, `programming language`, `framework`, `library`, `developer tool`, `AI model`, `protocol`, `cloud service`). Buna ek olarak ani artan n-gram'lar, yeni Medium etiketleri, Trends rising sorguları ve konu izinden gelen adlar.
3. **Aday eşiği:** En az N doküman, en az 2 gün, en az 2 bağımsız yazar/kaynak. Sonra Qwen ile sınıflandırma ve eş ad kontrolü yapılır, ardından insan onayı.

### 6.2 Sinyal normalizasyonu (kritik)
Kaynakların günlük hacmi dalgalanır (hafta sonu Reddit düşer, NewsAPI'de bir gün fazla makale gelir). Bu yüzden ham sayı yerine **pay (share of voice)** kullanılır:

```
pay(varlık, kaynak, gün) = bahsedilme(varlık, kaynak, gün) / toplam_doküman(kaynak, gün)
```

Bunun yanında bağımsız yazar sayısı ve bağımsız topluluk (subreddit/domain) sayısı da tutulur. Bu, bot ve spam şişirmesine karşı korur.

### 6.3 Trend istatistikleri (varlık × kaynak)

| Ölçüm | Tanım | Ne işe yarar |
|---|---|---|
| Yenilik | İlk görülmeden bu yana geçen gün | Yeni varlıkları öne çıkarır |
| Hız | 7 günlük ort. / 28 günlük ort. (pay üzerinden) | Ani yükselişi gösterir |
| İvme | Haftalık eğimdeki değişim | Hızlanmayı gösterir |
| Anomali | Kendi geçmişine göre robust z-skor (median/MAD) | Olağandışı günleri işaretler |
| Burst | Kleinberg iki durumlu model (deneysel) | Z-skora alternatif; geriye dönük testte karşılaştırılır |
| BERTrend popülerliği | Aynı sönümlü popülerlik + P10/P50 | Konu iziyle aynı dilde sınıf verir |
| Trends | SerpApi Google Trends (global + TR) haftalık seri | Arama talebi; geçmişi uzun olduğu için geriye dönük test için de kullanılır |

Yeni varlıklarda geçmiş yoktur, z-skor anlamsızdır. Bu durumda **yenilik + mutlak eşik + teyit** kullanılır.

---

## 7. Füzyon Katmanı

**Varlık ↔ konu bağlantısı:** Bir varlığın bahsedildiği dokümanların hangi konularda yoğunlaştığı hesaplanır. Böylece bir varlığın hangi kavram etrafında konuşulduğu görünür (teknoloji kartında bağlam olarak). Ayrıca zayıf sinyal bir konudaki hiçbir varlığa bağlanmayan dokümanlar yeni aday kaynağıdır.

**Kaynaklar arası teyit:** Aynı 7 günlük pencerede pozitif hız gösteren bağımsız kaynak grubu sayısı:
`{Reddit}`, `{NewsAPI, Mediastack, GNews}`, `{Medium}`, `{Trends}`, `{X (sadece probe)}`.

**Aşama kuralı (başlangıç):**

| Aşama | Koşul |
|---|---|
| `emerging` | Yeni veya düşük taban; Reddit/Medium'da pozitif hız ve zayıf/güçlü sinyal; haber payı düşük |
| `rising` | En az 2 kaynak grubunda pozitif hız; haber ve/veya Trends yükselişte |
| `mainstream` | Yüksek ve istikrarlı pay; hız ≈ 1 |
| `declining` | Hız < 1 ve eğim negatif (birkaç hafta üst üste) |

**Momentum skoru (fırsat skoruna girer):** Hız, ivme, teyit sayısı ve yeniliğin ağırlıklı birleşimi. Ağırlıklar geriye dönük testte ayarlanır.

**Doğrulama kuyruğu (probe):** `emerging` ve `rising` varlıklar momentum'a göre sıralanır, günlük SerpApi/X bütçesine göre ilk K tanesi doğrulamaya gönderilir.

---

## 8. Qwen3.5'in Motordaki Görevleri

| Görev | Nerede | Not |
|---|---|---|
| Konu etiketleme | İz B, zayıf/güçlü konular | BERTopic LLM temsilcisi, `base_url` ile yerel sunucu; düşünme kapalı |
| Teknoloji mi? + varlık çıkarma | İz B konuları, İz A adayları | JSON şeması zorunlu |
| Eş ad kararı | Teknoloji kaydı | Embedding kNN'den gelen 5 aday ile |
| Alaka filtresi (belirsizler) | Embedding filtresinin gri bölgesi | Sadece eşiğe yakın dokümanlar |
| "Ne değişti?" özeti | Teknoloji kartı | Düşünme açık |

Sayısal kararları (sınıf, aşama, skor) LLM vermez.

---

## 9. Değerlendirme ve Ayar

### 9.1 Embedding seçimi için küçük değerlendirme seti
- ~300 doküman (TR + EN karışık, farklı kaynaklardan), elle etiketlenir: hangi varlık/konu, yazılımla ilgili mi.
- Sete özellikle **zor örnekler** konur: kısa ve belirsiz adlar ("Bun", "uv", "Go"), birbirine benzeyen teknolojiler ("Bun" / "Deno"), sadece kısaltmayla geçenler ("MCP"), Türkçe ekli yazımlar ("Kubernetes'e", "Next.js'te").
- **Ölçütler:**
  - alaka filtresi doğruluğu
  - EN↔TR eşleme isabeti (TR başlık → doğru varlık, top-1/top-5)
  - eş ad çözümleme isabeti
  - kümeleme saflığı
  - Her ölçüt bge-m3 için hem **sadece dense** hem **hibrit** olarak ayrı raporlanır; sparse'ın katkısı böylece görülür.
- **Adaylar:** bge-m3 (varsayılan), turkce-embedding-bge-m3, Qwen3-Embedding-0.6B, Qwen3-Embedding-4B; yayınlanırsa Bilge embedding.

### 9.2 Geriye dönük test
- **Kontrol listesi:** Yakın geçmişte yükselmiş 10–20 teknoloji (yükselişin başlangıç tarihi bilinen) ve hiç yükselmemiş kontrol grubu.
- **Veri:**
  - Google Trends (SerpApi) uzun geçmiş sağlar.
  - Diğer API'lerin geçmiş derinliği sınırlı ve plana bağlı olabilir. Reddit listeleme uçları da geçmişe sınırlı iner. Bu yüzden her kaynağın erişilebilir geçmişi ilk iş olarak **doğrulanmalı**.
  - Yeterli geçmiş yoksa sistem canlıya alındıktan sonra **ileriye dönük** değerlendirme yapılır: haftalık listeler arşivlenir, 4–8 hafta sonra hangilerinin gerçekten yükseldiğine bakılır.
- **Ölçütler:**
  - **Öncelik süresi:** `emerging` işaretinin ana akım haber/Trends zirvesinden kaç gün önce geldiği
  - **Precision@K:** haftalık ilk 20 listenin kaçı insan değerlendirmesinde gerçek ve yeni teknoloji
  - **Gürültü oranı:** zayıf sinyal olarak işaretlenip 4 hafta içinde sönenlerin payı (BERTrend'in bilinen zayıflığı)
- **Ayarlanacak parametreler:** α, W, `min_cluster_size`, hız/z eşikleri, momentum ağırlıkları. Grid arama, ölçüt olarak Precision@K + öncelik süresi.

### 9.3 Sürekli geri bildirim
Onay kuyruğundaki insan kararları ("teknoloji değil", "aynı şey", "içerik üretelim") etiketli veri olarak saklanır. Bunlar eşik ayarında ve ileride Qwen prompt'larının örnekli (few-shot) iyileştirmesinde kullanılır.

---

## 10. Teknik Bileşenler

| Bileşen | Seçim |
|---|---|
| Embedding | bge-m3 (FlagEmbedding: dense + sparse + multi-vector); alternatifler değerlendirme setinde |
| Vektör deposu | PostgreSQL + pgvector (`vector` dense, `sparsevec` sparse) |
| Konu modeli | BERTopic (UMAP + HDBSCAN + c-TF-IDF + KeyBERTInspired + LLM temsilcisi) |
| Trend çerçevesi | BERTrend mantığı (prototipte `rte-france/BERTrend`) |
| NER | GLiNER multi (TR başarısı test edilecek) |
| Sözlük eşleştirme | pyahocorasick |
| İstatistik | polars + numpy/scipy; Kleinberg için hafif bir uygulama |
| LLM | Qwen3.5-35B-A3B, OpenAI uyumlu endpoint, JSON şema zorlaması |

**Kaynak tahmini:** bge-m3 ve Qwen3.5-35B-A3B aynı GPU sunucusunda çalıştırılabilir. bge-m3 küçük olduğu için LLM'in yanında az bellek tutar. Embedding işi batch ve gece; LLM işleri sadece filtrelenmiş az sayıda kayıtta. Prototipte bge-m3 CPU'da da çalışır (yavaş ama yeterli). LLM için `MockBackend` kullanılır.

---

## 11. Uygulama Sırası

1. **Embedding altyapısı:** pgvector şeması (dense + sparse), bge-m3 gömme işi, paragraf bölme, hibrit arama fonksiyonu; değerlendirme seti (300 doküman) ve model karşılaştırması
2. **Varlık izi v1:** sözlük eşleştirme, pay normalizasyonu, hız/ivme/z-skor, teyit, aşama kuralları
3. **Konu izi prototipi:** BERTrend kütüphanesi + bge-m3 dense vektörleri ile birkaç haftalık keşif verisinde deneme; konu etiketleme (önce mock, sonra Qwen)
4. **Füzyon:** varlık ↔ konu bağlantısı, konu izinden aday üretimi, momentum skoru, probe kuyruğu
5. **Değerlendirme:** Trends ile geriye dönük test + ileriye dönük haftalık arşiv; parametre ayarı
6. **Üretimleştirme kararı:** BERTrend kütüphanesini sarmak mı, kendi modülümüzü yazmak mı (prototip bulgularına göre)

---

## Kaynaklar
- BERTrend makalesi: https://arxiv.org/html/2411.05930v2 — kod: https://github.com/rte-france/BERTrend
- BERTopic: https://github.com/maartengr/bertopic — model birleştirme belgesi: https://huggingface.co/kisejin/TopicModelingRepo/blob/main/BERTopic/docs/getting_started/merge/merge.md — LLM temsilcisi: https://maartengr.github.io/BERTopic/api/representation/openai.html
- bge-m3 (M3-Embedding): https://arxiv.org/pdf/2402.03216.pdf · https://build.nvidia.com/baai/bge-m3/modelcard
- Türkçe embedding modelleri: TurkEmbed https://arxiv.org/abs/2511.08376v1 · TR-MTEB modeli https://huggingface.co/trmteb/turkish-embedding-model · turkce-embedding-bge-m3 https://huggingface.co/nezahatkorkmaz/turkce-embedding-bge-m3 · embeddingmagibu https://huggingface.co/papers/2605.29992
- Qwen3 Embedding: https://arxiv.org/html/2506.05176v3 · https://qwenlm.github.io/blog/qwen3-embedding · https://huggingface.co/Qwen/Qwen3-Embedding-0.6B · https://huggingface.co/Qwen/Qwen3-Embedding-4B
- TR-MTEB (Türkçe embedding benchmark'ı): https://aclanthology.org/2025.findings-emnlp.471/
- GLiNER: https://raw.githubusercontent.com/urchade/GLiNER/main/README.md · https://aclanthology.org/2024.naacl-long.300
- Erken trend / burst tespiti: https://arxiv.org/pdf/1912.08928 · https://arxiv.org/pdf/1110.2899
