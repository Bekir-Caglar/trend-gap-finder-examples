# PII Temizliği Mini Proje (`Microsoft Presidio` + `TR/Dev Regex` + `HMAC-SHA256`)

## 1. Sıfırdan Nedir ve Neden Yapıyoruz?

**PII (Personally Identifiable Information — Kişisel Olarak Tanımlanabilir Bilgi)**, tek başına ya da başka verilerle birleştirildiğinde gerçek bir kişiyi tanımlayabilen her türlü bilgidir: ad-soyad, e-posta, telefon, TCKN, IBAN, kredi kartı, IP adresi, kullanıcı adı ve geliştirici forumlarında yanlışlıkla paylaşılan API anahtarları (`sk-...`, `ghp_...`, `AKIA...`).

**PII Temizliği (Scrubbing / Anonymization)**, toplanan ham veriler veritabanına veya AI modellerine girmeden **hemen önce** bu hassas parçaları tespit edip maskeleme veya tek yönlü takma adlandırma işlemidir.

**Yapmasak ne olur?**
* Ham kişisel veriler veritabanına ve LLM bağlamına girer; **KVKK / GDPR** uyum riski doğar.
* Kullanıcıların forumlarda yanlışlıkla paylaştığı API anahtarları veya telefon/e-postalar sisteme kaydedilip eğitim müfredatı/kanıt ekranlarında dışarı sızabilir.

---

## 2. En Temelde Nasıl Çalışır? (4 Mekanizma)

1. **Düzenli İfadeler (Regex / Pattern Matching):**
   * Formatı belli olan verileri (`EMAIL_ADDRESS`, `IP_ADDRESS`, `TR_IBAN`, `TR_PHONE`, `DEV_API_KEY`: OpenAI `sk-...`, GitHub `ghp_...`, AWS `AKIA...`) milisaniyeler içinde yakalar.
2. **Matematiksel Doğrulama (Checksum) & Bağlam (Context):**
   * Sadece regex yetmez; örneğin rastgele 11 haneli bir sipariş numarası (`12345678901`) TCKN değildir.
   * `TurkishTcknRecognizer`, resmi TCKN 10. ve 11. hane mod-10 checksum kuralını doğrular; kredi kartında Luhn, IBAN'da Mod-97 çalışır. Böylece yanlış pozitifler (false positive) elenir.
3. **İstatistiksel / Sinir Ağı Tabanlı NER (`spaCy`):**
   * Microsoft Presidio altında çalışan `spaCy` (`en_core_web_sm`), metni token'lara bölüp cümle bağlamından formatı olmayan kişi isimlerini (`PERSON`) yakalar.
   * **Üretim Notu:** İngilizce eğitilmiş NER modelini Türkçe cümlelerde `PERSON` için çalıştırmak Türkçe kelimeleri yanlışlıkla isim sanar. Bu yüzden bu demoda İngilizce metinlerde tam Presidio, Türkçe metinlerde ise deterministik TR/Dev kuralları uygulanır.
4. **Anonymizer + `HMAC-SHA256` Yazar Takma Adlandırma (Pseudonymization):**
   * **Metin içi maskeleme:** Presidio `AnonymizerEngine`, tespit edilen aralıkları `<EMAIL_ADDRESS>`, `<TR_TCKN>`, `<DEV_API_KEY>` gibi yer tutucularla değiştirir.
   * **Yazar adı için `HMAC-SHA256`:** Reddit/X kullanıcı adını (`u/ahmet_backend`) tamamen silersek *"en az 10 farklı yazar konuşmuş mu?"* (`unique_authors >= 10`) kuralını hesaplayamayız. Düz `SHA-256` ise rainbow table saldırısına açıktır. `HMAC-SHA256`, kullanıcı adını sadece sunucuda tutulan gizli anahtarla (`secret`) karıştırarak geri döndürülemez ama deterministik bir kimlik (`usr_35550d9800f345dd`) üretir.

---

## 3. Hangi Dille Programlanmıştır? Hangi Bilgisayarlarda Çalışır?

| Bileşen | Yazıldığı Dil | Çalışma Ortamı & Donanım |
| :--- | :--- | :--- |
| **Microsoft Presidio** (`presidio-analyzer` / `anonymizer`) | **%100 Python** (MIT açık kaynak) | **Herhangi bir CPU** (Linux, macOS, Windows, Docker, Raspberry Pi). **GPU gerekmez.** |
| **`spaCy` (`en_core_web_sm`)** | **Python + Cython / C++** (`Thinc`, `blis`) | **CPU**, ~12 MB model boyutu, ~150–300 MB RAM. **GPU gerekmez.** |
| **Regex (`re`) & `hmac` / `hashlib`** | Python stdlib (**C** çekirdek) | **CPU**, mikrosaniye seviyesi. |

* **Ölçülen Hız (200 kayıt, standart CPU):**
  * Model yükleme: **~0.25 sn**
  * 200 doküman tarama: **~1.15 sn (~5.74 ms / doküman, 0 GPU VRAM)**

---

## 4. Veri Seti ve Dosyalar

* **Veri Seti:** [ai4privacy/pii-masking-200k](https://huggingface.co/datasets/ai4privacy/pii-masking-200k) veri setinden alınan 200 İngilizce sentetik PII kaydı + 5 Türkçe/Yazılımcı (TCKN, TR IBAN, TR Telefon, OpenAI/GitHub/AWS API Key, Reddit/X yazar adı) senaryosu.
* `pii_scrub_pipeline.py` — Presidio Analyzer/Anonymizer, checksum doğrulamalı `TurkishTcknRecognizer`, TR/Dev custom recognizer'lar ve `hash_author_hmac`.
* `data/ai4privacy_pii_sample.csv` — 200 kayıtlık PII veri seti örneklemi.
* `output/pii_scrub_report.json` — Tespit istatistikleri ve önce/sonra örneklerinin JSON raporu.

---

## 5. Çalıştırma

```bash
cd examples/pii_scrub_demo

# Varsayılan (eşik = 0.40, 200 kayıt)
uv run python pii_scrub_pipeline.py

# Daha sıkı güven eşiği ile dene
uv run python pii_scrub_pipeline.py --score-threshold 0.60
```

**Örnek Çıktı:**
* `ai4privacy` (200 kayıt): `126/200` kayıtta toplam `217` PII varlığı yakalandı (`PERSON`, `IP_ADDRESS`, `URL`, `PHONE_NUMBER`, `EMAIL_ADDRESS`, `IBAN_CODE`, `US_SSN`, `CREDIT_CARD`).
* TR + Yazılımcı senaryoları: Geçerli TCKN (`10000000146`) → `<TR_TCKN>`, geçersiz 11 haneli sipariş no (`12345678901`) → dokunulmadı; OpenAI/GitHub/AWS key → `<DEV_API_KEY>`; `u/ahmet_backend` iki farklı postta aynı `usr_35550d9800f345dd` HMAC hash'ini aldı.
