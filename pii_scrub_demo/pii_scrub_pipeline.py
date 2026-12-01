"""KVKK / GDPR Uyumlu PII Temizliği Pipeline'ı: Microsoft Presidio + Custom TR/Dev Regex + HMAC-SHA256.

Bu script, Trend Gap Finder projesindeki PII (Personally Identifiable Information —
Kişisel Olarak Tanımlanabilir Bilgi) temizliği katmanını:
  1) HuggingFace `ai4privacy/pii-masking-200k` veri setinden alınan 200 gerçekçi kayıt,
  2) Türkçe (TCKN, TR IBAN, TR Telefon) + Yazılımcı (API Key, Reddit/X yazar adı) senaryoları
üzerinde adım adım gösterir.

Çalıştırma:
    uv run python pii_scrub_pipeline.py
    uv run python pii_scrub_pipeline.py --score-threshold 0.45 --limit 200
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from presidio_analyzer import AnalyzerEngine, EntityRecognizer, Pattern, PatternRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# =============================================================================
# YAPILANDIRMA SABİTLERİ
# =============================================================================

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "ai4privacy_pii_sample.csv"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "output" / "pii_scrub_report.json"

# DEFAULT_SCORE_THRESHOLD (0.0 - 1.0 arası):
# Presidio'nun bir span'ı PII olarak maskelemesi için gereken minimum güven skoru.
# - 0.40: Daha agresif (daha az PII kaçar, biraz daha fazla false positive olabilir).
# - 0.60: Daha muhafazakâr (yalnızca yüksek güvenli eşleşmeleri maskeler).
DEFAULT_SCORE_THRESHOLD = 0.40

# Gerçek üretim ortamında bu anahtar ASLA koda yazılmaz; .env / Vault / KMS'ten gelir.
DEMO_HMAC_SECRET = os.environ.get("PII_HMAC_SECRET", "demo-only-rotate-in-prod-secret-key")

# İngilizce metinler için tam Presidio (spaCy EN NER + Regex + Checksum)
EN_TARGET_ENTITIES: list[str] = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IP_ADDRESS",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_SSN",
    "URL",
    "TR_TCKN",
    "TR_IBAN",
    "TR_PHONE",
    "DEV_API_KEY",
]

# Türkçe metinlerde İngilizce spaCy NER (`PERSON`) ve ABD `PHONE_NUMBER` kuralını
# çalıştırmak Türkçe kelimelerde yanlış pozitif üretir. Bu yüzden TR metinlerde
# yalnızca deterministik + TR/Dev odaklı kurallar çalıştırılır.
TR_TARGET_ENTITIES: list[str] = [
    "EMAIL_ADDRESS",
    "IP_ADDRESS",
    "CREDIT_CARD",
    "IBAN_CODE",
    "TR_TCKN",
    "TR_IBAN",
    "TR_PHONE",
    "DEV_API_KEY",
]


# =============================================================================
# VERİ MODELLERİ
# =============================================================================


@dataclass(frozen=True)
class PiiSampleRecord:
    """CSV'den okunan tek bir PII test kaydı."""

    record_id: str
    language: str
    source_text: str
    ground_truth_labels: tuple[str, ...]


@dataclass(frozen=True)
class ScrubResult:
    """Tek bir metnin temizlenme (anonymization) çıktısı."""

    record_id: str
    original_text: str
    scrubbed_text: str
    detected_entities: list[dict[str, object]]
    author_hash: str | None = None


# =============================================================================
# ÖZEL (CUSTOM) RECOGNIZER'LAR: TR (KVKK) + YAZILIMCI SIZINTILARI
# =============================================================================


class TurkishTcknRecognizer(EntityRecognizer):
    """T.C. Kimlik Numarası (TCKN) tanıyan ve resmi checksum algoritmasını doğrulayan recognizer.

    Neden sadece regex yetmez?
    11 haneli herhangi bir sayı (ör. telefon, sipariş no, timestamp) regex'e takılabilir.
    TCKN'nin 10. ve 11. haneleri matematiksel mod-10 kuralına uyar; bunu doğrulayarak
    yanlış pozitifleri (false positive) %99 oranında eleriz.
    """

    def __init__(self) -> None:
        super().__init__(
            supported_entities=["TR_TCKN"],
            supported_language="en",
            name="TurkishTcknRecognizer",
        )
        import re

        self._pattern = re.compile(r"\b[1-9]\d{10}\b")

    @staticmethod
    def is_valid_tckn(candidate: str) -> bool:
        """Resmi TCKN 10. ve 11. hane doğrulama kuralı."""
        if len(candidate) != 11 or not candidate.isdigit() or candidate[0] == "0":
            return False
        digits = [int(ch) for ch in candidate]
        odd_sum = sum(digits[0:9:2])   # 1, 3, 5, 7, 9. haneler
        even_sum = sum(digits[1:8:2])  # 2, 4, 6, 8. haneler
        digit_10 = ((odd_sum * 7) - even_sum) % 10
        digit_11 = sum(digits[:10]) % 10
        return digits[9] == digit_10 and digits[10] == digit_11

    def load(self) -> None:
        return None

    def analyze(self, text: str, entities: list[str], nlp_artifacts=None) -> list[RecognizerResult]:
        results: list[RecognizerResult] = []
        for match in self._pattern.finditer(text):
            candidate = match.group(0)
            if self.is_valid_tckn(candidate):
                results.append(
                    RecognizerResult(
                        entity_type="TR_TCKN",
                        start=match.start(),
                        end=match.end(),
                        score=0.95,
                    )
                )
        return results


def build_custom_recognizers() -> list[EntityRecognizer]:
    """Türkiye (KVKK) ve geliştirici forumları (Reddit/X) için özel kural seti."""
    tr_iban = PatternRecognizer(
        supported_entity="TR_IBAN",
        name="TurkishIbanRecognizer",
        patterns=[
            Pattern(
                name="tr_iban_pattern",
                regex=r"\bTR\d{2}(?:\s?\d{4}){5}\s?\d{2}\b",
                score=0.95,
            )
        ],
    )

    tr_phone = PatternRecognizer(
        supported_entity="TR_PHONE",
        name="TurkishPhoneRecognizer",
        patterns=[
            Pattern(
                name="tr_mobile_pattern",
                regex=r"(?:\+90|0)\s?5\d{2}[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}\b",
                score=0.90,
            )
        ],
    )

    dev_api_key = PatternRecognizer(
        supported_entity="DEV_API_KEY",
        name="DeveloperApiKeyRecognizer",
        patterns=[
            Pattern(
                name="openai_or_stripe_key",
                regex=r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{20,}\b",
                score=0.95,
            ),
            Pattern(
                name="github_pat",
                regex=r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
                score=0.95,
            ),
            Pattern(
                name="aws_access_key",
                regex=r"\bAKIA[0-9A-Z]{16}\b",
                score=0.95,
            ),
        ],
    )

    return [TurkishTcknRecognizer(), tr_iban, tr_phone, dev_api_key]


# =============================================================================
# HMAC-SHA256 YAZAR TAKMA ADLANDIRMA (PSEUDONYMIZATION)
# =============================================================================


def hash_author_hmac(platform: str, username: str, secret: str = DEMO_HMAC_SECRET) -> str:
    """Kullanıcı adını geri döndürülemez ama tutarlı (deterministik) HMAC-SHA256 özetine çevirir.

    Neden düz SHA-256 yerine HMAC-SHA256?
    - Düz SHA-256 ile saldırgan bilinen Reddit/X kullanıcı adlarını deneyerek (rainbow table)
      kimin kim olduğunu bulabilir.
    - HMAC, yalnızca sunucuda tutulan gizli anahtar (secret) ile karıştırıldığı için
      dışarıdan tersine çevrilemez; ama aynı yazarın 5 farklı postu aynı hash'i üretir.
      Böylece KVKK'yı ihlal etmeden `unique_authors >= 10` kapısı hesaplanabilir.
    """
    normalized = f"{platform.strip().lower()}:{username.strip().lower().lstrip('@')}"
    digest = hmac.new(
        key=secret.encode("utf-8"),
        msg=normalized.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).hexdigest()
    return f"usr_{digest[:16]}"


# =============================================================================
# PRESIDIO ENGINE KURULUMU
# =============================================================================


def create_presidio_engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    """Hafif CPU modeli (`en_core_web_sm`) ve özel recognizer'larla Presidio başlatır."""
    nlp_config = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    }
    provider = NlpEngineProvider(nlp_configuration=nlp_config)
    nlp_engine = provider.create_engine()

    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    for recognizer in build_custom_recognizers():
        analyzer.registry.add_recognizer(recognizer)

    anonymizer = AnonymizerEngine()
    return analyzer, anonymizer


def scrub_text(
    text: str,
    analyzer: AnalyzerEngine,
    anonymizer: AnonymizerEngine,
    score_threshold: float,
    entities: list[str] = EN_TARGET_ENTITIES,
) -> tuple[str, list[dict[str, object]]]:
    """Tek bir metinde PII varlıklarını tespit eder ve `<ENTITY_TYPE>` ile maskeler."""
    results = analyzer.analyze(
        text=text,
        language="en",
        entities=entities,
        score_threshold=score_threshold,
    )

    operators = {
        entity: OperatorConfig("replace", {"new_value": f"<{entity}>"})
        for entity in entities
    }
    anonymized = anonymizer.anonymize(
        text=text,
        analyzer_results=results,
        operators=operators,
    )

    detected = [
        {
            "entity_type": r.entity_type,
            "score": round(r.score, 3),
            "span": text[r.start : r.end],
            "start": r.start,
            "end": r.end,
        }
        for r in sorted(results, key=lambda item: item.start)
    ]
    return anonymized.text, detected


# =============================================================================
# VERİ YÜKLEME & TR/DEV TEST SENARYOLARI
# =============================================================================


def load_ai4privacy_sample(csv_path: Path, limit: int) -> list[PiiSampleRecord]:
    """HuggingFace `ai4privacy/pii-masking-200k` CSV örneğini yükler."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {csv_path}")

    records: list[PiiSampleRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            labels = tuple(lbl for lbl in row["labels"].split(",") if lbl)
            records.append(
                PiiSampleRecord(
                    record_id=f"hf_{row['id']}",
                    language=row["language"],
                    source_text=row["source_text"],
                    ground_truth_labels=labels,
                )
            )
            if len(records) >= limit:
                break
    return records


TR_DEV_SCENARIOS: list[dict[str, str]] = [
    {
        "id": "tr_01",
        "platform": "reddit",
        "author": "u/ahmet_backend",
        "text": "FastAPI prod logunda yanlışlıkla OpenAI anahtarım sk-proj-9xK2mPqR8vL4nW7zT3cB5fH1jD6gY0sA sızdı, ulaşmak isteyen ahmet.yilmaz@example.com yazabilir.",
    },
    {
        "id": "tr_02",
        "platform": "reddit",
        "author": "u/ahmet_backend",  # Aynı yazar — aynı HMAC hash üretmeli!
        "text": "Destek için 0532 456 78 90 numarasından aradım, sunucu IP 192.168.14.22 üzerinde timeout alıyorum.",
    },
    {
        "id": "tr_03",
        "platform": "x",
        "author": "@zeynep_ml",
        "text": "Fatura için TR33 0006 1005 1978 6457 8413 26 IBAN'ına gönderim yapıldı. TCKN: 10000000146 (geçerli checksum) ama sipariş no 12345678901 (geçersiz TCKN, maskelenmemeli!).",
    },
    {
        "id": "tr_04",
        "platform": "reddit",
        "author": "u/dev_kerem",
        "text": "GitHub Actions token ghp_AbCdEfGhIjKlMnOpQrStUvWxYz123456 ve AWS key AKIAIOSFODNN7EXAMPLE .env dosyasından commit edilmiş.",
    },
    {
        "id": "tr_05",
        "platform": "x",
        "author": "@mehmet_ai",
        "text": "Qwen3.5-35B-A3B vLLM kurulumu RTX 5090 üzerinde 180 tok/s veriyor, hiçbir kişisel veri yok.",
    },
]


# =============================================================================
# ANA ÇALIŞTIRICI (CLI)
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Presidio + Custom TR/Dev Regex + HMAC-SHA256 PII Temizliği Demosu"
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--score-threshold", type=float, default=DEFAULT_SCORE_THRESHOLD)
    parser.add_argument("--limit", type=int, default=200)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print("Presidio Analyzer (spaCy en_core_web_sm) + Özel TR/Dev Recognizer'lar yükleniyor...")
    t_load_start = time.perf_counter()
    analyzer, anonymizer = create_presidio_engines()
    load_sec = time.perf_counter() - t_load_start
    print(f"Hazır ({load_sec:.2f} sn, tamamen CPU — 0 GPU VRAM).\n")

    # 1. Bölüm: HuggingFace ai4privacy Veri Seti Benchmark'ı
    records = load_ai4privacy_sample(args.data, args.limit)
    entity_counts: Counter[str] = Counter()
    hf_results: list[ScrubResult] = []
    docs_with_pii = 0

    t_start = time.perf_counter()
    for rec in records:
        scrubbed, detected = scrub_text(rec.source_text, analyzer, anonymizer, args.score_threshold)
        if detected:
            docs_with_pii += 1
        for item in detected:
            entity_counts[str(item["entity_type"])] += 1
        hf_results.append(
            ScrubResult(
                record_id=rec.record_id,
                original_text=rec.source_text,
                scrubbed_text=scrubbed,
                detected_entities=detected,
            )
        )
    elapsed_sec = time.perf_counter() - t_start
    ms_per_doc = (elapsed_sec / max(len(records), 1)) * 1000

    print("=" * 72)
    print(f"1) ai4privacy/pii-masking-200k Örneklemi ({len(records)} kayıt)")
    print("=" * 72)
    print(f"Toplam Süre       : {elapsed_sec:.2f} sn ({ms_per_doc:.2f} ms / doküman)")
    print(f"PII Bulunan Kayıt : {docs_with_pii} / {len(records)} (%{(docs_with_pii / len(records)) * 100:.1f})")
    print("Tespit Edilen Varlık Dağılımı:")
    for ent, count in entity_counts.most_common():
        print(f"  - {ent:<18}: {count}")

    print("\nÖrnek Temizlemeler (ai4privacy):")
    shown = 0
    for res in hf_results:
        if len(res.detected_entities) >= 2 and shown < 4:
            shown += 1
            print(f"\n  [{res.record_id}]")
            print(f"  ÖNCE : {res.original_text[:130]}")
            print(f"  SONRA: {res.scrubbed_text[:130]}")

    # 2. Bölüm: TR (KVKK) + Yazılımcı Senaryoları + HMAC Yazar Hash
    print("\n" + "=" * 72)
    print("2) TR (KVKK) + Yazılımcı Senaryoları & HMAC-SHA256 Yazar Maskeleme")
    print("=" * 72)
    tr_results: list[ScrubResult] = []
    unique_hashes: set[str] = set()

    for item in TR_DEV_SCENARIOS:
        author_hash = hash_author_hmac(item["platform"], item["author"])
        unique_hashes.add(author_hash)
        scrubbed, detected = scrub_text(
            item["text"], analyzer, anonymizer, args.score_threshold, entities=TR_TARGET_ENTITIES
        )
        tr_results.append(
            ScrubResult(
                record_id=item["id"],
                original_text=item["text"],
                scrubbed_text=scrubbed,
                detected_entities=detected,
                author_hash=author_hash,
            )
        )
        ent_summary = ", ".join(f"{d['entity_type']}" for d in detected) or "Yok (Temiz)"
        print(f"\n  [{item['id']}] Yazar: {item['author']} -> {author_hash}")
        print(f"  ÖNCE  : {item['text']}")
        print(f"  SONRA : {scrubbed}")
        print(f"  BULGU : {ent_summary}")

    print(
        f"\n  HMAC Benzersiz Yazar Sayımı: {len(TR_DEV_SCENARIOS)} gönderi -> "
        f"{len(unique_hashes)} benzersiz yazar (u/ahmet_backend 2 postta aynı hash'i aldı!)"
    )

    # JSON Raporunu Kaydet
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "config": {
            "dataset": str(args.data.name),
            "records_processed": len(records),
            "score_threshold": args.score_threshold,
            "spacy_model": "en_core_web_sm",
        },
        "performance": {
            "model_load_sec": round(load_sec, 3),
            "total_scrub_sec": round(elapsed_sec, 3),
            "ms_per_doc": round(ms_per_doc, 2),
        },
        "ai4privacy_summary": {
            "docs_with_pii": docs_with_pii,
            "entity_counts": dict(entity_counts.most_common()),
            "sample_examples": [asdict(r) for r in hf_results if r.detected_entities][:10],
        },
        "tr_dev_scenarios": {
            "total_posts": len(TR_DEV_SCENARIOS),
            "unique_author_hashes": len(unique_hashes),
            "results": [asdict(r) for r in tr_results],
        },
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapor kaydedildi: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
