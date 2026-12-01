"""Hibrit Dil Tespiti Pipeline'ı: fastText (C++) + lingua-py (Rust).

Bu script, Trend Gap Finder projesindeki hibrit dil tespiti mimarisini
Hugging Face'ten alınan gerçek `papluca/language-identification` (10.000 cümle,
20 dil — 500 Türkçe + 500 İngilizce + 18 diğer dil) veri seti ve gerçekçi
kısa TR/EN yazılım başlıkları üzerinde adım adım gösterir.

Çalıştırma:
    uv run python lang_detect_pipeline.py
    uv run python lang_detect_pipeline.py --confidence-threshold 0.85 --short-text-limit 60
    uv run python lang_detect_pipeline.py --tr-en-only
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import fasttext
from lingua import IsoCode639_1, Language, LanguageDetector, LanguageDetectorBuilder

# fastText'in model yüklerken stdout'a bastığı zararsız uyarıyı susturur
fasttext.FastText.eprint = lambda *_args, **_kwargs: None

# =============================================================================
# YAPILANDIRMA SABİTLERİ (Hiperparametreler)
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "papluca_lang_id_test.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "lid.176.ftz"
DEFAULT_OUTPUT_PATH = BASE_DIR / "output" / "lang_detect_report.json"

# DEFAULT_CONFIDENCE_THRESHOLD (0.0 - 1.0 arası):
# fastText'in tahminine tek başına güvenip lingua-py'yi çağırmadan devam edeceğimiz eşik.
# - 0.85: fastText %85+ eminse sonucu kabul et (mikrosaniye hızında geç).
# - Altında kalırsa lingua-py'ye sor (fallback).
DEFAULT_CONFIDENCE_THRESHOLD = 0.85

# DEFAULT_SHORT_TEXT_LIMIT (Karakter sayısı):
# Kısa metinlerde (YouTube başlığı, tweet, arama sorgusu) fastText'in karakter n-gram
# istatistiği zayıflar. Bu uzunluğun altındaki metinleri doğrudan lingua-py ile doğrularız.
DEFAULT_SHORT_TEXT_LIMIT = 60

# papluca/language-identification veri setindeki 20 dilin ISO 639-1 -> lingua Language eşlemesi
PAPLUCA_TO_LINGUA: dict[str, Language] = {
    "ar": Language.ARABIC,
    "bg": Language.BULGARIAN,
    "de": Language.GERMAN,
    "el": Language.GREEK,
    "en": Language.ENGLISH,
    "es": Language.SPANISH,
    "fr": Language.FRENCH,
    "hi": Language.HINDI,
    "it": Language.ITALIAN,
    "ja": Language.JAPANESE,
    "nl": Language.DUTCH,
    "pl": Language.POLISH,
    "pt": Language.PORTUGUESE,
    "ru": Language.RUSSIAN,
    "sw": Language.SWAHILI,
    "th": Language.THAI,
    "tr": Language.TURKISH,
    "ur": Language.URDU,
    "vi": Language.VIETNAMESE,
    "zh": Language.CHINESE,
}

# Trend Gap Finder'da gerçek hayatta karşılaştığımız zorlu kısa / kod-karışık (code-mixed)
# YouTube / Reddit başlıkları (İngilizce teknik terim + Türkçe bağlam)
TECH_TITLE_CHALLENGE: list[tuple[str, str]] = [
    ("tr", "MCP Python kurulumu"),
    ("tr", "Cursor AI ile FastAPI"),
    ("tr", "uv package manager nedir?"),
    ("tr", "Docker Compose GPU kurulumu"),
    ("tr", "Rust vs Go hangisi daha iyi?"),
    ("tr", "Next.js 15 App Router rehberi"),
    ("tr", "vLLM RTX 5090 testi"),
    ("tr", "PostgreSQL pgvector kullanımı"),
    ("en", "MCP Python setup"),
    ("en", "FastAPI async SQLAlchemy tutorial"),
    ("en", "uv package manager guide"),
    ("en", "Docker Compose GPU setup"),
    ("en", "Rust vs Go benchmark"),
    ("en", "Next.js 15 App Router caching"),
    ("en", "vLLM RTX 5090 throughput"),
    ("en", "PostgreSQL pgvector indexing"),
]

WHITESPACE_RE = re.compile(r"\s+")
URL_RE = re.compile(r"https?://\S+")


# =============================================================================
# VERİ MODELLERİ
# =============================================================================


@dataclass(frozen=True)
class TextSample:
    """CSV'den okunan tek bir etiketli metin örneği."""

    sample_id: str
    true_lang: str
    text: str


@dataclass(frozen=True)
class DetectionResult:
    """Tek bir metin için dil tespiti çıktısı."""

    predicted_lang: str
    confidence: float
    engine_used: str  # "fasttext" | "lingua" | "hybrid_fasttext" | "hybrid_lingua_fallback"


@dataclass(frozen=True)
class StrategyMetrics:
    """Bir stratejinin (fastText / lingua / Hybrid) benchmark özeti."""

    strategy: str
    total_samples: int
    correct: int
    accuracy: float
    tr_en_accuracy: float
    elapsed_ms: float
    docs_per_sec: float
    lingua_fallback_count: int
    lingua_fallback_ratio: float


# =============================================================================
# VERİ YÜKLEME VE METİN TEMİZLİĞİ
# =============================================================================


def clean_for_lang_id(text: str) -> str:
    """Dil tespiti öncesi URL ve satır sonu gürültüsünü temizler.

    Neden gerekli?
    fastText tek satır metin bekler (`\\n` karakteri hata verir) ve URL'ler
    (`https://github.com/...`) İngilizce karakter n-gram'ı basarak Türkçe
    kısa metinleri İngilizceye kaydırabilir.
    """
    without_urls = URL_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", without_urls).strip()


def load_papluca_dataset(
    csv_path: Path,
    tr_en_only: bool = False,
    limit: int | None = None,
) -> list[TextSample]:
    """papluca/language-identification CSV dosyasını okuyup TextSample listesi döndürür."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {csv_path}")

    samples: list[TextSample] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            label = (row.get("labels") or "").strip().lower()
            text = (row.get("text") or "").strip()
            if not label or not text:
                continue
            if tr_en_only and label not in {"tr", "en"}:
                continue
            samples.append(TextSample(sample_id=f"doc_{idx:05d}", true_lang=label, text=text))
            if limit is not None and len(samples) >= limit:
                break
    return samples


# =============================================================================
# 1. MOTOR: fastText (C++ — Karakter n-gram + Linear Softmax)
# =============================================================================


class FastTextDetector:
    """Meta'nın C++ tabanlı `lid.176.ftz` modeliyle ultra hızlı dil tespiti."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"fastText modeli bulunamadı: {model_path}")
        self._model = fasttext.load_model(str(model_path))

    def detect(self, text: str) -> DetectionResult:
        cleaned = clean_for_lang_id(text)
        if not cleaned:
            return DetectionResult("unknown", 0.0, "fasttext")

        labels, probs = self._model.predict(cleaned, k=1)
        lang_code = labels[0].replace("__label__", "")
        confidence = float(probs[0])
        return DetectionResult(lang_code, round(confidence, 4), "fasttext")


# =============================================================================
# 2. MOTOR: lingua-py (Rust — 1..5-gram Olasılık + Kural Tabanlı Hibrit)
# =============================================================================


class LinguaDetector:
    """Rust çekirdekli `lingua-py` ile yüksek doğruluklu dil tespiti."""

    def __init__(self, languages: list[Language], low_accuracy_mode: bool = False) -> None:
        builder = LanguageDetectorBuilder.from_languages(*languages)
        if low_accuracy_mode:
            builder = builder.with_low_accuracy_mode()
        # Modelleri başlangıçta RAM'e yükle ki ilk istek soğuk kalmasın
        self._detector: LanguageDetector = builder.with_preloaded_language_models().build()

    def detect(self, text: str) -> DetectionResult:
        cleaned = clean_for_lang_id(text)
        if not cleaned:
            return DetectionResult("unknown", 0.0, "lingua")

        confidences = self._detector.compute_language_confidence_values(cleaned)
        if not confidences:
            return DetectionResult("unknown", 0.0, "lingua")

        top = confidences[0]
        iso_code: IsoCode639_1 = top.language.iso_code_639_1
        return DetectionResult(iso_code.name.lower(), round(float(top.value), 4), "lingua")


# =============================================================================
# 3. HİBRİT MOTOR: fastText (Hız) + lingua-py (Kısa/Belirsiz Metinde Doğruluk)
# =============================================================================


class HybridLanguageDetector:
    """Trend Gap Finder üretim stratejisi: Önce fastText, şüpheliyse lingua-py.

    Karar kuralı:
    1. Metin `short_text_limit` karakterden kısaysa -> doğrudan `lingua-py`
       (kısa YouTube/Reddit başlıklarında fastText kolay yanılır).
    2. Aksi halde önce `fastText` çalışır (~0.02 ms).
       - Güven >= `confidence_threshold` ise sonucu hemen döndür.
       - Güven < `confidence_threshold` ise `lingua-py` ile doğrula.
    """

    def __init__(
        self,
        ft_detector: FastTextDetector,
        lingua_detector: LinguaDetector,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        short_text_limit: int = DEFAULT_SHORT_TEXT_LIMIT,
    ) -> None:
        self._ft = ft_detector
        self._lingua = lingua_detector
        self._confidence_threshold = confidence_threshold
        self._short_text_limit = short_text_limit

    def detect(self, text: str) -> DetectionResult:
        cleaned = clean_for_lang_id(text)
        if not cleaned:
            return DetectionResult("unknown", 0.0, "hybrid_fasttext")

        # Kural 1: Kısa metinler doğrudan lingua-py'ye gider
        if len(cleaned) < self._short_text_limit:
            res = self._lingua.detect(cleaned)
            return DetectionResult(res.predicted_lang, res.confidence, "hybrid_lingua_fallback")

        # Kural 2: Normal/uzun metinlerde önce ultra hızlı fastText
        ft_res = self._ft.detect(cleaned)
        if ft_res.confidence >= self._confidence_threshold:
            return DetectionResult(ft_res.predicted_lang, ft_res.confidence, "hybrid_fasttext")

        # Kural 3: fastText kararsız kaldıysa lingua-py son sözü söyler
        lingua_res = self._lingua.detect(cleaned)
        return DetectionResult(
            lingua_res.predicted_lang,
            lingua_res.confidence,
            "hybrid_lingua_fallback",
        )


# =============================================================================
# BENCHMARK VE RAPORLAMA
# =============================================================================


def evaluate_strategy(
    name: str,
    detector: FastTextDetector | LinguaDetector | HybridLanguageDetector,
    samples: list[TextSample],
) -> tuple[StrategyMetrics, list[DetectionResult]]:
    """Verilen stratejiyi tüm örnekler üzerinde çalıştırır ve metrikleri hesaplar."""
    start = time.perf_counter()
    results = [detector.detect(s.text) for s in samples]
    elapsed_ms = (time.perf_counter() - start) * 1000

    correct = sum(1 for s, r in zip(samples, results) if s.true_lang == r.predicted_lang)
    tr_en_pairs = [(s, r) for s, r in zip(samples, results) if s.true_lang in {"tr", "en"}]
    tr_en_correct = sum(1 for s, r in tr_en_pairs if s.true_lang == r.predicted_lang)
    fallback_count = sum(1 for r in results if r.engine_used == "hybrid_lingua_fallback")

    total = len(samples)
    metrics = StrategyMetrics(
        strategy=name,
        total_samples=total,
        correct=correct,
        accuracy=round(correct / total, 4) if total else 0.0,
        tr_en_accuracy=round(tr_en_correct / len(tr_en_pairs), 4) if tr_en_pairs else 0.0,
        elapsed_ms=round(elapsed_ms, 2),
        docs_per_sec=round(total / (elapsed_ms / 1000), 1) if elapsed_ms > 0 else 0.0,
        lingua_fallback_count=fallback_count,
        lingua_fallback_ratio=round(fallback_count / total, 4) if total else 0.0,
    )
    return metrics, results


def run_tech_title_challenge(
    ft_detector: FastTextDetector,
    lingua_tr_en: LinguaDetector,
) -> list[dict[str, object]]:
    """Kısa ve kod-karışık (TR+EN) yazılım başlıklarında fastText vs lingua-py karşılaştırması."""
    rows: list[dict[str, object]] = []
    for true_lang, title in TECH_TITLE_CHALLENGE:
        ft_res = ft_detector.detect(title)
        lg_res = lingua_tr_en.detect(title)
        rows.append(
            {
                "title": title,
                "true_lang": true_lang,
                "fasttext_pred": ft_res.predicted_lang,
                "fasttext_conf": ft_res.confidence,
                "fasttext_ok": ft_res.predicted_lang == true_lang,
                "lingua_pred": lg_res.predicted_lang,
                "lingua_conf": lg_res.confidence,
                "lingua_ok": lg_res.predicted_lang == true_lang,
            }
        )
    return rows


def find_rescued_examples(
    samples: list[TextSample],
    ft_results: list[DetectionResult],
    hybrid_results: list[DetectionResult],
    max_examples: int = 6,
) -> list[dict[str, object]]:
    """fastText'in yanılıp Hibrit (lingua-py fallback) ile kurtardığı gerçek örnekleri bulur."""
    rescued: list[dict[str, object]] = []
    for sample, ft_r, hy_r in zip(samples, ft_results, hybrid_results):
        if ft_r.predicted_lang != sample.true_lang and hy_r.predicted_lang == sample.true_lang:
            rescued.append(
                {
                    "sample_id": sample.sample_id,
                    "true_lang": sample.true_lang,
                    "text_preview": sample.text[:90] + ("..." if len(sample.text) > 90 else ""),
                    "char_len": len(sample.text),
                    "fasttext_pred": f"{ft_r.predicted_lang} ({ft_r.confidence:.2f})",
                    "hybrid_pred": f"{hy_r.predicted_lang} ({hy_r.confidence:.2f})",
                }
            )
            if len(rescued) >= max_examples:
                break
    return rescued


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hibrit Dil Tespiti Demo (fastText + lingua-py)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--short-text-limit", type=int, default=DEFAULT_SHORT_TEXT_LIMIT)
    parser.add_argument("--tr-en-only", action="store_true", help="Yalnızca TR ve EN örneklerini test et")
    parser.add_argument("--limit", type=int, default=None, help="Maksimum örnek sayısı")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples = load_papluca_dataset(args.data, tr_en_only=args.tr_en_only, limit=args.limit)
    lang_dist = Counter(s.true_lang for s in samples)

    print(f"Veri seti yüklendi: {len(samples):,} örnek, {len(lang_dist)} dil")
    print(f"TR sayısı: {lang_dist.get('tr', 0)} | EN sayısı: {lang_dist.get('en', 0)}")
    print("Modeller yükleniyor (fastText lid.176.ftz + lingua-py Rust)...")

    t0 = time.perf_counter()
    ft_detector = FastTextDetector(args.model)
    ft_load_ms = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    target_languages = [Language.TURKISH, Language.ENGLISH] if args.tr_en_only else list(PAPLUCA_TO_LINGUA.values())
    lingua_detector = LinguaDetector(target_languages)
    lingua_load_ms = (time.perf_counter() - t1) * 1000

    hybrid_detector = HybridLanguageDetector(
        ft_detector=ft_detector,
        lingua_detector=lingua_detector,
        confidence_threshold=args.confidence_threshold,
        short_text_limit=args.short_text_limit,
    )

    print(f"Model yükleme süreleri -> fastText: {ft_load_ms:.1f} ms | lingua-py: {lingua_load_ms:.1f} ms\n")

    ft_metrics, ft_results = evaluate_strategy("fastText (lid.176.ftz)", ft_detector, samples)
    lg_metrics, _ = evaluate_strategy("lingua-py (Rust)", lingua_detector, samples)
    hy_metrics, hy_results = evaluate_strategy("Hybrid (fastText + lingua-py)", hybrid_detector, samples)

    print("=== BENCHMARK SONUÇLARI (papluca/language-identification) ===")
    header = f"{'Strateji':<32} {'Genel Doğr.':>11} {'TR+EN Doğr.':>11} {'Süre (ms)':>11} {'Hız (doc/s)':>12} {'Fallback':>10}"
    print(header)
    print("-" * len(header))
    for m in (ft_metrics, lg_metrics, hy_metrics):
        fb = f"{m.lingua_fallback_ratio * 100:5.1f}%" if "Hybrid" in m.strategy else "-"
        print(
            f"{m.strategy:<32} {m.accuracy * 100:>10.2f}% {m.tr_en_accuracy * 100:>10.2f}% "
            f"{m.elapsed_ms:>11.1f} {m.docs_per_sec:>12,.0f} {fb:>10}"
        )

    rescued = find_rescued_examples(samples, ft_results, hy_results)
    print(f"\n=== fastText'İN YANILIP HİBRİT (lingua-py) İLE KURTARILAN ÖRNEKLER ({len(rescued)}) ===")
    for item in rescued:
        print(
            f"- [{item['sample_id']}] Gerçek={item['true_lang']} | "
            f"fastText={item['fasttext_pred']} -> Hybrid={item['hybrid_pred']} | "
            f"({item['char_len']} chr) \"{item['text_preview']}\""
        )

    # Kısa TR/EN yazılım başlıkları için 2 dilli (TR+EN) özel lingua-py detektörü
    lingua_tr_en = LinguaDetector([Language.TURKISH, Language.ENGLISH])
    challenge_rows = run_tech_title_challenge(ft_detector, lingua_tr_en)
    ft_ch_ok = sum(1 for r in challenge_rows if r["fasttext_ok"])
    lg_ch_ok = sum(1 for r in challenge_rows if r["lingua_ok"])

    print(
        f"\n=== KISA TR/EN YAZILIM BAŞLIĞI TESTİ ({len(challenge_rows)} başlık) ==="
        f"\nfastText: {ft_ch_ok}/{len(challenge_rows)} | lingua-py (TR+EN): {lg_ch_ok}/{len(challenge_rows)}"
    )
    for row in challenge_rows:
        ft_mark = "OK" if row["fasttext_ok"] else "XX"
        lg_mark = "OK" if row["lingua_ok"] else "XX"
        print(
            f"  [{row['true_lang']}] {row['title']:<36} | "
            f"fastText: {row['fasttext_pred']:<3} ({row['fasttext_conf']:.2f}) [{ft_mark}] | "
            f"lingua: {row['lingua_pred']:<3} ({row['lingua_conf']:.2f}) [{lg_mark}]"
        )

    report = {
        "config": {
            "dataset": str(args.data.name),
            "model": str(args.model.name),
            "confidence_threshold": args.confidence_threshold,
            "short_text_limit": args.short_text_limit,
            "tr_en_only": args.tr_en_only,
        },
        "model_load_ms": {
            "fasttext": round(ft_load_ms, 2),
            "lingua_py": round(lingua_load_ms, 2),
        },
        "benchmarks": [asdict(ft_metrics), asdict(lg_metrics), asdict(hy_metrics)],
        "rescued_examples": rescued,
        "tech_title_challenge": {
            "fasttext_correct": ft_ch_ok,
            "lingua_correct": lg_ch_ok,
            "total": len(challenge_rows),
            "rows": challenge_rows,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapor kaydedildi: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
