"""Zero-Shot Teknoloji Varlık Çıkarımı (NER) Pipeline'ı: GLiNER ONNX INT8 + Alias Bilgi Tabanı.

Bu script, Trend Gap Finder projesindeki NER + Kanonikleştirme (Entity Resolution)
katmanını GitHub'daki gerçek ACL StackOverflowNER veri seti (100 cümle) + TR/EN
geliştirici senaryoları üzerinde adım adım gösterir:

  1. Model Yükleme : onnx-community/gliner_small-v2.1 (yalnızca onnx/model_int8.onnx, ~183 MB)
                     ONNX Runtime CPU üzerinde sıfır VRAM ile çalışır.
  2. Zero-Shot NER : Fine-tune yapmadan verdiğimiz teknoloji etiketlerine göre
                     (programming language, framework, library, database, software tool,
                     operating system, protocol) metindeki varlıkları çıkarır.
  3. Alias KB      : "JS", "JavaScript", "js" -> "javascript" veya "MCP", "Model Context Protocol"
                     -> "model-context-protocol" şeklinde tek bir kanonik topic_slug'a indirger.
  4. OOV Kuyruğu   : Alias KB'de bulunmayan yeni/bilinmeyen varlıkları (Out-of-Vocabulary)
                     günlük LLM (Qwen3.5) doğrulama kuyruğuna aday olarak ayırır.
  5. Gold Eval     : StackOverflowNER insan etiketleriyle (gold_entities) karşılaştırarak
                     yakalama oranını (recall) ve CPU gecikmesini ölçer.

Çalıştırma:
    uv run python gliner_ner_pipeline.py
    uv run python gliner_ner_pipeline.py --threshold 0.40 --limit 100
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from gliner import GLiNER
from huggingface_hub import snapshot_download

# =============================================================================
# YAPILANDIRMA SABİTLERİ
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "stackoverflow_ner_100.json"
DEFAULT_OUTPUT_PATH = BASE_DIR / "output" / "ner_report.json"

# ONNX INT8 modeli (~183 MB): Yalnızca gereken dosyalar indirilir (tüm repo değil).
DEFAULT_MODEL_REPO = "onnx-community/gliner_small-v2.1"
DEFAULT_ONNX_FILE = "onnx/model_int8.onnx"
MODEL_ALLOW_PATTERNS = [
    "gliner_config.json",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "spm.model",
    DEFAULT_ONNX_FILE,
]

# Zero-shot etiketler: GLiNER'a "metinde bu kavramları ara" dediğimiz şema.
# Klasik NER'den farkı: Modeli yeniden eğitmeden bu listeyi değiştirebiliriz!
DEFAULT_ENTITY_LABELS: list[str] = [
    "programming language",
    "framework",
    "library",
    "database",
    "software tool",
    "operating system",
    "protocol",
]

# DEFAULT_THRESHOLD (0.0 - 1.0):
# Modelin bir metin parçasını teknoloji varlığı olarak kabul etmesi için gereken güven skoru.
# - 0.35 - 0.45: Yazılım metinlerinde recall/precision dengesi için ideal.
# - Yükseltirsen (0.65+) hata azalır ama yeni çıkan niş araçlar ("uv", "mcp") kaçabilir.
DEFAULT_THRESHOLD = 0.40

# =============================================================================
# ALIAS BİLGİ TABANI (ALIAS KNOWLEDGE BASE)
# =============================================================================
# Aynı teknolojinin farklı yazımlarını tek bir kanonik `topic_slug` altında birleştirir.
# Gerçek üretim sisteminde bu tablo PostgreSQL `tech_entities` + `entity_aliases`
# tablolarından yüklenir ve yeni OOV terimler Qwen3.5 ile günlük olarak eklenir.

CANONICAL_ALIAS_KB: dict[str, list[str]] = {
    "python": ["python", "python3", "py", "cpython"],
    "javascript": ["javascript", "js", "ecmascript", "es6"],
    "typescript": ["typescript", "ts"],
    "java": ["java", "jdk", "jvm", "openjdk"],
    "csharp": ["c#", "csharp", "c sharp", ".net", "dotnet", "asp.net"],
    "cpp": ["c++", "cpp"],
    "php": ["php", "php5", "php7", "php8"],
    "ruby": ["ruby", "ruby on rails", "rails"],
    "go": ["golang", "go lang"],
    "rust": ["rust", "rustlang"],
    "sql": ["sql", "t-sql", "tsql", "pl/sql"],
    "mysql": ["mysql", "mariadb"],
    "postgresql": ["postgresql", "postgres", "psql", "pg", "pgvector"],
    "sqlite": ["sqlite", "sqlite3"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis", "valkey"],
    "react": ["react", "reactjs", "react.js"],
    "nextjs": ["next.js", "nextjs", "next js"],
    "angular": ["angular", "angularjs", "angular.js"],
    "jquery": ["jquery", "jquery ui"],
    "django": ["django"],
    "fastapi": ["fastapi", "fast api"],
    "flask": ["flask"],
    "spring": ["spring", "spring boot", "spring mvc", "hibernate"],
    "android": ["android", "android sdk", "android studio"],
    "ios": ["ios", "iphone", "ipad", "xcode", "objective-c", "swift"],
    "linux": ["linux", "ubuntu", "debian", "centos", "bash", "unix"],
    "windows": ["windows", "win32", "winforms", "powershell", "wpf"],
    "macos": ["macos", "mac os", "osx", "os x", "mac"],
    "docker": ["docker", "dockerfile", "docker compose"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github", "gitlab"],
    "html": ["html", "html5"],
    "css": ["css", "css3", "scss", "sass", "bootstrap"],
    "xml": ["xml", "xslt", "xpath", "json"],
    "wordpress": ["wordpress", "wp"],
    "eclipse": ["eclipse", "eclipse ide"],
    "visual-studio": ["visual studio", "vs code", "vscode"],
    "model-context-protocol": [
        "mcp",
        "model context protocol",
        "anthropic mcp",
        "fastmcp",
    ],
    "vllm": ["vllm", "v-llm"],
}

# Gürültü / çok genel kelimeleri filtrelemek için basit stop-list
NOISE_TERMS: set[str] = {
    "code",
    "app",
    "application",
    "server",
    "client",
    "browser",
    "terminal",
    "console",
    "file",
    "script",
    "program",
    "system",
    "database",
    "framework",
    "library",
    "tool",
    "api",
    "web",
}

WHITESPACE_RE = re.compile(r"\s+")

# Türkçe + İngilizce çok dilli Alias KB birleştirme vitrini
TR_EN_SHOWCASE_POSTS: list[dict[str, str]] = [
    {
        "id": "tr_01",
        "lang": "tr",
        "text": "MCP (Model Context Protocol) ile FastAPI sunucusunu Python uzerinde baglarken stdio hatasi aldim.",
    },
    {
        "id": "tr_02",
        "lang": "tr",
        "text": "Anthropic MCP sunucusunu Docker ve K8s uzerinde deploy ederken Postgres baglantisi kopuyor.",
    },
    {
        "id": "tr_03",
        "lang": "tr",
        "text": "NextJS 15 projesinde Redis yerine Valkey ve psql kullanan var mi? vLLM ile test ediyoruz.",
    },
    {
        "id": "en_01",
        "lang": "en",
        "text": "Migrated our backend from Django and PostgreSQL to FastAPI with pgvector and FastMCP.",
    },
    {
        "id": "en_02",
        "lang": "en",
        "text": "Running DuckDB and Polars inside a Rust CLI tool — zero Python overhead on Linux.",
    },
]


# =============================================================================
# VERİ MODELLERİ
# =============================================================================


@dataclass(frozen=True)
class ExtractedEntity:
    """GLiNER tarafından çıkarılıp Alias KB ile çözümlenmiş tek bir varlık."""

    raw_text: str
    predicted_label: str
    score: float
    canonical_slug: str | None  # Alias KB'de eşleştiyse kanonik slug, yoksa None (OOV)
    is_oov: bool


@dataclass(frozen=True)
class SentenceResult:
    """Tek bir cümlenin çıkarım ve doğrulama sonucu."""

    doc_id: str
    text: str
    gold_entities: list[dict[str, str]]
    extracted: list[ExtractedEntity]
    latency_ms: float


# =============================================================================
# ALIAS BİLGİ TABANI ÇÖZÜMLEYİCİ
# =============================================================================


class AliasKnowledgeBase:
    """Farklı yazımları (alias) O(1) sürede kanonik `topic_slug`'a eşler."""

    def __init__(self, canonical_map: dict[str, list[str]]) -> None:
        self._lookup: dict[str, str] = {}
        for slug, aliases in canonical_map.items():
            self._lookup[self.normalize_key(slug)] = slug
            for alias in aliases:
                self._lookup[self.normalize_key(alias)] = slug

    @staticmethod
    def normalize_key(text: str) -> str:
        """Karşılaştırma için metni küçük harfe indirger ve kenar noktalama temizler."""
        cleaned = text.strip().lower().strip(".,:;!?()[]{}\"'`")
        return WHITESPACE_RE.sub(" ", cleaned)

    def resolve(self, raw_mention: str) -> tuple[str | None, bool]:
        """Dönüş: (canonical_slug, is_oov).

        Eşleşme varsa (slug, False), yoksa (None, True) döner.
        """
        key = self.normalize_key(raw_mention)
        if not key or key in NOISE_TERMS:
            return None, False
        slug = self._lookup.get(key)
        if slug is not None:
            return slug, False
        return None, True


# =============================================================================
# MODEL YÜKLEME VE ÇIKARIM
# =============================================================================


def load_gliner_onnx_int8() -> tuple[GLiNER, float]:
    """Yalnızca INT8 ONNX model dosyalarını indirip CPU üzerinde yükler."""
    t0 = time.perf_counter()
    local_dir = snapshot_download(
        repo_id=DEFAULT_MODEL_REPO,
        allow_patterns=MODEL_ALLOW_PATTERNS,
    )
    model = GLiNER.from_pretrained(
        local_dir,
        load_onnx_model=True,
        onnx_model_file=DEFAULT_ONNX_FILE,
        load_tokenizer=True,
        local_files_only=True,
    )
    load_sec = time.perf_counter() - t0
    return model, load_sec


def extract_and_resolve(
    model: GLiNER,
    alias_kb: AliasKnowledgeBase,
    text: str,
    labels: list[str],
    threshold: float,
) -> tuple[list[ExtractedEntity], float]:
    """Tek bir metinde GLiNER ONNX INT8 çıkarımı + Alias KB çözümlemesi yapar."""
    t0 = time.perf_counter()
    raw_preds = model.predict_entities(text, labels, threshold=threshold)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    entities: list[ExtractedEntity] = []
    seen_keys: set[tuple[str, str]] = set()

    for pred in raw_preds:
        raw_text = pred["text"].strip()
        norm_key = alias_kb.normalize_key(raw_text)
        if not norm_key or norm_key in NOISE_TERMS:
            continue

        dedup_key = (norm_key, pred["label"])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        slug, is_oov = alias_kb.resolve(raw_text)
        entities.append(
            ExtractedEntity(
                raw_text=raw_text,
                predicted_label=pred["label"],
                score=round(float(pred["score"]), 4),
                canonical_slug=slug,
                is_oov=is_oov,
            )
        )
    return entities, latency_ms


def evaluate_against_gold(results: list[SentenceResult]) -> dict[str, float | int]:
    """StackOverflowNER insan etiketleriyle esnek (case-insensitive substring) eşleşme ölçer."""
    total_gold = 0
    matched_gold = 0

    for item in results:
        pred_norms = [AliasKnowledgeBase.normalize_key(e.raw_text) for e in item.extracted]
        for gold in item.gold_entities:
            g_norm = AliasKnowledgeBase.normalize_key(gold["text"])
            if not g_norm or g_norm in NOISE_TERMS:
                continue
            total_gold += 1
            if any(g_norm == p or g_norm in p or p in g_norm for p in pred_norms if p):
                matched_gold += 1

    recall = (matched_gold / total_gold) if total_gold else 0.0
    return {
        "evaluated_gold_entities": total_gold,
        "matched_gold_entities": matched_gold,
        "zero_shot_recall": round(recall, 4),
    }


def load_dataset(path: Path, limit: int) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data[:limit]


# =============================================================================
# ANA AKIŞ
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GLiNER ONNX INT8 + Alias KB Zero-Shot Tech NER Mini Demo"
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--limit", type=int, default=100)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    alias_kb = AliasKnowledgeBase(CANONICAL_ALIAS_KB)

    print("=" * 74)
    print("  GLiNER ONNX INT8 + Alias Bilgi Tabanı — Zero-Shot Tech NER Demo")
    print("=" * 74)
    print(f"Model      : {DEFAULT_MODEL_REPO} ({DEFAULT_ONNX_FILE})")
    print(f"Cihaz      : CPU (ONNX Runtime · 0 VRAM)")
    print(f"Eşik       : {args.threshold}")
    print(f"Etiketler  : {', '.join(DEFAULT_ENTITY_LABELS)}")

    model, load_sec = load_gliner_onnx_int8()
    print(f"Model yükleme süresi: {load_sec:.2f} sn\n")

    # 1) StackOverflowNER Benchmark
    dataset = load_dataset(args.data, args.limit)
    results: list[SentenceResult] = []
    canonical_counts: Counter[str] = Counter()
    oov_counts: Counter[str] = Counter()
    oov_examples: dict[str, list[str]] = defaultdict(list)

    t_batch_start = time.perf_counter()
    for idx, row in enumerate(dataset, start=1):
        extracted, latency_ms = extract_and_resolve(
            model=model,
            alias_kb=alias_kb,
            text=row["text"],
            labels=DEFAULT_ENTITY_LABELS,
            threshold=args.threshold,
        )
        for ent in extracted:
            if ent.canonical_slug:
                canonical_counts[ent.canonical_slug] += 1
            elif ent.is_oov:
                oov_key = alias_kb.normalize_key(ent.raw_text)
                oov_counts[oov_key] += 1
                if len(oov_examples[oov_key]) < 2:
                    oov_examples[oov_key].append(row["text"])

        results.append(
            SentenceResult(
                doc_id=f"so_{idx:03d}",
                text=row["text"],
                gold_entities=row["gold_entities"],
                extracted=extracted,
                latency_ms=round(latency_ms, 2),
            )
        )
    total_infer_sec = time.perf_counter() - t_batch_start
    avg_ms = (total_infer_sec / len(results)) * 1000.0 if results else 0.0
    eval_metrics = evaluate_against_gold(results)

    print(f"[1/2] StackOverflowNER ({len(results)} gerçek cümle) tamamlandı:")
    print(f"      Toplam süre          : {total_infer_sec:.2f} sn ({avg_ms:.1f} ms / cümle)")
    print(f"      Toplam çıkarılan     : {sum(len(r.extracted) for r in results)} varlık")
    print(f"      Alias KB eşleşen     : {sum(canonical_counts.values())} ({len(canonical_counts)} benzersiz slug)")
    print(f"      OOV (LLM adayı)      : {sum(oov_counts.values())} ({len(oov_counts)} benzersiz yeni terim)")
    print(
        f"      Zero-Shot Recall     : {eval_metrics['zero_shot_recall'] * 100:.1f}% "
        f"({eval_metrics['matched_gold_entities']}/{eval_metrics['evaluated_gold_entities']} gold tech varlık)"
    )

    print("\n  En Sık Yakalanan Kanonik Teknolojiler (topic_slug):")
    for slug, count in canonical_counts.most_common(10):
        print(f"    - {slug:<22} : {count} kez")

    print("\n  OOV Adayları (Alias KB'de yok -> Günlük Qwen3.5 Doğrulama Kuyruğu):")
    for term, count in oov_counts.most_common(8):
        print(f"    - {term:<22} : {count} kez")

    # 2) TR + EN Alias Birleştirme Showcase
    print("\n[2/2] TR + EN Çok Dilli Alias Birleştirme Vitrini:")
    showcase_outputs: list[dict] = []
    showcase_slug_counts: Counter[str] = Counter()

    for post in TR_EN_SHOWCASE_POSTS:
        extracted, latency_ms = extract_and_resolve(
            model=model,
            alias_kb=alias_kb,
            text=post["text"],
            labels=DEFAULT_ENTITY_LABELS,
            threshold=args.threshold,
        )
        for ent in extracted:
            if ent.canonical_slug:
                showcase_slug_counts[ent.canonical_slug] += 1

        formatted = [
            f"{e.raw_text} -> {e.canonical_slug or 'OOV(LLM)'} [{e.predicted_label}, {e.score:.2f}]"
            for e in extracted
        ]
        print(f"  ({post['id']} · {latency_ms:.1f}ms) {post['text']}")
        print(f"     => {' | '.join(formatted) if formatted else '(yok)'}")
        showcase_outputs.append(
            {
                "id": post["id"],
                "lang": post["lang"],
                "text": post["text"],
                "latency_ms": round(latency_ms, 2),
                "extracted": [asdict(e) for e in extracted],
            }
        )

    print("\n  Showcase Birleştirilmiş Kanonik Sayımlar:")
    for slug, count in showcase_slug_counts.most_common():
        print(f"    - {slug:<24} : {count} mention")

    # Raporu JSON olarak kaydet
    report = {
        "config": {
            "model_repo": DEFAULT_MODEL_REPO,
            "onnx_file": DEFAULT_ONNX_FILE,
            "device": "cpu (onnxruntime)",
            "threshold": args.threshold,
            "entity_labels": DEFAULT_ENTITY_LABELS,
        },
        "benchmark_summary": {
            "sentences_processed": len(results),
            "model_load_sec": round(load_sec, 2),
            "total_inference_sec": round(total_infer_sec, 2),
            "avg_latency_ms": round(avg_ms, 2),
            "total_extracted_mentions": sum(len(r.extracted) for r in results),
            "canonical_matched_mentions": sum(canonical_counts.values()),
            "oov_candidate_mentions": sum(oov_counts.values()),
            **eval_metrics,
        },
        "top_canonical_technologies": canonical_counts.most_common(15),
        "top_oov_candidates_for_llm": [
            {"term": term, "count": cnt, "sample_contexts": oov_examples[term]}
            for term, cnt in oov_counts.most_common(15)
        ],
        "tr_en_alias_showcase": showcase_outputs,
        "sample_sentence_predictions": [
            {
                "doc_id": r.doc_id,
                "text": r.text,
                "gold_entities": r.gold_entities,
                "extracted": [asdict(e) for e in r.extracted],
                "latency_ms": r.latency_ms,
            }
            for r in results[:15]
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRapor kaydedildi: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
