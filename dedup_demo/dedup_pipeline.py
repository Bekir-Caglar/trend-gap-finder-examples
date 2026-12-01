"""İki Aşamalı Haber Tekilleştirme (Dedup) Pipeline'ı: xxHash (Exact) + MinHash LSH (Near).

Bu script, Trend Gap Finder projesindeki tekilleştirme mantığını GitHub'dan alınan
gerçek AG News veri seti (7.600 haber) üzerinde adım adım gösterir.

Çalıştırma:
    uv run python dedup_pipeline.py
    uv run python dedup_pipeline.py --threshold 0.50 --shingle-size 3 --num-perm 128
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import xxhash
from datasketch import MinHash, MinHashLSH

# =============================================================================
# YAPILANDIRMA SABİTLERİ (Hiperparametreler)
# =============================================================================

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "ag_news_test.csv"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "output" / "dedup_report.json"

# DEFAULT_LSH_THRESHOLD (0.0 - 1.0 arası):
# İki haberin "kopya" sayılması için gereken minimum Jaccard benzerlik oranı.
# - 0.65 (%65): Haber siteleri (syndication) için ideal — başlık/ajans eki değişse de yakalar.
# - 0.80 (%80): Sosyal medya (Reddit/X) için daha sıkı eşik.
# - Düşürürsen (örn. 0.45) daha fazla benzer haberi eler ama alakasız haberleri yanlışlıkla birleştirme riski artar.
DEFAULT_LSH_THRESHOLD = 0.65

# DEFAULT_NUM_PERM (Permütasyon / Hash Fonksiyonu Sayısı):
# MinHash imzasının uzunluğu. Her haber kaç tane tam sayı ile özetlenecek?
# - 128: Hız, RAM ve doğruluk arasında endüstri standardı denge (~1 KB / doküman).
# - Artırırsan (256) Jaccard tahmini daha keskinleşir ama CPU süresi ve RAM ~2x artar.
# - Azaltırsan (64) hızlanır ama benzerlik tahminindeki hata payı büyür.
DEFAULT_NUM_PERM = 128

# DEFAULT_SHINGLE_SIZE (k-gram / Kelime Penceresi Boyutu):
# Metni kaç kelimelik kayan bloklara böleceğimiz.
# - 3 (3-gram): "openai yeni model duyurdu" -> {"openai yeni model", "yeni model duyurdu"}
# - 1 yaparsan kelime sırası tamamen kaybolur ("köpek adamı ısırdı" == "adam köpeği ısırdı").
# - 5+ yaparsan tek bir kelime değişikliği bile çok fazla dilimi bozar, kopyaları kaçırır.
DEFAULT_SHINGLE_SIZE = 3

TOP_EXAMPLES_LIMIT = 8

# AG News veri setindeki sayısal sınıf kodlarının okunabilir karşılıkları
CATEGORY_LABELS: dict[str, str] = {
    "1": "World",
    "2": "Sports",
    "3": "Business",
    "4": "Sci/Tech",
}

# Normalizasyonda kullanılacak önceden derlenmiş (compiled) regex desenleri:
# NON_ALNUM_RE : Harf (a-z), rakam (0-9) ve boşluk dışındaki tüm noktalama/sembolleri yakalar.
# WHITESPACE_RE: Peş peşe gelen birden fazla boşluk/tab/satır sonunu tek boşluğa indirgemek için.
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
WHITESPACE_RE = re.compile(r"\s+")


# =============================================================================
# VERİ MODELLERİ (Immutable / Değiştirilemez Veri Sınıfları)
# =============================================================================


@dataclass(frozen=True)
class NewsArticle:
    """CSV'den okunan tek bir haber kaydını temsil eder."""

    doc_id: str        # Her habere verdiğimiz benzersiz kimlik (örn. "ag_00610")
    category: str      # Haber kategorisi (World, Sports, Business, Sci/Tech)
    title: str         # Haber başlığı
    description: str   # Haber özeti / gövde metni

    @property
    def full_text(self) -> str:
        """Dedup karşılaştırmasında başlık + gövde birlikte kullanılır."""
        return f"{self.title} {self.description}"


@dataclass(frozen=True)
class DuplicateMatch:
    """Yakalanan bir kopya çiftinin (tutulan vs. elenen) kaydı."""

    stage: str           # Hangi aşamada yakalandı? ("exact_xxhash" veya "near_minhash_lsh")
    kept_id: str         # İlk görülen ve havuzda tutulan orijinal haberin ID'si
    dropped_id: str      # Sonradan gelip kopya olduğu için elenen haberin ID'si
    kept_title: str      # Tutulan haberin başlığı
    dropped_title: str   # Elenen haberin başlığı
    exact_jaccard: float # İki haberin kesin Jaccard benzerlik skoru (0.0 - 1.0)


def load_ag_news(csv_path: Path) -> list[NewsArticle]:
    """AG News CSV dosyasını (class_index, title, description) okuyup NewsArticle listesine çevirir."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    articles: list[NewsArticle] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for idx, row in enumerate(reader, start=1):
            if len(row) < 3:
                continue
            category = CATEGORY_LABELS.get(row[0].strip(), row[0].strip())
            title = row[1].strip()
            # AG News CSV'sinde satır içi kaçış karakteri olarak ters eğik çizgi (\) geçebiliyor
            description = row[2].replace("\\", " ").strip()
            articles.append(
                NewsArticle(
                    doc_id=f"ag_{idx:05d}",
                    category=category,
                    title=title,
                    description=description,
                )
            )
    return articles


# =============================================================================
# METİN ÖN İŞLEME, SHINGLING, JACCARD VE MINHASH YARDIMCILARI
# =============================================================================


def normalize_text(text: str) -> str:
    """Metni hash ve dilimleme öncesinde standart (temiz) forma getirir.

    Neden gerekli?
    "OpenAI's Model!" ile "openai s model" aslında aynı içeriktir.
    Büyük/küçük harf, noktalama veya HTML kodları (&amp;, &#39;) temizlenmezse
    birebir aynı haberler bile farklı hash üretir.
    """
    cleaned = html.unescape(text).lower()  # HTML kodlarını çöz (&amp; -> &) ve küçült
    cleaned = NON_ALNUM_RE.sub(" ", cleaned)  # Noktalama/sembolleri boşlukla değiştir
    return WHITESPACE_RE.sub(" ", cleaned).strip()  # Fazla boşlukları tek boşluğa indir


def make_shingles(normalized_text: str, shingle_size: int = DEFAULT_SHINGLE_SIZE) -> set[str]:
    """[ADIM 1 - SHINGLING] Metni örtüşen k-kelimelik parçalara (n-gram kümesine) böler.

    Örnek (shingle_size=3):
        Girdi : "regional house price declines possible"
        tokens: ["regional", "house", "price", "declines", "possible"]
        Çıktı : {"regional house price", "house price declines", "price declines possible"}

    Neden `set` (küme) döndürüyoruz?
    Jaccard benzerliği küme kesişimi/birleşimi üzerinden tanımlanır ve
    aynı 3-gram'ın metinde 2 kez geçmesi yerine var/yok bilgisi yeterlidir.
    """
    tokens = normalized_text.split()
    # Metin shingle_size'dan kısaysa (örn. 2 kelimelik başlık) metnin kendisini tek dilim yap
    if len(tokens) < shingle_size:
        return {normalized_text} if normalized_text else set()
    return {
        " ".join(tokens[i : i + shingle_size])
        for i in range(len(tokens) - shingle_size + 1)
    }


def compute_exact_jaccard(shingles_a: set[str], shingles_b: set[str]) -> float:
    """[ADIM 2 - JACCARD BENZERLİĞİ] İki dilim kümesinin gerçek benzerliğini hesaplar.

    Formül: |A ∩ B| / |A ∪ B|  (Ortak dilim sayısı / Toplam benzersiz dilim sayısı)
    - 1.0 -> İki metin tamamen aynı dilimlere sahip.
    - 0.0 -> Hiç ortak dilim yok.
    """
    union_len = len(shingles_a | shingles_b)  # `|` operatörü: iki kümenin birleşimi (A ∪ B)
    if union_len == 0:
        return 0.0
    return len(shingles_a & shingles_b) / union_len  # `&` operatörü: kesişim (A ∩ B)


def build_minhash(shingles: set[str], num_perm: int = DEFAULT_NUM_PERM) -> MinHash:
    """[ADIM 3 - MINHASH İMZA SIKIŞTIRMA] Bir metnin tüm dilimlerini sabit boyutlu imzaya sıkıştırır.

    Nasıl çalışır?
    Her dilimi `num_perm` (128) farklı hash fonksiyonundan geçirir ve her fonksiyon için
    o ana kadar gördüğü EN KÜÇÜK (minimum) hash değerini saklar.
    Böylece uzunluğu ne olursa olsun her makale tam 128 sayılık küçük bir vektöre dönüşür.
    """
    signature = MinHash(num_perm=num_perm)
    for shingle in shingles:
        signature.update(shingle.encode("utf-8"))
    return signature


# =============================================================================
# AŞAMA 1: EXACT DEDUP (xxHash — O(1) Birebir Eşleşme)
# =============================================================================


def run_exact_dedup(
    articles: list[NewsArticle],
) -> tuple[list[NewsArticle], list[DuplicateMatch], float]:
    """Aşama 1: Normalize edilmiş metinlerin 64-bit xxHash parmak iziyle birebir kopyaları eler.

    Değişkenler:
        seen_hashes    : Daha önce gördüğümüz parmak izlerini tutan sözlük ({hash: ilk_haber}).
                         Python dict araması O(1) olduğu için milyonlarca kayıtta bile anında çalışır.
        fingerprint    : C dilinde yazılmış xxHash64 algoritmasının ürettiği 16 karakterlik hex özet.
        unique_articles: Birebir kopya olmadığı kesinleşip 2. aşamaya geçen temiz haberler.
    """
    start = time.perf_counter()
    seen_hashes: dict[str, NewsArticle] = {}
    unique_articles: list[NewsArticle] = []
    matches: list[DuplicateMatch] = []

    for article in articles:
        normalized = normalize_text(article.full_text)
        fingerprint = xxhash.xxh64_hexdigest(normalized.encode("utf-8"))

        # Aynı parmak izi daha önce görüldüyse: birebir kopya -> ele!
        if fingerprint in seen_hashes:
            kept = seen_hashes[fingerprint]
            matches.append(
                DuplicateMatch(
                    stage="exact_xxhash",
                    kept_id=kept.doc_id,
                    dropped_id=article.doc_id,
                    kept_title=kept.title,
                    dropped_title=article.title,
                    exact_jaccard=1.0,
                )
            )
            continue

        seen_hashes[fingerprint] = article
        unique_articles.append(article)

    elapsed_ms = (time.perf_counter() - start) * 1000
    return unique_articles, matches, elapsed_ms


# =============================================================================
# AŞAMA 2: NEAR DEDUP (Shingling + MinHash + LSH — Yaklaşık Eşleşme)
# =============================================================================


def run_near_dedup(
    articles: list[NewsArticle],
    threshold: float = DEFAULT_LSH_THRESHOLD,
    num_perm: int = DEFAULT_NUM_PERM,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
) -> tuple[list[NewsArticle], list[DuplicateMatch], float]:
    """Aşama 2: Neredeyse aynı haberleri (ajans kopyaları, ufak düzenlemeler) LSH ile yakalar.

    Değişkenler:
        lsh_index      : Locality-Sensitive Hashing kova (bucket) indeksi.
                         128 sayılık MinHash imzasını otomatik olarak bantlara böler.
                         Aynı banda düşen haberleri aynı kovada gruplar -> O(N^2) yerine ~O(N) hız!
        article_by_id  : Kopya yakalandığında orijinal haberin başlığına ulaşmak için ID -> haber haritası.
        shingles_by_id : LSH'nin önerdiği adayları kesin Jaccard ile doğrulamak için ID -> dilim kümesi.
        candidate_ids  : Yeni haberle en az 1 LSH bandında çakışan (aynı kovaya düşen) aday haber ID'leri.
    """
    start = time.perf_counter()
    lsh_index = MinHashLSH(threshold=threshold, num_perm=num_perm)
    article_by_id: dict[str, NewsArticle] = {}
    shingles_by_id: dict[str, set[str]] = {}

    unique_articles: list[NewsArticle] = []
    matches: list[DuplicateMatch] = []

    for article in articles:
        # 1) Temizle -> 2) 3-gram dilimlere böl -> 3) 128 sayılık MinHash imzasına sıkıştır
        normalized = normalize_text(article.full_text)
        shingles = make_shingles(normalized, shingle_size=shingle_size)
        signature = build_minhash(shingles, num_perm=num_perm)

        # 4) LSH kovalarında sor: "Benimle aynı kovaya düşen daha önceki haberler kimler?"
        #    (7.600 haberin hepsine değil, sadece aynı kovadaki 0-3 adaya bakar!)
        candidate_ids = lsh_index.query(signature)

        # 5) LSH olasılıksal bir tahmindir; nadiren eşik altı false-positive aday döndürebilir.
        #    Bu yüzden sadece dönen birkaç aday üzerinde kesin Jaccard doğrulaması yaparız.
        best_match_id, best_jaccard = _find_best_candidate(
            shingles, candidate_ids, shingles_by_id
        )

        # Eşiği geçiyorsa bu haber zaten havuzda olan bir haberin kopyasıdır -> ele!
        if best_match_id is not None and best_jaccard >= threshold:
            kept = article_by_id[best_match_id]
            matches.append(
                DuplicateMatch(
                    stage="near_minhash_lsh",
                    kept_id=kept.doc_id,
                    dropped_id=article.doc_id,
                    kept_title=kept.title,
                    dropped_title=article.title,
                    exact_jaccard=round(best_jaccard, 4),
                )
            )
            continue

        # Yeni ve benzersiz haber: LSH indeksine ekle ki bundan sonra gelecek kopyalar buna yakalansın
        lsh_index.insert(article.doc_id, signature)
        article_by_id[article.doc_id] = article
        shingles_by_id[article.doc_id] = shingles
        unique_articles.append(article)

    elapsed_ms = (time.perf_counter() - start) * 1000
    return unique_articles, matches, elapsed_ms


def _find_best_candidate(
    shingles: set[str],
    candidate_ids: list[str],
    shingles_by_id: dict[str, set[str]],
) -> tuple[str | None, float]:
    """LSH'nin döndürdüğü adaylar arasından kesin Jaccard skoru en yüksek olanı bulur."""
    best_id: str | None = None
    best_score = 0.0

    for cand_id in candidate_ids:
        score = compute_exact_jaccard(shingles, shingles_by_id[cand_id])
        if score > best_score:
            best_score = score
            best_id = cand_id

    return best_id, best_score


# =============================================================================
# RAPORLAMA VE CLI GİRİŞ NOKTASI
# =============================================================================


def print_summary(
    total_count: int,
    exact_matches: list[DuplicateMatch],
    near_matches: list[DuplicateMatch],
    final_count: int,
    exact_ms: float,
    near_ms: float,
    threshold: float,
    num_perm: int,
    shingle_size: int,
) -> None:
    """Çalıştırma istatistiklerini ve yakalanan gerçek örnekleri terminale yazdırır."""
    removed_total = len(exact_matches) + len(near_matches)
    reduction_pct = (removed_total / total_count * 100) if total_count else 0.0

    print("\n" + "=" * 72)
    print("  DEDUP MINI-PROJE RAPORU (AG News · xxHash + MinHash LSH)")
    print("=" * 72)
    print(f"  Toplam ham haber          : {total_count:,}")
    print(f"  1. Aşama Exact (xxHash)   : -{len(exact_matches):,} kopya ({exact_ms:.1f} ms)")
    print(
        f"  2. Aşama Near (LSH≥{threshold:.2f}) : -{len(near_matches):,} kopya "
        f"({near_ms:.1f} ms | perm={num_perm}, {shingle_size}-gram)"
    )
    print(f"  Kalan benzersiz haber     : {final_count:,} (-%{reduction_pct:.2f} azalma)")
    print(f"  Toplam CPU süresi         : {exact_ms + near_ms:.1f} ms")
    print("=" * 72)

    if exact_matches:
        print(f"\n[Aşama 1] Birebir Kopya Örnekleri (ilk {min(3, len(exact_matches))}):")
        for m in exact_matches[:3]:
            print(f"  • {m.kept_id} == {m.dropped_id} | {m.kept_title[:78]}")

    if near_matches:
        print(f"\n[Aşama 2] Neredeyse Aynı (Syndication) Örnekleri (ilk {min(TOP_EXAMPLES_LIMIT, len(near_matches))}):")
        for m in near_matches[:TOP_EXAMPLES_LIMIT]:
            print(f"  • Jaccard={m.exact_jaccard:.2f} | {m.kept_id} <-> {m.dropped_id}")
            print(f"      Tutulan : {m.kept_title}")
            print(f"      Elenen  : {m.dropped_title}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stage xxHash + MinHash LSH dedup demo.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to AG News CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Path to JSON report")
    parser.add_argument("--threshold", type=float, default=DEFAULT_LSH_THRESHOLD, help="LSH Jaccard threshold")
    parser.add_argument("--num-perm", type=int, default=DEFAULT_NUM_PERM, help="MinHash permutations")
    parser.add_argument("--shingle-size", type=int, default=DEFAULT_SHINGLE_SIZE, help="Word n-gram size")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    articles = load_ag_news(args.data)

    # Aşama 1: Önce çok ucuz olan xxHash ile birebir kopyaları ele
    after_exact, exact_matches, exact_ms = run_exact_dedup(articles)

    # Aşama 2: Kalan benzersiz haberler üzerinde MinHash LSH ile neredeyse aynı kopyaları yakala
    after_near, near_matches, near_ms = run_near_dedup(
        after_exact,
        threshold=args.threshold,
        num_perm=args.num_perm,
        shingle_size=args.shingle_size,
    )

    print_summary(
        total_count=len(articles),
        exact_matches=exact_matches,
        near_matches=near_matches,
        final_count=len(after_near),
        exact_ms=exact_ms,
        near_ms=near_ms,
        threshold=args.threshold,
        num_perm=args.num_perm,
        shingle_size=args.shingle_size,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "config": {
            "dataset": str(args.data.name),
            "threshold": args.threshold,
            "num_perm": args.num_perm,
            "shingle_size": args.shingle_size,
        },
        "metrics": {
            "total_input": len(articles),
            "exact_duplicates_removed": len(exact_matches),
            "near_duplicates_removed": len(near_matches),
            "unique_output": len(after_near),
            "exact_stage_ms": round(exact_ms, 2),
            "near_stage_ms": round(near_ms, 2),
        },
        "exact_matches": [asdict(m) for m in exact_matches],
        "near_matches": [asdict(m) for m in near_matches],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDetaylı JSON raporu kaydedildi: {args.output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
