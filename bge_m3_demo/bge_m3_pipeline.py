"""Çok Dilli Dense + Sparse + Hibrit Embedding Pipeline'ı (BAAI/bge-m3).

Bu script, Trend Gap Finder projesindeki BGE-M3 embedding katmanının en temelde
nasıl çalıştığını Hugging Face'ten alınan 200 gerçek Stack Overflow sorusu üzerinde
adım adım ve şeffaf (saf PyTorch + Transformers) olarak gösterir.

Neden FlagEmbedding wrapper'ı yerine saf PyTorch kullandık?
  1. Modelin arka planda tam olarak ne yaptığını (Tokenizer -> Transformer ->
     CLS + L2 Normalizasyon [Dense] ve sparse_linear.pt + ReLU [Sparse]) tek tek
     kod üzerinde görmek için.
  2. Apple Silicon (MPS FP16), NVIDIA GPU (CUDA FP16) ve CPU'da ek bağımlılık
     çakışması olmadan sorunsuz çalışması için.

Çalıştırma:
    uv run python bge_m3_pipeline.py
    uv run python bge_m3_pipeline.py --query "SQL Server tablo guncellenince trigger nasil yazilir?"
    uv run python bge_m3_pipeline.py --device cpu --limit 50
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

# =============================================================================
# YAPILANDIRMA SABİTLERİ (Hiperparametreler)
# =============================================================================

# Hugging Face Hub'daki resmi BGE-M3 modeli (XLM-RoBERTa-large omurgalı, 568M parametre, 100+ dil).
MODEL_ID = "BAAI/bge-m3"

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "stackoverflow_questions_200.csv"
OUTPUT_PATH = ROOT_DIR / "output" / "bge_m3_report.json"

# DEFAULT_BATCH_SIZE (Aynı Anda İşlenecek Metin Sayısı):
# GPU/MPS bellek kapasitesi ile hız arasındaki dengeyi belirler.
# - 16: 8 GB RAM'li Apple Silicon MacBook Air (MPS FP16) için güvenli ve hızlı.
# - RTX 5090 (32 GB VRAM) gibi sunucularda 64-128 yapılarak ~500+ doküman/sn hıza çıkılır.
# - Çok yükseltirsen bellek taşması (OOM) yaşanabilir; 1 yaparsan GPU paralelliği boşa gider.
DEFAULT_BATCH_SIZE = 16

# DEFAULT_MAX_LENGTH (Maksimum Token Uzunluğu):
# BGE-M3 teknik olarak 8.192 token'a kadar destekler; ancak Self-Attention bellek maliyeti
# uzunlukla karesel O(T^2) artar.
# - 256 token (~180-200 kelime): Başlık + kısa gövde özeti için fazlasıyla yeterli ve çok hızlı.
# - Uzun makale/doküman gömülecekse 512-1024'e çıkarılabilir.
DEFAULT_MAX_LENGTH = 256

# HİBRİT ARAMA AĞIRLIKLARI (Dense + Sparse Birleşimi):
# Final Skor = (DENSE_WEIGHT * CosineBenzerliği) + (SPARSE_WEIGHT * NormalizeSparseSkoru)
# - 0.70 Dense: Anlam benzerliği ve TR <-> EN çapraz dil eşleşmesi için ana omurga.
# - 0.30 Sparse: Hata kodları (42601), API/kütüphane adları (Npgsql, post_save) gibi
#   birebir teknik terimlerde kesinliği keskinleştiren destekleyici katman.
DEFAULT_DENSE_WEIGHT = 0.7
DEFAULT_SPARSE_WEIGHT = 0.3


# =============================================================================
# VERİ MODELLERİ VE BENCHMARK SENARYOLARI
# =============================================================================


@dataclass(frozen=True)
class Document:
    """Veri setindeki tek bir Stack Overflow sorusunu temsil eder (immutable)."""

    doc_id: int
    title: str
    body_snippet: str

    @property
    def text(self) -> str:
        """Embedding'e girecek birleşik metin: başlık her zaman en başta yer alır."""
        if self.body_snippet:
            return f"{self.title}\n{self.body_snippet}"
        return self.title


@dataclass(frozen=True)
class BenchmarkQuery:
    """Dense, Sparse ve Hybrid yöntemlerini kıyaslamak için hazırlanan test senaryosu."""

    name: str
    category: str
    query: str
    expected_doc_id: int


# 4 farklı gerçek dünya zorluğunu test eden senaryolar:
# 1) Türkçe sorgu + 1 ortak teknik isim (PySpark)
# 2) Türkçe sorgu + neredeyse sıfır ortak kelime (ANR / SpeechRecognizer -> "donuyor ve yanit vermiyor")
# 3) Kesin hata kodu ve kütüphane adı (Sparse başlığının parladığı durum)
# 4) Code-Mixed TR+EN (Geliştiricilerin gerçekte aradığı gibi yarı Türkçe yarı İngilizce)
BENCHMARK_QUERIES: tuple[BenchmarkQuery, ...] = (
    BenchmarkQuery(
        name="TR -> EN Saf Turkce (PySpark)",
        category="cross_lingual_tr_en",
        query="PySpark tablosuna ardisik artan numara sutunu nasil eklenir?",
        expected_doc_id=0,
    ),
    BenchmarkQuery(
        name="TR -> EN Sifir Kelime Ortusmesi (Android ANR)",
        category="cross_lingual_zero_overlap",
        query="Android ses tanima uygulamasi donuyor ve yanit vermiyor",
        expected_doc_id=5,
    ),
    BenchmarkQuery(
        name="Kesin Hata Kodu (Sparse Gucu)",
        category="exact_technical_term",
        query="Npgsql 42601 syntax error",
        expected_doc_id=6,
    ),
    BenchmarkQuery(
        name="Code-Mixed TR+EN (Hybrid Gucu)",
        category="code_mixed_hybrid",
        query="Django kullanici guncellenince post_save sinyali gonderme",
        expected_doc_id=2,
    ),
)


# =============================================================================
# DONANIM SEÇİMİ (CUDA / Apple Silicon MPS / CPU)
# =============================================================================


def detect_device(requested: str) -> tuple[torch.device, torch.dtype]:
    """Çalışılan bilgisayardaki en hızlı uyumlu donanımı ve güvenli sayı hassasiyetini seçer.

    - NVIDIA GPU (cuda) veya Apple Silicon GPU (mps) varsa:
      torch.float16 (FP16) kullanılır -> bellek tüketimi yarıya iner (~1.2 GB), hız 2-4x artar.
    - Yalnızca CPU varsa:
      torch.float32 (FP32) kullanılır -> çoğu CPU'da FP16 donanım hızlandırması olmadığı için
      FP32 daha kararlı ve genellikle daha hızlıdır.
    """
    if requested != "auto":
        device = torch.device(requested)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    dtype = torch.float16 if device.type in {"cuda", "mps"} else torch.float32
    return device, dtype


# =============================================================================
# BGE-M3 EMBEDDER ÇEKİRDEĞİ (Dense + Sparse Çift Başlıklı İleri Geçiş)
# =============================================================================


class BGEM3Embedder:
    """BAAI/bge-m3 modelinin Dense ve Sparse başlıklarını şeffaf biçimde çalıştıran sınıf.

    Tek bir Transformer forward pass ile aynı anda iki farklı temsil üretir:
      1) Dense Vektör (1024 boyutlu float dizi)  -> Anlamsal & çapraz dilli benzerlik
      2) Sparse Vektör ({token_id: önem_ağırlığı}) -> Öğrenilmiş kesin terim eşleşmesi
    """

    def __init__(self, model_id: str = MODEL_ID, device_str: str = "auto") -> None:
        self.model_id = model_id
        self.device, self.dtype = detect_device(device_str)

        t0 = time.perf_counter()

        # 1) SentencePiece tabanlı çok dilli tokenizer (250.002 alt-kelime dağarcığı).
        # Metni modelin anlayacağı sayısal token ID'lerine böler.
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # 2) Ana Transformer Encoder omurgası (XLM-RoBERTa-large, 24 katman, 1024 gizli boyut).
        # İlk çalıştırmada Hugging Face'ten indirilir, sonraki çalıştırmalarda ~/.cache'den yüklenir.
        self.model = AutoModel.from_pretrained(model_id, dtype=self.dtype)
        self.model.to(self.device)
        # eval() modu Dropout gibi eğitim katmanlarını kapatır; deterministik çıkarım sağlar.
        self.model.eval()

        # 3) BGE-M3'ün resmi Sparse (Lexical Weight) başlığı:
        # Sadece 1024 -> 1 boyutunda tek bir lineer katmandır (~4 KB!).
        # Her token'ın 1024 boyutlu bağlamsal vektörünü alıp tek bir "önem puanına" indirger.
        sparse_weights_path = hf_hub_download(repo_id=model_id, filename="sparse_linear.pt")
        sparse_state = torch.load(sparse_weights_path, map_location="cpu", weights_only=True)
        self.sparse_linear = torch.nn.Linear(self.model.config.hidden_size, 1)
        self.sparse_linear.load_state_dict(sparse_state)
        self.sparse_linear.to(device=self.device, dtype=self.dtype)
        self.sparse_linear.eval()

        # Sparse sözlüğüne girmemesi gereken özel kontrol tokenları (<s>, </s>, <pad>, <unk>).
        # Bunlar her cümlede bulunduğu için dahil edilirse tüm dokümanlar yapay olarak benzer çıkar.
        self.special_token_ids = {
            tid
            for tid in (
                self.tokenizer.cls_token_id,
                self.tokenizer.sep_token_id,
                self.tokenizer.pad_token_id,
                self.tokenizer.unk_token_id,
            )
            if tid is not None
        }
        self.load_seconds = time.perf_counter() - t0

    @torch.inference_mode()
    def encode(
        self,
        texts: list[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> tuple[np.ndarray, list[dict[int, float]]]:
        """Verilen metin listesini tek geçişte (Dense matris, Sparse sözlük listesi) olarak kodlar.

        @torch.inference_mode() dekoratörü PyTorch'a "eğitim yapmıyoruz, türev/gradyan
        hesaplama" der; böylece bellek kullanımı düşer ve çıkarım hızlanır.
        """
        dense_chunks: list[np.ndarray] = []
        sparse_list: list[dict[int, float]] = []

        # Bellek taşmasını önlemek için metinleri batch_size'lık gruplar halinde işleriz.
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            # padding=True: Batch içindeki kısa cümleleri en uzun cümleye <pad> ile hizalar.
            # truncation=True: max_length'i aşan uzun metinleri güvenle keser.
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)

            # Transformer ileri geçişi: çıktı boyutu [Batch, TokenSayısı, 1024]
            outputs = self.model(**encoded)
            hidden = outputs.last_hidden_state

            # -----------------------------------------------------------------
            # BAŞLIK 1: DENSE VEKTÖR (Anlamsal Temsil)
            # -----------------------------------------------------------------
            # İndeks 0'daki <s> (CLS) token'ı, 24 katman Self-Attention boyunca
            # cümledeki tüm kelimelerden bağlam topladığı için cümlenin özetini taşır.
            # FP16'dan float32'ye çekip L2 normalizasyonu yaparız (vektör boyu = 1.0).
            # Boyu 1.0 olan iki vektörün nokta çarpımı (dot product) doğrudan
            # Cosine Similarity değerine eşittir.
            cls_vecs = hidden[:, 0, :].float()
            cls_vecs = torch.nn.functional.normalize(cls_vecs, p=2, dim=-1)
            dense_chunks.append(cls_vecs.cpu().numpy())

            # -----------------------------------------------------------------
            # BAŞLIK 2: SPARSE VEKTÖR (Öğrenilmiş Kelime / Terim Ağırlıkları)
            # -----------------------------------------------------------------
            # Her token'ın [1024] vektörü sparse_linear(1024 -> 1) katmanından geçer.
            # ReLU(x) = max(0, x) sayesinde önemsiz/dolgu kelimeler sıfırlanır (atılır),
            # yalnızca pozitif ağırlık alan kritik terimler saklanır.
            token_weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1).float().cpu().numpy()
            input_ids = encoded["input_ids"].cpu().numpy()
            attention_mask = encoded["attention_mask"].cpu().numpy()

            # Her doküman için {token_id: en_yüksek_ağırlık} sözlüğü oluştur.
            # Aynı kelime cümlede birden fazla kez geçiyorsa (örn. "django" 3 kez),
            # en yüksek bağlamsal ağırlık (max-pooling) korunur.
            for ids_row, mask_row, weights_row in zip(input_ids, attention_mask, token_weights):
                lexical: dict[int, float] = {}
                for token_id, mask_val, weight in zip(ids_row, mask_row, weights_row):
                    if mask_val == 0:
                        # Padding (<pad>) pozisyonlarını tamamen atla
                        continue
                    tid = int(token_id)
                    if tid in self.special_token_ids:
                        continue
                    w = float(weight)
                    if w <= 0.0:
                        # ReLU sonrası 0 gelen dolgu kelimelerini saklamaya gerek yok
                        continue
                    if tid not in lexical or w > lexical[tid]:
                        lexical[tid] = w
                sparse_list.append(lexical)

        dense_matrix = np.vstack(dense_chunks) if dense_chunks else np.empty((0, 1024), dtype=np.float32)
        return dense_matrix, sparse_list

    def decode_sparse_top_tokens(self, sparse_vec: dict[int, float], top_k: int = 10) -> list[tuple[str, float]]:
        """Sayısal token_id ağırlıklarını insanın okuyabileceği (kelime_parçası, ağırlık) listesine çevirir."""
        ranked = sorted(sparse_vec.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.tokenizer.decode([tid]).strip(), round(weight, 4)) for tid, weight in ranked]


# =============================================================================
# BENZERLİK VE HİBRİT SKORLAMA FONKSİYONLARI
# =============================================================================


def compute_sparse_scores(query_sparse: dict[int, float], doc_sparse_list: list[dict[int, float]]) -> np.ndarray:
    """Sorgu ile her doküman arasındaki Sparse (Lexical) iç çarpım skorunu hesaplar.

    Formül: sum_{t in Q ∩ D} w_Q(t) * w_D(t)
    Yalnızca hem sorguda hem dokümanda ortak bulunan tokenların ağırlıkları çarpılıp toplanır.
    Ortak token yoksa skor 0.0 çıkar (saf TR -> EN aramalarda Sparse'ın zayıf kalma sebebi budur).
    """
    scores = np.zeros(len(doc_sparse_list), dtype=np.float32)
    if not query_sparse:
        return scores

    for idx, doc_sparse in enumerate(doc_sparse_list):
        total = 0.0
        for tid, q_weight in query_sparse.items():
            d_weight = doc_sparse.get(tid)
            if d_weight is not None:
                total += q_weight * d_weight
        scores[idx] = total
    return scores


def normalize_min_max(scores: np.ndarray) -> np.ndarray:
    """Sparse iç çarpım skorlarını [0, 1] aralığına ölçekler.

    Neden gerekli? Dense (Cosine) skoru doğal olarak [0, 1] arasındadır;
    Sparse skoru ise doküman uzunluğuna göre 0.05 de olabilir 2.40 da olabilir.
    Ölçeklemeden toplarsak bir taraf diğerini baskılar.
    """
    max_val = float(scores.max()) if len(scores) else 0.0
    if max_val <= 1e-9:
        return np.zeros_like(scores)
    return scores / max_val


def load_documents(csv_path: Path, limit: int | None = None) -> list[Document]:
    """Stack Overflow CSV veri setini okuyup Document nesnelerine dönüştürür."""
    docs: list[Document] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            docs.append(
                Document(
                    doc_id=int(row["id"]),
                    title=row["title"].strip(),
                    body_snippet=row["body_snippet"].strip(),
                )
            )
            if limit is not None and len(docs) >= limit:
                break
    return docs


def rank_top_k(scores: np.ndarray, docs: list[Document], top_k: int = 3) -> list[dict[str, Any]]:
    """Skor dizisini büyükten küçüğe sıralayıp en iyi top_k dokümanı döndürür."""
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [
        {
            "rank": rank + 1,
            "doc_id": docs[idx].doc_id,
            "score": round(float(scores[idx]), 4),
            "title": docs[idx].title,
        }
        for rank, idx in enumerate(top_indices)
    ]


def find_rank(scores: np.ndarray, docs: list[Document], expected_doc_id: int) -> int:
    """Beklenen doğru dokümanın arama sonuçlarında kaçıncı sırada (1-tabanlı) geldiğini bulur."""
    order = np.argsort(scores)[::-1]
    for pos, idx in enumerate(order, start=1):
        if docs[idx].doc_id == expected_doc_id:
            return pos
    return -1


def run_query(
    embedder: BGEM3Embedder,
    query: str,
    docs: list[Document],
    doc_dense: np.ndarray,
    doc_sparse: list[dict[int, float]],
    top_k: int = 3,
) -> dict[str, Any]:
    """Tek bir sorguyu Dense, Sparse ve Hybrid olarak çalıştırıp sonuçları karşılaştırmalı döndürür."""
    # Sorguyu da dokümanlarla aynı uzaya (Dense + Sparse) gömüyoruz
    q_dense_mat, q_sparse_list = embedder.encode([query], batch_size=1)
    q_dense = q_dense_mat[0]
    q_sparse = q_sparse_list[0]

    # 1) Dense skor: [N, 1024] @ [1024] matris çarpımı -> tüm 200 doküman için Cosine Similarity (<0.1 ms)
    dense_scores = doc_dense @ q_dense

    # 2) Sparse skor: Ortak token ağırlıklarının iç çarpımı
    sparse_raw = compute_sparse_scores(q_sparse, doc_sparse)

    # 3) Hibrit skor: Anlam (0.70) + Kesin terim (0.30) birleşimi
    sparse_norm = normalize_min_max(sparse_raw)
    hybrid_scores = DEFAULT_DENSE_WEIGHT * dense_scores + DEFAULT_SPARSE_WEIGHT * sparse_norm

    return {
        "query": query,
        "query_sparse_tokens": embedder.decode_sparse_top_tokens(q_sparse, top_k=8),
        "dense_scores": dense_scores,
        "sparse_raw": sparse_raw,
        "hybrid_scores": hybrid_scores,
        "top_dense": rank_top_k(dense_scores, docs, top_k=top_k),
        "top_sparse": rank_top_k(sparse_raw, docs, top_k=top_k),
        "top_hybrid": rank_top_k(hybrid_scores, docs, top_k=top_k),
    }


# =============================================================================
# CLI ARAYÜZÜ VE ANA AKIŞ
# =============================================================================


def parse_args() -> argparse.Namespace:
    """Komut satırı argümanlarını ayrıştırır."""
    parser = argparse.ArgumentParser(description="BGE-M3 Dense + Sparse + Hibrit arama demosu")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "mps", "cuda", "cpu"],
        help="Çalışma donanımı (varsayılan: auto -> CUDA > MPS > CPU)",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch boyutu")
    parser.add_argument("--limit", type=int, default=None, help="Opsiyonel maksimum doküman sayısı")
    parser.add_argument("--top-k", type=int, default=3, help="Gösterilecek en iyi sonuç adedi")
    parser.add_argument("--query", type=str, default=None, help="Özel Türkçe veya İngilizce sorgu dene")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    docs = load_documents(DATA_PATH, limit=args.limit)

    print(f"=== BGE-M3 Dense + Sparse + Hybrid Demo ({len(docs)} Stack Overflow Sorusu) ===")
    embedder = BGEM3Embedder(MODEL_ID, device_str=args.device)
    print(f"Model      : {MODEL_ID}")
    print(f"Donanim    : {embedder.device} ({embedder.dtype})")
    print(f"Yukleme    : {embedder.load_seconds:.2f} sn")

    # Tüm dokümanları tek seferde Dense + Sparse olarak vektörleştir (indeksleme aşaması)
    t0 = time.perf_counter()
    doc_dense, doc_sparse = embedder.encode([d.text for d in docs], batch_size=args.batch_size)
    encode_sec = time.perf_counter() - t0
    throughput = len(docs) / max(encode_sec, 1e-6)
    avg_sparse_nnz = float(np.mean([len(s) for s in doc_sparse]))

    print(f"Vektorleme : {encode_sec:.2f} sn ({throughput:.1f} dokuman/sn)")
    print(f"Dense Boyut: {doc_dense.shape} (float32, L2-normalized)")
    print(f"Sparse Ort.: {avg_sparse_nnz:.1f} aktif token / dokuman (250.002 vocab icinde)")

    # Sparse X-Ray: BGE-M3'ün gerçek bir teknik soruda hangi parçalara ağırlık verdiğini göster
    if len(docs) > 6:
        sample_doc = docs[6]
        xray_tokens = embedder.decode_sparse_top_tokens(doc_sparse[6], top_k=8)
        print(f"\n--- Sparse Lexical Weight X-Ray (Doc #{sample_doc.doc_id}) ---")
        print(f"Baslik: {sample_doc.title}")
        print("En Yuksek Agirlikli Tokenlar:", xray_tokens)
    else:
        sample_doc = docs[0]
        xray_tokens = embedder.decode_sparse_top_tokens(doc_sparse[0], top_k=8)

    # Kullanıcı --query verdiyse sadece o özel sorguyu çalıştırıp çık
    if args.query:
        res = run_query(embedder, args.query, docs, doc_dense, doc_sparse, top_k=args.top_k)
        print(f"\n--- Ozel Sorgu: {args.query!r} ---")
        print("Sorgu Sparse Tokenlari:", res["query_sparse_tokens"])
        for mode_label, key in (("DENSE", "top_dense"), ("SPARSE", "top_sparse"), ("HYBRID", "top_hybrid")):
            print(f"\n[{mode_label}]")
            for item in res[key]:
                print(f"  #{item['rank']} (doc={item['doc_id']}, skor={item['score']:.4f}) {item['title']}")
        return 0

    # Varsayılan mod: 4 senaryo benchmark'ını koş ve JSON raporunu üret
    report_queries: list[dict[str, Any]] = []
    print("\n--- 4 Senaryo Benchmark (Dense vs Sparse vs Hybrid) ---")
    for bq in BENCHMARK_QUERIES:
        res = run_query(embedder, bq.query, docs, doc_dense, doc_sparse, top_k=args.top_k)
        dense_rank = find_rank(res["dense_scores"], docs, bq.expected_doc_id)
        sparse_rank = find_rank(res["sparse_raw"], docs, bq.expected_doc_id)
        hybrid_rank = find_rank(res["hybrid_scores"], docs, bq.expected_doc_id)

        print(f"\n[{bq.name}]")
        print(f"  Sorgu  : {bq.query}")
        print(f"  Hedef  : doc #{bq.expected_doc_id} -> {docs[bq.expected_doc_id].title}")
        print(f"  Sira   : Dense=#{dense_rank} | Sparse=#{sparse_rank} | Hybrid=#{hybrid_rank}")
        print(
            f"  Top-1 Dense  : (doc={res['top_dense'][0]['doc_id']}, {res['top_dense'][0]['score']:.4f}) "
            f"{res['top_dense'][0]['title']}"
        )
        print(
            f"  Top-1 Sparse : (doc={res['top_sparse'][0]['doc_id']}, {res['top_sparse'][0]['score']:.4f}) "
            f"{res['top_sparse'][0]['title']}"
        )
        print(
            f"  Top-1 Hybrid : (doc={res['top_hybrid'][0]['doc_id']}, {res['top_hybrid'][0]['score']:.4f}) "
            f"{res['top_hybrid'][0]['title']}"
        )

        report_queries.append(
            {
                "name": bq.name,
                "category": bq.category,
                "query": bq.query,
                "expected_doc_id": bq.expected_doc_id,
                "expected_title": docs[bq.expected_doc_id].title,
                "ranks": {"dense": dense_rank, "sparse": sparse_rank, "hybrid": hybrid_rank},
                "query_sparse_tokens": res["query_sparse_tokens"],
                "top_dense": res["top_dense"],
                "top_sparse": res["top_sparse"],
                "top_hybrid": res["top_hybrid"],
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": MODEL_ID,
        "device": str(embedder.device),
        "dtype": str(embedder.dtype),
        "document_count": len(docs),
        "load_seconds": round(embedder.load_seconds, 2),
        "encode_seconds": round(encode_sec, 2),
        "docs_per_second": round(throughput, 2),
        "dense_dim": int(doc_dense.shape[1]),
        "avg_sparse_active_tokens": round(avg_sparse_nnz, 2),
        "sparse_xray_doc_6": {"title": sample_doc.title, "top_tokens": xray_tokens},
        "benchmarks": report_queries,
    }
    OUTPUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapor kaydedildi: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
