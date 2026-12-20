"""Guardrailed RAG Engine & LLM Orchestrator for EduPulse AI (Group 3)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import requests
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


COMMON_STOPWORDS = {
    "dan", "atau", "yang", "di", "ke", "dari", "pada", "untuk", "dengan", "dalam",
    "ini", "itu", "apa", "siapa", "kapan", "dimana", "mengapa", "kenapa", "bagaimana",
    "gimana", "tolong", "buatkan", "coba", "berikan", "kasih", "saya", "aku", "kami",
    "kita", "anda", "dia", "mereka", "nya", "ada", "adalah", "bisa", "dapat", "mau",
    "ingin", "lagi", "juga", "saja", "aja", "sudah", "belum", "tidak", "gak", "nggak",
    "the", "and", "or", "is", "are", "of", "to", "in", "for", "with", "this", "that",
}

DOMAIN_ANCHORS = {
    "mahasiswa", "siswa", "belajar", "gaya", "video", "latihan", "soal", "modul",
    "diskusi", "nilai", "ipk", "dropout", "lulus", "gagal", "kampus", "kuliah",
    "oulad", "mooc", "kdd", "ednet", "fslsm", "sequential", "global",
    "gambar", "foto", "scan", "dokumen", "faktur", "template", "tulisan", "tangan",
    "huruf", "angka", "matematika", "rumus", "fatura", "emnist", "iam", "fragnet",
    "paper", "abstrak", "jurnal", "riset", "topik", "review", "reviewer", "revisi",
    "politeness", "peerread", "nips", "acl", "iclr", "cfdtm", "etm", "dit", "cnn",
    "model", "metrik", "akurasi", "silhouette", "nmi", "ari", "pyspark", "rag",
    "kelompok", "anggota", "edupulse", "a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4",
    "c1", "c2", "c3", "c4",
}


class GuardrailedRAGEngine:
    """Loads persistent PySpark/TF-IDF vector store and enforces strict domain guardrails."""

    def __init__(self, vector_store_dir: Path, data_summary_dir: Path):
        self.vs_dir = vector_store_dir
        self.summary_dir = data_summary_dir
        self.chunks_df = pd.read_parquet(self.vs_dir / "rag_chunks.parquet")
        self.vectorizer = joblib.load(self.vs_dir / "rag_vectorizer.joblib")
        self.matrix = sparse.load_npz(self.vs_dir / "rag_matrix.npz")
        try:
            self.vectorizer.transform(["test"])
        except Exception:
            # Rebuild matrix on the fly if scikit-learn version differs from Colab (1.6.1)
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
            corpus = (self.chunks_df["title"].astype(str) + " " + self.chunks_df["content"].astype(str)).tolist()
            self.matrix = self.vectorizer.fit_transform(corpus)
        reg_p = self.summary_dir / "slot_registry.json"
        self.registry = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else {}

    def _filtered_tokens(self, text: str) -> List[str]:
        toks = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        return [t for t in toks if t not in COMMON_STOPWORDS and len(t) >= 2]

    def retrieve(self, query: str, top_k: int = 4) -> Tuple[bool, float, List[Dict[str, Any]]]:
        """Return (is_in_domain, max_similarity, retrieved_chunks)."""
        meaningful = self._filtered_tokens(query)
        anchor_hits = any(t in DOMAIN_ANCHORS for t in meaningful)

        clean_query = " ".join(meaningful) if meaningful else query
        q_vec = self.vectorizer.transform([clean_query])
        sims = cosine_similarity(q_vec, self.matrix).ravel()
        top_idx = np.argsort(-sims)[:top_k]
        max_sim = float(sims[top_idx[0]]) if len(top_idx) > 0 else 0.0

        # Guardrail dua lapis: harus ada kemiripan bermakna ATAU kata kunci domain
        in_domain = (max_sim >= 0.09) or (anchor_hits and max_sim >= 0.03)
        hits = []
        for idx in top_idx:
            row = self.chunks_df.iloc[int(idx)]
            hits.append({
                "chunk_id": str(row["chunk_id"]),
                "slot_id": str(row["slot_id"]),
                "title": str(row["title"]),
                "content": str(row["content"]),
                "score": round(float(sims[int(idx)]), 4),
            })
        return in_domain, max_sim, hits

    def detect_intent(self, text: str, has_file: bool = False) -> str:
        """Route 1x chat input to student pipeline, image pipeline, document pipeline, RAG QA, or block."""
        tl = text.lower()
        if has_file or any(k in tl for k in ["gambar", "foto", "scan", "faktur", "tulisan tangan", "coretan rumus"]):
            return "PIPELINE_GAMBAR"

        has_student_nums = bool(re.search(r"\d", tl)) and any(
            k in tl for k in ["video", "nonton", "menonton", "latihan", "soal", "modul", "diskusi", "nilai", "ipk"]
        )
        if has_student_nums:
            return "PIPELINE_SISWA"

        is_doc_eval = len(text.split()) >= 18 and any(
            k in tl for k in ["abstrak", "abstract", "paper", "reviewer", "review", "naskah", "we propose", "experiments", "baseline", "accept", "reject"]
        )
        if is_doc_eval or ("reviewer" in tl and ('"' in text or ":" in text)):
            return "PIPELINE_DOKUMEN"

        in_domain, _, _ = self.retrieve(text)
        return "RAG_QA" if in_domain else "GUARDRAIL_BLOCK"

    def _call_gemini(
        self,
        api_key: str,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        pil_img: Any = None,
    ) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        contents: Any = user_prompt
        if pil_img is not None:
            img_copy = pil_img.convert("RGB")
            img_copy.thumbnail((1024, 1024))
            contents = [img_copy, user_prompt]

        resp = client.models.generate_content(
            model=model_id,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
            ),
        )
        return (resp.text or "").strip()

    def _call_groq(self, api_key: str, model_id: str, system_prompt: str, user_prompt: str) -> str:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model_id,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def synthesize_answer(
        self,
        user_query: str,
        context_blocks: List[str],
        offline_fallback: str,
        provider: str = "offline",
        api_key: str = "",
        model_id: str = "",
        pil_img: Any = None,
    ) -> Tuple[str, str]:
        """Generate natural Indonesian response strictly grounded in RAG context and model results."""
        if provider == "offline" or not api_key.strip():
            return offline_fallback, "Strict Retrieval (Offline)"

        system_prompt = (
            "Anda adalah EduPulse AI, asisten akademik yang berbicara dengan bahasa Indonesia sehari-hari yang natural, "
            "ringkas, hangat, dan langsung ke poin praktis. "
            "GAYA JAWABAN: Anggap Anda sedang berbicara langsung dengan dosen wali, admin kampus, atau mahasiswa—JANGAN awali jawaban "
            "dengan perkenalan kaku seperti 'Halo! Saya EduPulse AI dari Kelompok 3'. "
            "SEMBUNYIKAN ISTILAH & LABEL INTERNAL: Kecuali pengguna memang bertanya langsung soal model, algoritma, kode cluster, atau metrik evaluasi "
            "(misalnya pertanyaan teknis dari dosen penguji), JANGAN pernah menyebut kode slot (A1-A4, B1-B4, C1-C4), "
            "kode cluster/template internal (seperti 'Cluster 16', 'Template_2', 'Writer_001', 'Topic 12', 'Profile Cluster 2'), "
            "nama model/algoritma (XGBoost, PCA, K-Means, LDA, DiT, ResNet, TextCNN, CFDTM, Stacked Classifier), "
            "nama dataset internal, maupun angka probabilitas/jarak/akurasi mentah. Detail teknis sudah ada di panel terpisah. "
            "ATURAN KHUSUS GAMBAR (JIKA ADA LAMPIRAN FOTO): "
            "1) Lihat dulu isi gambarnya secara visual: jika gambar JELAS bukan dokumen/faktur/formulir dan bukan tulisan tangan/catatan/rumus akademik "
            "(misal foto makanan, selfie, hewan, pemandangan, atau objek umum), tolak dengan sopan tanpa memaksakan hasil model dokumen atau tulisan tangan. "
            "2) Jika gambar adalah dokumen/faktur, nyatakan dengan jelas bahwa ini adalah dokumen/faktur, sebutkan informasi penting yang terlihat di gambar "
            "(misal nomor/total jika terbaca), lalu jelaskan ciri tata letaknya dengan memadukan pengamatan visual dan `layout_description` serta `similarity_level` di konteks "
            "tanpa menyebut kata 'Cluster' atau 'Template_...'. "
            "3) Jika gambar adalah tulisan tangan atau rumus matematika, bacakan dan periksa isi tulisannya secara visual (misal apakah hitungannya benar) "
            "serta rangkum konsistensi goresannya dengan bahasa manusia biasa. "
            "ATURAN KETAT (GUARDRAIL): Hanya gunakan fakta dari KONTEKS TERVERIFIKASI atau isi visual gambar yang dilampirkan. "
            "Jika pertanyaan di luar topik akademik, pembelajaran mahasiswa, dokumen/tulisan tangan, atau riset yang ada di konteks, tolak dengan sopan tanpa mengarang."
        )
        ctx_joined = "\n\n".join(context_blocks)
        user_prompt = f"KONTEKS TERVERIFIKASI:\n{ctx_joined}\n\nPERTANYAAN / KASUS USER:\n{user_query}"

        try:
            if provider == "gemini":
                txt = self._call_gemini(
                    api_key.strip(),
                    model_id or "gemini-3.5-flash-lite",
                    system_prompt,
                    user_prompt,
                    pil_img=pil_img,
                )
                return txt or offline_fallback, f"Gemini ({model_id or 'flash-lite'})"
            if provider == "groq":
                txt = self._call_groq(api_key.strip(), model_id or "llama-3.3-70b-versatile", system_prompt, user_prompt)
                return txt or offline_fallback, f"Groq ({model_id or 'llama-3.3-70b-versatile'})"
        except Exception as e:
            return f"{offline_fallback}\n\n*(Catatan: API LLM sedang tidak aktif/limit: {e}; menampilkan ringkasan Strict Retrieval.)*", "Strict Retrieval (Fallback)"

        return offline_fallback, "Strict Retrieval"
