"""EduPulse AI — Clean Gemini-style Streamlit App for Group 3 (12 Models + PySpark + RAG)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from PIL import Image

from pipeline_engine import Group3PipelineEngine, extract_student_params_regex
from rag_engine import GuardrailedRAGEngine


APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
VS_DIR = APP_DIR / "vector_store"
SUMMARY_DIR = APP_DIR / "data_summary"


st.set_page_config(
    page_title="EduPulse AI — Asisten Cerdas Akademik",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle clean typography & centered Gemini-like reading width
st.markdown(
    """
    <style>
    .block-container { max-width: 900px; padding-top: 2rem; padding-bottom: 5rem; }
    .stChatMessage { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_engines():
    rag = GuardrailedRAGEngine(VS_DIR, SUMMARY_DIR) if (VS_DIR / "rag_chunks.parquet").exists() else None
    pipe = Group3PipelineEngine(MODELS_DIR)
    return rag, pipe


def _format_offline_rag(hits: List[Dict[str, Any]]) -> str:
    if not hits:
        return "Belum ditemukan referensi yang cocok di basis data kelompok."
    top = hits[0]
    lines = [top["content"]]
    if len(hits) > 1 and hits[1]["score"] >= 0.08:
        lines.append(f"\nInformasi terkait lainnya ({hits[1]['slot_id']}): {hits[1]['content']}")
    return "\n".join(lines)


def _format_student_offline(res: Dict[str, Any]) -> str:
    p = res["parsed_inputs"]
    steps = res["steps"]
    style = steps.get("A4", {}).get("learning_style", "Belum tersedia")
    a1_st = steps.get("A1", {}).get("status", "Belum tersedia")
    a2_st = steps.get("A2", {}).get("predicted_status", "")
    a3_note = steps.get("A3", {}).get("focus_note", "")
    risk_txt = f"{a1_st}" + (f" (status akademik A2: {a2_st})" if a2_st else "")
    return (
        f"Berdasarkan aktivitas yang Anda ceritakan (video {int(p['video'])}x, latihan {int(p['latihan'])}x, "
        f"modul {int(p['modul'])}x, diskusi {int(p['diskusi'])}x, nilai {p['nilai']:.0f}), "
        f"mahasiswa ini tergolong memiliki gaya belajar **{style}** dan berada pada kondisi **{risk_txt}**. "
        f"{a3_note}."
    )


def _format_image_offline(res: Dict[str, Any], filename: str) -> str:
    steps = res["steps"]
    parts = [f"Berikut hasil analisis gambar **{filename}** oleh pipeline citra tim:"]
    if "B4" in steps and "cluster_label" in steps["B4"]:
        parts.append(f"- **Tata Letak Dokumen (B4):** Cocok dengan **{steps['B4']['cluster_label']}** (jarak {steps['B4']['min_distance']}).")
    if "B1" in steps and "predicted_writer" in steps["B1"]:
        parts.append(f"- **Pola Penulis (B1):** Mengarah ke **{steps['B1']['predicted_writer']}** (keyakinan {steps['B1']['confidence']:.1%}).")
    if "B3" in steps and "predicted_char" in steps["B3"]:
        parts.append(f"- **Karakter Dominan (B3):** Terbaca karakter **'{steps['B3']['predicted_char']}'** ({steps['B3']['confidence']:.1%}).")
    if "B2" in steps and "predicted_symbol" in steps["B2"]:
        parts.append(f"- **Simbol Matematika (B2):** Terbaca simbol **'{steps['B2']['predicted_symbol']}'** ({steps['B2']['confidence']:.1%}).")
    return "\n".join(parts)


def _format_doc_offline(res: Dict[str, Any]) -> str:
    steps = res["steps"]
    parts = ["Berikut hasil evaluasi naskah / review Anda:"]
    if "C4" in steps and "topic_id" in steps["C4"]:
        kws = ", ".join(steps["C4"].get("keywords", []))
        parts.append(f"- **Topik Riset Utama (C4):** Topik #{steps['C4']['topic_id']} (kata kunci: {kws}).")
    if "C2" in steps and "prediction" in steps["C2"]:
        parts.append(f"- **Peluang Penerimaan Naskah (C2):** **{steps['C2']['prediction']}** (probabilitas {steps['C2']['accept_probability']:.1%}).")
    if "C1" in steps and "tone_signal" in steps["C1"]:
        parts.append(f"- **Sinyal Nada Review (C1):** **{steps['C1']['tone_signal']}** (skor {steps['C1']['review_accept_signal']:.1%}).")
    return "\n".join(parts)


def main():
    rag, pipe = load_engines()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # Minimal Sidebar
    with st.sidebar:
        st.subheader("EduPulse AI")
        if st.button("+ Chat Baru", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

        st.divider()
        st.caption("Pengaturan Bahasa LLM (Opsional)")
        secret_gemini = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
        secret_groq = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""

        provider_choice = st.selectbox(
            "Mesin Penulis Jawaban",
            ["Auto (Secrets / Offline)", "Google Gemini (Gratis)", "Groq Llama/OSS (Gratis)", "Strict Retrieval Offline"],
            index=0,
        )
        custom_key = st.text_input("API Key (jika tidak pakai st.secrets)", type="password", placeholder="Opsional...")

        if provider_choice == "Google Gemini (Gratis)":
            provider, api_key, model_id = "gemini", custom_key or secret_gemini, st.text_input("Model Gemini", value="gemini-3.5-flash-lite")
        elif provider_choice == "Groq Llama/OSS (Gratis)":
            provider, api_key, model_id = "groq", custom_key or secret_groq, st.text_input("Model Groq", value="llama-3.3-70b-versatile")
        elif provider_choice == "Strict Retrieval Offline":
            provider, api_key, model_id = "offline", "", ""
        else:
            if secret_gemini:
                provider, api_key, model_id = "gemini", secret_gemini, "gemini-3.5-flash-lite"
            elif secret_groq:
                provider, api_key, model_id = "groq", secret_groq, "llama-3.3-70b-versatile"
            else:
                provider, api_key, model_id = "offline", "", ""

        st.divider()
        if rag is not None:
            st.success(f"Basis Data RAG Aktif ({len(rag.registry)} slot)")
            with st.expander("Ringkasan Slot Model"):
                for sid, info in sorted(rag.registry.items()):
                    st.caption(f"**{sid}** • {info.get('dataset_name')} ({info.get('curated_rows', 0):,} baris)")
        else:
            st.warning("Folder vector_store/ belum diekstrak ke EduPulse_App/.")

    # Guard if assets missing
    if rag is None:
        st.title("EduPulse AI")
        st.info(
            "Folder `vector_store/` dan `models/` belum ada di dalam folder aplikasi ini.\n\n"
            "Ekstrak file `EduPulse_GitHub_Assets.zip` hasil `Master_BDA_RAG_Builder.ipynb` ke dalam folder ini, "
            "lalu refresh halaman."
        )
        return

    # Empty State Greeting (Clean Gemini Style)
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown("## Halo, ada yang bisa dibantu?")
        st.caption(
            "Tanyakan pola belajar mahasiswa dari data kampus, cek kondisi mahasiswa baru, unggah foto dokumen atau tulisan tangan, hingga konsultasi draf paper Anda."
        )
        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Cek gaya belajar & risiko mahasiswa", use_container_width=True):
                st.session_state.pending_prompt = (
                    "Tolong cek kondisi mahasiswa ini: semester ini dia menonton video materi sekitar 48 kali, "
                    "mengerjakan 18 latihan soal, membuka modul 15 kali, diskusi 35 kali, dan nilai rata-ratanya 76."
                )
                st.rerun()
            if st.button("Tanya pola belajar dari data kampus", use_container_width=True):
                st.session_state.pending_prompt = (
                    "Dari data perkuliahan online kampus yang ada, kalau mahasiswa sering menonton video "
                    "tetapi jarang latihan soal itu gaya belajarnya seperti apa?"
                )
                st.rerun()
        with c2:
            if st.button("Review draf abstrak atau komentar dosen", use_container_width=True):
                st.session_state.pending_prompt = (
                    'Reviewer saya menulis: "We thank the authors for their clear writing, however the baseline '
                    'comparisons are insufficient and we cannot recommend acceptance." Maksudnya bagaimana dan apa yang perlu diperbaiki?'
                )
                st.rerun()
            if st.button("Uji pertanyaan di luar topik kampus", use_container_width=True):
                st.session_state.pending_prompt = "Buatkan resep nasi goreng spesial dan siapa pemenang piala dunia?"
                st.rerun()

    # Render History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("file_name"):
                st.caption(f"Lampiran: `{msg['file_name']}`")
            st.markdown(msg["content"])
            if msg.get("trace"):
                with st.expander("Lihat proses model & sumber data RAG"):
                    st.json(msg["trace"])

    # Unified 1x Chat Input (+ Image / Text / PDF upload)
    chat_val = st.chat_input(
        "Ketik pertanyaan atau ceritakan kasusnya di sini...",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "txt", "pdf"],
    )

    user_text = ""
    uploaded_file = None
    if chat_val is not None:
        user_text = (chat_val.text or "").strip()
        if chat_val.files:
            uploaded_file = chat_val.files[0]
    elif st.session_state.pending_prompt:
        user_text = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_text or uploaded_file is not None:
        file_name = uploaded_file.name if uploaded_file is not None else None
        extra_doc_text = ""
        pil_img = None

        if uploaded_file is not None:
            raw_bytes = uploaded_file.read()
            if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                pil_img = Image.open(io.BytesIO(raw_bytes))
            elif file_name.lower().endswith(".txt"):
                extra_doc_text = raw_bytes.decode("utf-8", errors="ignore")
            elif file_name.lower().endswith(".pdf"):
                try:
                    import pypdf

                    reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
                    extra_doc_text = "\n".join((pg.extract_text() or "") for pg in reader.pages[:5])
                except Exception:
                    extra_doc_text = ""

        display_text = user_text or (f"Tolong analisis lampiran {file_name}." if file_name else "")
        combined_text = (user_text + "\n" + extra_doc_text).strip()

        st.session_state.messages.append({"role": "user", "content": display_text, "file_name": file_name})
        with st.chat_message("user"):
            if file_name:
                st.caption(f"Lampiran: `{file_name}`")
            st.markdown(display_text)

        with st.chat_message("assistant"):
            with st.spinner("Menganalisis..."):
                intent = rag.detect_intent(combined_text, has_file=(pil_img is not None))
                _, max_sim, hits = rag.retrieve(combined_text or "dokumen gambar", top_k=3)
                rag_contexts = [f"[{h['slot_id']} - {h['title']}] {h['content']}" for h in hits]

                if intent == "GUARDRAIL_BLOCK":
                    answer = (
                        "Maaf, saya tidak dapat menjawab pertanyaan tersebut karena berada di luar lingkup data akademik, "
                        "pembelajaran mahasiswa, dokumen, dan riset Kelompok 3 yang tersimpan pada sistem ini."
                    )
                    trace = {"intent": intent, "max_similarity": max_sim, "guardrail": "Diblokir (Di luar domain)"}
                elif intent == "PIPELINE_SISWA":
                    params = extract_student_params_regex(combined_text)
                    res = pipe.run_student_pipeline(params, note=combined_text)
                    offline_txt = _format_student_offline(res)
                    ctx = [f"HASIL MODEL TIM (A4 -> A3 -> A1 & A2): {json.dumps(res, ensure_ascii=False)}"] + rag_contexts
                    answer, mode_used = rag.synthesize_answer(display_text, ctx, offline_txt, provider, api_key, model_id)
                    trace = {"intent": "Fitur 1: Profil & Risiko Mahasiswa (A4 -> A3 -> A1 & A2)", "llm_mode": mode_used, **res}
                elif intent == "PIPELINE_GAMBAR" and pil_img is not None:
                    res = pipe.run_image_pipeline(pil_img, user_hint=combined_text)
                    offline_txt = _format_image_offline(res, file_name or "gambar")
                    ctx = [f"HASIL MODEL CITRA TIM (B4 -> B3 -> B1/B2): {json.dumps(res, ensure_ascii=False)}"] + rag_contexts
                    answer, mode_used = rag.synthesize_answer(display_text, ctx, offline_txt, provider, api_key, model_id)
                    trace = {"intent": "Fitur 2: Pindai Gambar & Tulisan (B4 -> B3 -> B1 & B2)", "llm_mode": mode_used, **res}
                elif intent == "PIPELINE_DOKUMEN":
                    res = pipe.run_document_pipeline(combined_text)
                    offline_txt = _format_doc_offline(res)
                    ctx = [f"HASIL MODEL DOKUMEN TIM (C4 & C3 -> C2 -> C1): {json.dumps(res, ensure_ascii=False)}"] + rag_contexts
                    answer, mode_used = rag.synthesize_answer(display_text, ctx, offline_txt, provider, api_key, model_id)
                    trace = {"intent": "Fitur 3: Evaluasi Paper & Review (C4 & C3 -> C2 -> C1)", "llm_mode": mode_used, **res}
                else:
                    offline_txt = _format_offline_rag(hits)
                    answer, mode_used = rag.synthesize_answer(display_text, rag_contexts, offline_txt, provider, api_key, model_id)
                    trace = {"intent": "RAG Knowledge Base (PySpark 12 Slot)", "llm_mode": mode_used, "top_chunks": hits}

                st.markdown(answer)
                with st.expander("Lihat proses model & sumber data RAG"):
                    st.json(trace)

        st.session_state.messages.append({"role": "assistant", "content": answer, "trace": trace})


if __name__ == "__main__":
    main()
