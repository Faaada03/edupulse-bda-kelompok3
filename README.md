---
title: EduPulse AI Kelompok 3
emoji: 🎓
colorFrom: slate
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# EduPulse AI — Kelompok 3 (12 Model + PySpark + Guardrailed RAG)

Aplikasi web terpadu berbasis **Streamlit** dengan antarmuka chat bersih yang menghubungkan 12 model (Anggota 1–4) melalui orkestrator *1× input* dan **Guardrailed Academic RAG**.

## Cara Mengunggah ke GitHub & Deploy Gratis (Disarankan: Hugging Face Spaces 16 GB RAM)
1. Ekstrak `EduPulse_GitHub_Assets.zip` (hasil `Master_BDA_RAG_Builder.ipynb` di Colab) ke dalam folder `EduPulse_App/` ini hingga muncul folder `models/`, `vector_store/`, `data_summary/`, dan `analytics/`.
2. Upload seluruh isi folder `EduPulse_App/` ke repository **GitHub** (pastikan semua file `< 100 MB`; di hasil audit kita file terbesar `70.07 MB` jadi aman).
3. Untuk hosting online gratis yang sanggup menampung 12 model termasuk PyTorch (`B1–B4` + `C1` + `C3`):
   - **Pilihan Terbaik — Hugging Face Spaces (Gratis `16 GB RAM`):** Buat Space baru → pilih SDK **Streamlit** → sambungkan ke repo GitHub Anda (atau `git push` langsung).
   - **Opsional — Menambah Gemini / Groq API Key Gratis:** Di menu *Settings → Secrets* pada Space/Streamlit, tambahkan:
     ```toml
     GEMINI_API_KEY = "isi_api_key_gemini_anda"
     # atau
     GROQ_API_KEY = "isi_api_key_groq_anda"
     ```
     *(Jika belum diisi, aplikasi tetap berjalan otomatis menggunakan mode **Strict Retrieval Offline**.)*

## Jika Ingin Menjalankan Lokal di Laptop (Pakai `uv` Tanpa `venv` Berat CUDA)
```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv run --with-requirements requirements.txt streamlit run app.py
```
