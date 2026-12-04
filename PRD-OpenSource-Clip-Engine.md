# PRD: Open-Source Agent-Driven Clip Engine (Content Rewards)

> **Status:** Draft v1.1 — Disesuaikan dengan spek Ryzen 5000U / Radeon iGPU, input folder Dropbox `/scl/fo/`, dan workflow transkrip-dulu.  
> **Prinsip Utama:** Tanpa Web UI, tanpa database berat. Folder lokal + YAML konfigurasi fleksibel + CLI modular yang dioperasikan AI Agent di latar belakang.

---

## 1. Latar Belakang & Tujuan

Kebutuhan produksi klip Content Rewards menuntut kecepatan tinggi, kepatuhan ketat terhadap brief setiap campaign (durasi, posisi logo, level audio, tanpa watermark CapCut), dan fleksibilitas bahan mentah (podcast ~1 jam dari YouTube, Dropbox, maupun file lokal).

Alih-alih membangun aplikasi web lengkap (frontend React, REST API, SQLite, queue daemon, bot), sistem ini dirancang sebagai **mesin CLI open-source ringan** di mana:
1. **User** cukup melempar teks brief campaign, lalu memberi bahan (**transkrip saja dulu**, link YouTube, link file/folder Dropbox, atau file lokal).
2. **AI Agent (Antigravity)** meng-generate konfigurasi campaign, membaca transkrip + brief, merencanakan potongan, menjalankan pemrosesan video di latar belakang, dan menyerahkan hasil `.mp4` + `meta.txt` siap upload.

### Target Keberhasilan (Success Metrics)
- **Zero-UI Friction:** User berinteraksi cukup lewat chat + folder `output/`.
- **Transcript-First & Partial Pull:** Untuk podcast 1 jam, user tidak perlu download/transkrip video penuh secara sia-sia sebelum momen dipilih.
- **Hardware-Friendly (Ryzen 5000U + Radeon iGPU):** Transkrip & encode tidak membuat laptop overheat/lemot.
- **Brief Compliance:** Output terverifikasi otomatis (`ffprobe` + aturan brief) sebelum dinyatakan selesai.

---

## 2. Alur Kerja (Agent-Driven Background Pipeline)

```mermaid
flowchart LR
    U["User (Chat / File)"] -->|"1. Kasih link YT, Dropbox, atau file + pilih campaign"| A["AI Agent (Antigravity)"]
    A -->|"2. Jalankan CLI ingest & transcribe (background)"| W["work/<source_id>/"]
    W -->|"transcript.json + source.mp4"| A
    A -->|"3. Pilih momen 20-90s, tulis Hook & Caption sesuai YAML"| P["plan.json"]
    P -->|"4. Jalankan CLI render & qc (background)"| F["FFmpeg + ASS + YuNet"]
    F -->|"5. Output terverifikasi"| O["output/<campaign>/<tanggal>/"]
    O -->|"6. Lapor path file + hasil QC ke User"| U
```

### Pembagian Tugas Manusia vs AI Agent

| Tahap | Tugas User | Tugas Mesin / AI Agent (Background) |
| :--- | :--- | :--- |
| **Setup Campaign (Sekali)** | Paste teks brief atau kirim file logo/font. | Buat `campaigns/<nama>.yaml` dan simpan aset ke `assets/`. |
| **Input Bahan** | Kirim link YouTube / link Dropbox / taruh video di `inbox/`. | Unduh/ambil video, ekstrak audio, jalankan `faster-whisper` → `transcript.json`. |
| **Seleksi & Hook** | Opsional: minta topik/intent tertentu. | Baca `transcript.json` + aturan YAML, pilih N momen terbaik, tulis `hook_text`, caption, dan hashtag → `plan.json`. |
| **Editing & Render** | Tidak perlu menunggu di layar. | Jump-cut jeda diam/filler, crop/framing 9:16, burn caption `.ass` + hook atas, mix audio, tempel logo, verifikasi `ffprobe`. |
| **Review & Upload** | Preview cepat hasil di `output/` lalu upload ke TikTok/Reels/Shorts. | Menyediakan `.mp4` + `meta.txt` (caption & hashtag siap salin). |

---

## 3. Spesifikasi Fitur Inti

### 3.1 Multi-Source Ingest & Strategi "Transcript-First" (YouTube, Dropbox, Lokal)
Satu modul `ingest` menormalisasi input sesuai alur paling hemat bandwidth untuk podcast berdurasi ~1 jam:

1. **Alur Transcript-First (Paling Disarankan untuk Podcast 1 Jam)**
   - **Jika transkrip sudah ada** (file `.srt`, `.vtt`, `.txt`, atau hasil copy transkrip yang diberikan user): Agent **langsung membaca transkrip** dan memilih momen terbaik tanpa perlu menyentuh file video 1 jam terlebih dahulu.
   - **Saat tahap render:** Barulah sistem membutuhkan akses ke video sumber — dan cukup **menarik segmen/rentang waktu terpilih** (misal 60 detik per klip) bila sumbernya mendukung HTTP Range (`yt-dlp` atau direct link file Dropbox `/scl/fi/...?dl=1`), atau memotong dari file lokal bila user mengunduh episodenya secara manual.
2. **Dropbox (Shared Link Folder `/scl/fo/` vs File `/scl/fi/`)**
   - **Realitas Teknis Link Folder (`/scl/fo/...?dl=0`):** Mengubah `dl=0` → `dl=1` pada link **folder** memaksa Dropbox mengompres seluruh isi folder menjadi satu file `.zip` besar (sering gagal jika ukuran folder melebihi limit ZIP Dropbox atau koneksi terputus, dan tidak bisa di-seek per timestamp oleh FFmpeg).
   - **Solusi Praktis untuk Folder `/scl/fo/...`:**
     - *Cara A (Paling Stabil):* Buka folder Dropbox di browser, pilih 1 episode yang mau di-clip, lalu copy **link file spesifiknya (`/scl/fi/...`)** atau download 1 episode tersebut ke `inbox/` (atau jika di folder Dropbox sudah ada file transkrip, berikan transkripnya dulu ke Agent).
     - *Cara B (Direct File Streaming):* Untuk link file `/scl/fi/...` (pertahankan parameter `rlkey` & `st`, ubah `dl=0` → `dl=1`), CLI menguji apakah server mendukung **HTTP Range Request**. Jika ya, FFmpeg dapat menarik hanya potongan klip (`-ss <start> -to <end> -i <url>`) tanpa download full 1 jam; jika tidak, fallback ke download file penuh via `httpx` streaming.
   - **Validasi Trust Boundary:** Sebelum proses, wajib cek *Content-Type* & `ffprobe` (mencegah halaman HTML login/limit bandwidth Dropbox dianggap sebagai file video).
3. **YouTube (`yt-dlp`)**
   - Ambil subtitle/caption lebih dulu jika tersedia (instan, nol download video). Jika tidak ada caption, unduh **audio-only** (`m4a`, ~30–60 MB untuk 1 jam) untuk ditranskrip, lalu unduh video high-res **hanya pada rentang timestamp klip terpilih**.
   - Mendukung `cookies.txt` (format Netscape) jika terkena bot-check YouTube.
4. **File Lokal (`inbox/`) & File Besar (800 MB – 2 GB+)**
   - Membaca langsung path lokal tanpa duplikasi file. Untuk memotong klip, FFmpeg memakai **input fast-seek (`-ss` sebelum `-i`)** sehingga tidak men-decode ulang video 1 jam dari awal dan pemakaian RAM tetap kecil.
   - Jika user hanya menempel transkrip teks berantakan dari chat untuk *screening* awal, Agent bisa menentukan topik menarik terlebih dahulu sebelum video diproses penuh dengan Groq Whisper.

### 3.2 Transkripsi (Optimasi CPU Ryzen 5000U) & Seleksi Agent
- **Strategi Transkripsi Two-Pass (Hemat CPU & Waktu untuk Podcast 1 Jam):**
  1. **Pass 1 (Pencarian Momen — 1 Jam Penuh):**
     - *Prioritas Online (Cepat):* **Groq Whisper API** (`whisper-large-v3-turbo` / chunking audio via FFmpeg bila >25 MB) → transkrip 1 jam selesai dalam hitungan detik tanpa membebani CPU laptop.
     - *Prioritas Offline (Lokal):* `faster-whisper` model `small` atau `base` (`compute_type="int8"`, `cpu_threads` sesuai core Ryzen 5000U) untuk menghasilkan `transcript.json` tingkat kalimat.
  2. **Pass 2 (Word-Level Presisi — Hanya 20–90 Detik per Klip Terpilih):**
     - Menjalankan `faster-whisper` (`small`/`medium` `int8`) atau Groq `word_timestamps` **hanya pada potongan audio 60 detik** yang sudah dipilih. Hasilnya sangat akurat untuk jump-cut filler dan caption karaoke tanpa menyiksa laptop.
- **Seleksi Momen (100% Antigravity-Native):**
  - Antigravity membaca langsung `transcript.json` + aturan campaign YAML aktif (atau teks brief yang dipaste di chat), memilih N momen terbaik, menulis `hook_text` (*highlight*), caption, dan hashtag → `plan.json`. **Nol biaya API LLM seleksi tambahan.**

### 3.3 Mesin Editing Video (Open-Source Pipeline)
Semua operasi editing dikendalikan lewat `plan.json` + profil YAML:

1. **Pacing Cepat (Jump-Cut)**
   - **Hapus jeda diam:** FFmpeg `silencedetect` (threshold default `-35 dB`, durasi diam min `0.45s`, padding aman `0.08s`) dengan perlindungan interval kata agar ujung ucapan tidak terpotong.
   - **Hapus filler words:** Mencocokkan token `WordTranscript` terhadap daftar filler (`um`, `uh`, `er`, `eh`, `hmm`, dll.) untuk ikut dipotong.
   - **Guardrail & Remapping:** Membatalkan jump-cut jika terlalu agresif (sisa durasi < 25% durasi awal), serta melakukan remap otomatis ke timestamp caption `.ass` dan keyframe tracking.
   - **Buffer Durasi:** Saat memilih momen di `plan.json`, sistem memberi catatan estimasi penyusutan durasi (~10–15%) agar hasil akhir setelah jump-cut tidak jatuh di bawah `durasi_min` brief.
2. **Framing Vertikal 9:16 (`1080x1920`)**
   - `crop916` + `face_follow`: Pelacakan wajah pembicara dominan dengan `YuNet ONNX` + EMA smoothing & scene-cut reset (lebih ringan dan stabil di Windows dibanding MediaPipe).
   - `fitblur`: Video wide-shot (misal podcast 3–4 pembicara) ditampilkan utuh di tengah dengan latar belakang blur.
   - `split`: Tata letak atas–bawah untuk screen/gameplay + facecam.
3. **Caption & Text Hook Atas (`libass` / `.ass`)**
   - **Auto-Caption Bawah:** Maksimal 2 baris per chunk, huruf besar opsional, outline tebal, posisi di safe-area bawah agar tidak tertindih UI TikTok/Reels/Shorts.
   - **Text Hook Atas (`HookText`):** Tampil di safe-area atas (durasi penuh atau N detik pertama), mendukung penanda `*kata kunci*` atau highlight angka/nominal otomatis dengan warna kontras berbeda.
   - **Variasi ATM:** Mendukung rotasi font (`.ttf`/`.otf` di `assets/fonts/`) dan palet warna per campaign/klip.
4. **Audio Finishing**
   - **Mode Normal / Ambience:** Normalisasi `loudnorm` 2-pass ke `-14 LUFS`, opsional campur musik latar (`assets/music/`) pada volume `0.05–0.08` dengan *sidechain ducking* otomatis saat pembicara bersuara.
   - **Mode Campaign Musik (Audio Asli 1%):** Volume audio asli diset `0.01`, **`loudnorm` wajib di-bypass** agar audio 1% tidak dikembalikan ke `-14 LUFS`, opsional menggabungkan audio track resmi campaign jika disediakan.
5. **Logo Resmi, Encoder Terbaik (Ryzen 5000U + Radeon), & Anti-Watermark**
   - Tempel file PNG dari `assets/logos/` pada koordinat sudut brief (`top_right`, `top_left`, `bottom_right`, `bottom_left`, `center`) dengan skala & opasitas konsisten.
   - **Pilihan Encoder Default (`libx264` + opsi `h264_amf` fallback):** Untuk durasi klip pendek (30–90 detik), **`libx264` (`-preset veryfast -crf 20`)** adalah pilihan terbaik karena kualitas ketajaman teks/wajah paling konsisten, bitrate lebih hemat untuk upload TikTok/Reels, dan waktu render di Ryzen 5000U hanya ~15–45 detik per klip. **`h264_amf`** (Radeon iGPU) disediakan sebagai opsi mode cepat (`fast_gpu: true`) dengan auto-fallback ke `libx264` bila driver AMF gagal.
   - Encode paksa CFR (`-fps_mode cfr`) untuk mencegah masalah audio desync dari video sumber HP/Dropbox yang VFR.

### 3.4 Automated QC & Output Packaging
Setiap klip yang selesai dirender melewati pemeriksaan otomatis sebelum masuk `output/`:
- Cek `ffprobe`: file > 10 KB, stream video+audio ada, decode playable, resolusi `1080x1920`, rasio `9:16`, FPS sesuai target (`30` atau `60`).
- Cek aturan brief: durasi aktual berada dalam `[durasi_min, durasi_max]`, serta pengecekan `kata_terlarang` di transkrip.
- Output per klip di `output/<campaign>/<YYYY-MM-DD>/<clip_slug>/`:
  - `<clip_slug>.mp4`
  - `meta.txt` (judul, teks hook, caption, hashtag wajib, mention wajib, ringkasan status QC).

---

## 4. Struktur Workspace & Brief Fleksibel (`YAML` + Override Chat)

Agar fleksibel menghadapi aturan brief yang berubah-ubah di setiap campaign tanpa harus mengisi form UI:
- User **cukup paste teks brief campaign ke chat Antigravity** → Antigravity langsung men-generate file `campaigns/<nama_campaign>.yaml` baru atau menambahkan `--override` sekali jalan untuk klip tertentu.
- Tersedia `campaigns/_default.yaml` sebagai baseline aman jika ada parameter brief yang tidak disebutkan.

```text
clip-engine/
├── campaigns/                  # Auto-dibuat Antigravity dari brief yang kamu paste
│   ├── _default.yaml
│   └── firstpress.yaml
├── assets/
│   ├── fonts/                  # Anton.ttf, Montserrat-ExtraBold.ttf, Impact.ttf
│   ├── logos/                  # logo_campaign_a.png
│   └── music/                  # soft_ambience_01.mp3
├── inbox/                      # Drop file video lokal atau file transkrip .srt/.txt
├── work/                       # Cache per sumber (audio, transcript.json, plan.json)
├── output/                     # Hasil final siap upload
│   └── <campaign>/<YYYY-MM-DD>/
│       └── clip_01_judul_singkat/
│           ├── clip_01.mp4
│           └── meta.txt
├── engine/                     # Modul Python murni
│   ├── ingest.py               # YouTube (yt-dlp), Dropbox (/scl/fi/ range & /scl/fo/ info), Lokal
│   ├── transcribe.py           # Two-pass: Groq API / faster-whisper int8
│   ├── pacing.py               # FFmpeg silencedetect + filler removal + remap
│   ├── framing.py              # YuNet crop916 / fitblur / split
│   ├── subtitle_ass.py         # Karaoke caption + Top Hook Text highlight
│   ├── render.py               # FFmpeg filtergraph + 1% audio mode + libx264/h264_amf
│   └── qc.py                   # ffprobe + rule verification + meta.txt
└── cli.py                      # Entry point CLI tunggal untuk Agent
```

### Contoh Skema `campaigns/<nama>.yaml`

```yaml
name: podcast_bisnis_en
language: en
duration:
  min_sec: 25
  max_sec: 75
video:
  resolution: "1080x1920"
  fps: 30
  layout: crop916          # crop916 | fitblur | split
  face_follow: true
  encoder: libx264         # libx264 (default kualitas terbaik Ryzen 5000U) | h264_amf (Radeon iGPU cepat + fallback)
  crf: 20
  preset: veryfast
pacing:
  remove_silence: true
  remove_fillers: true
  min_silence_sec: 0.45
hook_text:
  enabled: true
  font: Montserrat-ExtraBold
  size: 64
  primary_color: "#FFFFFF"
  highlight_color: "#FF2D2D"
  duration_sec: 0          # 0 = sepanjang klip
caption:
  enabled: true
  font: Anton
  size: 72
  primary_color: "#FFFFFF"
  highlight_color: "#FFE600"
  max_lines: 2
  safe_bottom_pct: 0.18
audio:
  mode: normal             # normal | music_1pct
  original_volume: 1.0     # 0.01 untuk music_1pct
  bgm_path: assets/music/soft_ambience.mp3
  bgm_volume: 0.06
  ducking: true
watermark:
  enabled: true
  path: assets/logos/brand.png
  position: top_right      # top_right | top_left | bottom_right | bottom_left
  scale: 0.16
  opacity: 0.85
compliance:
  required_hashtags: ["#podcast", "#business"]
  required_mentions: ["@brand"]
  banned_words: []
```

---

## 5. Antarmuka CLI untuk Eksekusi Background oleh Agent

Cukup 4 sub-command inti di `cli.py`:
1. `python cli.py ingest "<url_yt_atau_dropbox_atau_path>" [--audio-only] [--cookies cookies.txt]` → Mendaftarkan sumber (atau download audio saja / cek Range support) dan mencetak JSON `{source_id, mode, duration, fps, resolution}`.
2. `python cli.py transcribe <source_id> [--lang en|id] [--backend auto|groq|local] [--model small]` → Menjalankan transkrip Pass 1 (atau langsung impor file `.srt`/`.vtt`/`.txt` milik user ke `transcript.json`).
3. `python cli.py render --source <source_id> --campaign <camp.yaml> --plan <plan.json>` → Menarik segmen video yang dibutuhkan saja (jika remote), transkrip word-level Pass 2, jump-cut, framing, ASS burn, audio mix, logo overlay, dan QC di background; mencetak JSON status & path output.
4. `python cli.py inspect-brief` / override flags `--override key=val` → Menerapkan aturan campaign fleksibel langsung dari parameter CLI tanpa mengubah file YAML baseline.

> **Catatan Modularitas:** Modul `pacing_service.py`, `ass_service.py`, `layout_service.py`, dan logika filtergraph FFmpeg/QC yang sudah teruji di repo `clip-pilot` dapat dijadikan referensi langsung (di-copy/disederhanakan tanpa ketergantungan FastAPI dan SQLite).

---

## 6. Batasan & Yang Sengaja Tidak Dibangun (Non-Goals)

- **Tidak ada Web UI, React, REST server, atau database SQLite.** State cukup file JSON di `work/` dan konfigurasi YAML di `campaigns/`.
- **Tidak ada Bot Telegram/Discord atau sistem manajemen payout/kanban.**
- **Tidak ada Remotion / Headless Chrome di v1** (FFmpeg + `.ass` sudah mencukupi kebutuhan visual Content Rewards dan jauh lebih cepat).
- **Tidak ada auto-upload ke platform sosial media** untuk menghindari risiko blokir/CAPTCHA akun kreator.

---

## 7. Risiko Teknis & Mitigasi

| Risiko | Dampak | Mitigasi |
| :--- | :--- | :--- |
| **Dropbox Link Folder (`/scl/fo/`) Limit** | Mengunduh folder podcast 1 jam sekaligus via `?dl=1` (ZIP) rawan gagal karena ukuran multi-GB dan tidak bisa di-seek per segmen. | Gunakan **Transcript-First**; ambil link file spesifik (`/scl/fi/...?dl=1`) untuk range download segmen terpilih, atau unduh 1 episode ke `inbox/`. |
| **Video VFR (Variable Frame Rate)** | Audio dan subtitle meleset di klip hasil potongan Dropbox/HP. | Paksa normalisasi CFR (`-fps_mode cfr -r <fps>`) di tahap encode. |
| **Durasi Klip Meleset Pasca Jump-Cut** | Klip awal 26 detik menyusut jadi 21 detik setelah jeda dipotong dan gagal syarat brief min 25 detik. | Beri margin durasi ekstra (+15–20%) saat memilih segmen di `plan.json` dan cek ulang durasi final di `qc.py`. |
| **Beban CPU/RAM Ryzen 5000U (Podcast 1 Jam)** | `faster-whisper large-v3` lokal akan sangat lambat dan menyita RAM pada audio 1 jam. | Gunakan **Two-Pass Transcription**: Groq Whisper API (atau `small`/`base` `int8` lokal) untuk 1 jam, lalu word-level `small`/`medium` `int8` hanya pada klip 60 detik; render pakai `libx264 veryfast` (atau `h264_amf` fallback). |
