# Tahap 7: antarmuka aplikasi FrameFit. Jalankan dengan:  streamlit run app.py
# Tema: putih & coklat, tanpa sidebar. Pengaturan tema dasar ada di .streamlit/config.toml.
import hashlib
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

import evaluasi_kecocokan as ev
import katalog_bingkai as kb
import virtual_tryon as vt
from fitur_wajah import extract_features
from klasifikasi_wajah import load_model, predict_shape

try:  # kamera langsung (opsional): pip install streamlit-webrtc
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    from kamera_langsung import TryOnProcessor

    ADA_WEBRTC = True
except Exception:
    ADA_WEBRTC = False

# =====================================================================
# Konfigurasi
# =====================================================================
KATALOG = os.environ.get("KATALOG", "katalog/catalog_frames.json")
MODEL = os.environ.get("MODEL", "model_bentuk_wajah.joblib")
MAKS_SISI = 1280
KAMERA_LEBAR, KAMERA_TINGGI = 640, 480  # resolusi kamera langsung; kecil = lebih lancar
KOLOM_GRID = 6

# warna hasil: tetap semantik (hijau/kuning/merah) tetapi dibuat hangat agar serasi dengan tema coklat
WARNA = {"Sangat Cocok": "#4F8A5B", "Cukup Cocok": "#C48A2C", "Kurang Cocok": "#B5483A"}
WARNA_STATUS = {"baik": "#4F8A5B", "sedang": "#C48A2C", "buruk": "#B5483A"}
IKON = {"baik": "✓", "sedang": "!", "buruk": "✕"}
GAYA = {
    "square": "Kotak",
    "round": "Bulat",
    "aviator": "Aviator",
    "cat-eye": "Cat-eye",
    "rectangular": "Persegi panjang",
    "wayfarer": "Wayfarer",
}


def pastikan_tema():
    """Buat .streamlit/config.toml (tema terang coklat) bila belum ada; berlaku setelah Streamlit dijalankan ulang."""
    cfg = Path(".streamlit") / "config.toml"
    if cfg.exists():
        return
    try:
        cfg.parent.mkdir(exist_ok=True)
        cfg.write_text(
            '[theme]\nbase = "light"\nprimaryColor = "#6F4E37"\nbackgroundColor = "#FFFFFF"\n'
            'secondaryBackgroundColor = "#F7F1EA"\ntextColor = "#3E2C21"\n',
            encoding="utf-8",
        )
    except OSError:
        pass


pastikan_tema()

st.set_page_config(
    page_title="FrameFit · Virtual Try-On",
    page_icon="🕶️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# Tampilan (CSS)
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root{
  color-scheme:light;
  --coklat:#6F4E37; --coklat-tua:#3E2C21; --coklat-muda:#A67B5B; --karamel:#C9A27E;
  --pasir:#EADFD2; --krem:#F7F1EA; --putih:#FFFFFF; --redup:#8A7767;
  --bayang:0 1px 2px rgba(62,44,33,.05),0 8px 24px -8px rgba(62,44,33,.12);
}

html, body, .stApp, button, input, textarea, select{font-family:'Plus Jakarta Sans',sans-serif}
.stApp{background:linear-gradient(180deg,#FFFFFF 0%,#FCFAF7 50%,#F7F1EA 100%);color:var(--coklat-tua)}

/* tanpa sidebar, tanpa toolbar bawaan */
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]{display:none!important}
header[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer{display:none!important}
.block-container{padding-top:1.2rem;padding-bottom:3rem;max-width:1240px}
h1,h2,h3,h4{color:var(--coklat-tua)}
h3{font-weight:700;letter-spacing:-.01em}

/* ---------- navbar ---------- */
.nav{display:flex;align-items:center;justify-content:space-between;padding:.7rem 1.1rem;margin-bottom:1.3rem;border-radius:18px;
  background:rgba(255,255,255,.9);border:1px solid var(--pasir);box-shadow:var(--bayang)}
.nav .logo{display:flex;align-items:center;gap:.65rem;font-weight:800;font-size:1.15rem;letter-spacing:-.01em;color:var(--coklat-tua)}
.nav .logo span{display:grid;place-items:center;width:2.15rem;height:2.15rem;border-radius:11px;background:var(--coklat);font-size:1.05rem}
.nav .menu{display:flex;gap:.5rem;align-items:center}
.nav .menu b{font-weight:600;font-size:.82rem;color:var(--redup);padding:.3rem .8rem;border-radius:99px}
.nav .menu b.aktif{background:var(--krem);color:var(--coklat);border:1px solid var(--pasir)}

/* ---------- judul halaman (keadaan awal) ---------- */
.judul-halaman{text-align:center;padding:1.4rem 0 1.6rem}
.judul-halaman h1{font-family:'Fraunces',Georgia,serif;font-size:2.7rem;line-height:1.15;font-weight:700;margin:0 auto .7rem;letter-spacing:-.02em;max-width:720px}
.judul-halaman h1 em{font-style:italic;color:var(--coklat-muda)}
.judul-halaman p{color:var(--redup);margin:0 auto;font-size:1.02rem;max-width:560px;line-height:1.6}

/* ---------- kepala kartu ---------- */
.kepala{display:flex;align-items:center;gap:.7rem;margin:.1rem 0 .7rem}
.kepala .no{display:grid;place-items:center;flex:none;width:1.7rem;height:1.7rem;border-radius:50%;background:var(--coklat);color:#fff;font-weight:700;font-size:.8rem}
.kepala b{display:block;font-size:1rem;color:var(--coklat-tua);line-height:1.2}
.kepala small{display:block;font-size:.8rem;color:var(--redup)}

/* ---------- kartu ---------- */
.card{background:var(--putih);border:1px solid var(--pasir);border-radius:18px;padding:1.1rem 1.3rem;margin:.6rem 0;box-shadow:var(--bayang)}
.card h4{margin:0 0 .6rem;font-size:.98rem;font-weight:700;color:var(--coklat-tua)}
.muted{color:var(--redup);font-size:.85rem;margin:.2rem 0 0;line-height:1.5}
.langkah{display:grid;place-items:center;width:2.6rem;height:2.6rem;border-radius:14px;background:var(--krem);border:1px solid var(--pasir);font-size:1.3rem;margin-bottom:.8rem}
.langkah-no{font-size:.72rem;font-weight:800;letter-spacing:.12em;color:var(--coklat-muda);text-transform:uppercase;margin-bottom:.2rem}

div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:18px;border-color:var(--pasir)!important;background:var(--putih)}
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stVerticalBlockBorderWrapper"]{background:transparent}

/* ---------- hasil evaluasi ---------- */
.hasil{display:flex;gap:1.3rem;align-items:center}
.hasil h3{margin:.55rem 0 0;font-size:1.15rem}
.ring{width:104px;height:104px;border-radius:50%;flex:none;display:grid;place-items:center;background:conic-gradient(var(--c) calc(var(--p)*1%),var(--pasir) 0)}
.ring span{width:80px;height:80px;border-radius:50%;background:var(--putih);display:grid;place-items:center;font-size:1.75rem;font-weight:800;color:var(--coklat-tua);box-shadow:inset 0 0 0 1px var(--pasir)}
.badge{display:inline-block;padding:.22rem .8rem;border-radius:99px;font-size:.76rem;font-weight:700;color:var(--c);border:1px solid var(--c);background:color-mix(in srgb,var(--c) 9%,white)}
.row{display:flex;justify-content:space-between;font-size:.86rem;color:var(--coklat-tua);font-weight:500}
.row span:last-child{font-weight:700;color:var(--coklat)}
.bar{height:8px;border-radius:9px;background:var(--pasir);overflow:hidden;margin:.28rem 0 .75rem}
.bar i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,var(--karamel),var(--coklat))}
.alasan{display:flex;gap:.7rem;font-size:.88rem;margin:.55rem 0;color:var(--coklat-tua);line-height:1.5}
.alasan b{flex:none;width:1.4rem;height:1.4rem;border-radius:50%;display:grid;place-items:center;font-size:.72rem;color:#fff}

/* ---------- komponen Streamlit ---------- */
div[data-testid="stImage"] img{border-radius:16px}
.stButton>button, .stDownloadButton>button{border-radius:12px;font-weight:600;border:1px solid var(--pasir);background:var(--putih);color:var(--coklat-tua);transition:all .15s ease}
.stButton>button:hover, .stDownloadButton>button:hover{border-color:var(--coklat-muda);color:var(--coklat);background:var(--krem)}
.stButton>button[kind="primary"], .stButton>button[data-testid="stBaseButton-primary"]{background:var(--coklat);border-color:var(--coklat);color:#fff}
.stButton>button[kind="primary"]:hover, .stButton>button[data-testid="stBaseButton-primary"]:hover{background:var(--coklat-tua);border-color:var(--coklat-tua);color:#fff}
.stDownloadButton>button{background:var(--coklat);border-color:var(--coklat);color:#fff}
.stDownloadButton>button:hover{background:var(--coklat-tua);border-color:var(--coklat-tua);color:#fff}

button[data-baseweb="tab"]{font-weight:600;color:var(--redup)}
button[data-baseweb="tab"][aria-selected="true"]{color:var(--coklat)}
div[data-baseweb="tab-highlight"]{background-color:var(--coklat)}
div[data-baseweb="tab-border"]{background-color:var(--pasir)}

div[data-testid="stMetric"]{background:var(--krem);border:1px solid var(--pasir);border-radius:14px;padding:.7rem .9rem}
div[data-testid="stMetricLabel"] p{color:var(--redup);font-size:.8rem}
div[data-testid="stMetricValue"]{color:var(--coklat-tua);font-weight:800}
div[data-testid="stAlert"]{border-radius:14px}
div[data-testid="stSlider"] [role="slider"]{background:var(--coklat)}

/* pilihan radio tampil sebagai "pil" */
[data-testid="stRadio"] [role="radiogroup"]{gap:.4rem;flex-wrap:wrap}
[data-testid="stRadio"] label[data-baseweb="radio"]{padding:.32rem .95rem;margin:0;border:1px solid var(--pasir);border-radius:99px;background:var(--putih);transition:all .15s ease}
[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-of-type{display:none!important}
[data-testid="stRadio"] label[data-baseweb="radio"]:hover{border-color:var(--coklat-muda);background:var(--krem)}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked){background:var(--coklat);border-color:var(--coklat)}
[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) *{color:#fff!important}

.judul-seksi{display:flex;align-items:baseline;gap:.7rem;margin:1.8rem 0 .6rem}
.judul-seksi h3{margin:0;font-family:'Fraunces',Georgia,serif;font-size:1.5rem}
.judul-seksi span{color:var(--redup);font-size:.88rem}
.jejak{color:var(--redup);font-size:.78rem;text-align:center;margin-top:2.2rem}

/* ---------- paksa mode terang (tetap terbaca walau Streamlit/browser di mode gelap) ---------- */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"]{color:var(--coklat-tua)}
:where([data-testid="stMarkdownContainer"]) p, :where([data-testid="stMarkdownContainer"]) li{color:var(--coklat-tua)}
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *{color:var(--coklat-tua)!important}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *{color:var(--redup)!important}
[data-testid="stRadio"] label, [data-testid="stRadio"] label *{color:var(--coklat-tua)}
[data-testid="stCheckbox"] label, [data-testid="stCheckbox"] label *{color:var(--coklat-tua)!important}
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"], [data-testid="stSlider"] [data-testid="stSliderThumbValue"]{color:var(--coklat)!important}

[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="input"] > div, [data-baseweb="base-input"]{background-color:#fff!important;border-color:var(--pasir)!important;color:var(--coklat-tua)!important}
[data-baseweb="select"] *, [data-baseweb="input"] input, textarea{color:var(--coklat-tua)!important;-webkit-text-fill-color:var(--coklat-tua)!important}
[data-baseweb="popover"] ul, [data-baseweb="menu"]{background:#fff!important}
[data-baseweb="popover"] li, [data-baseweb="popover"] li *{color:var(--coklat-tua)!important}
[data-baseweb="popover"] li:hover{background:var(--krem)!important}
[data-testid="stFileUploaderDropzone"]{background:var(--krem)!important;border:1.5px dashed var(--karamel)!important;border-radius:14px}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] div{color:var(--coklat-tua)!important}
[data-testid="stFileUploaderDropzone"] button{background:#fff!important;color:var(--coklat)!important;border:1px solid var(--karamel)!important;border-radius:10px}
[data-testid="stFileUploaderFile"] *{color:var(--coklat-tua)!important}

.stButton>button p, .stDownloadButton>button p{color:inherit!important}
.stButton>button[kind="primary"] p, .stButton>button[data-testid="stBaseButton-primary"] p, .stDownloadButton>button p{color:#fff!important}
.stButton>button:disabled{background:var(--pasir)!important;border-color:var(--pasir)!important;color:var(--redup)!important;opacity:1}
.stButton>button:disabled p{color:var(--redup)!important}
[data-testid="stAlert"] *{color:var(--coklat-tua)!important}

/* kotak input, checkbox, chip berkas, expander: paksa terang */
[data-testid="stSelectbox"] [data-baseweb="select"] div, [data-testid="stTextInput"] [data-baseweb="input"] div, [data-testid="stTextInput"] input{background-color:#fff!important}
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stTextInput"] [data-baseweb="input"]{border:1px solid var(--pasir)!important;border-radius:10px!important}
label[data-baseweb="checkbox"] > span:first-of-type{background-color:#fff!important;border:2px solid var(--karamel)!important;border-radius:5px}
label[data-baseweb="checkbox"]:has(input:checked) > span:first-of-type{background-color:var(--coklat)!important;border-color:var(--coklat)!important}
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] > div, [data-testid="stFileChip"]{background:#fff!important;border-radius:10px}
[data-testid="stExpander"]{background:#fff;border:1px solid var(--pasir)!important;border-radius:18px;box-shadow:var(--bayang)}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{color:var(--coklat-tua)!important;font-weight:700}
.judul-halaman h1, .judul-halaman h1 *{color:var(--coklat-tua)!important}
.judul-halaman h1 em{color:var(--coklat-muda)!important}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =====================================================================
# Komponen HTML kecil
# =====================================================================
def html(isi):
    st.markdown(isi, unsafe_allow_html=True)


def kartu(isi, kelas=""):
    html(f'<div class="card {kelas}">{isi}</div>')


def kepala_kartu(no, judul, ket=""):
    html(
        f'<div class="kepala"><div class="no">{no}</div><div><b>{judul}</b>'
        f"<small>{ket}</small></div></div>"
    )


def judul_seksi(judul, keterangan=""):
    html(f'<div class="judul-seksi"><h3>{judul}</h3><span>{keterangan}</span></div>')


def bar(label, nilai, teks=None):
    return (
        f'<div class="row"><span>{label}</span><span>{teks or format(nilai, ".0%")}</span></div>'
        f'<div class="bar"><i style="width:{max(0, min(1, nilai)) * 100:.0f}%"></i></div>'
    )


html(
    '<div class="nav"><div class="logo"><span>🕶️</span>FrameFit</div>'
    '<div class="menu"><b class="aktif">Virtual Try-On</b><b>Evaluasi Kecocokan</b></div></div>'
)
slot_judul = st.container()  # diisi hanya saat belum ada foto


# =====================================================================
# Sumber daya (model, detektor, katalog)
# =====================================================================
@st.cache_resource(show_spinner="Memuat model dan katalog…")
def muat():
    return vt.load_catalog(KATALOG), vt.FaceDetector(), load_model(MODEL)


try:
    katalog_dasar, detector, bundle = muat()
except Exception as e:
    st.error(f"Gagal memuat sumber daya: {e}")
    st.info(
        "Pastikan folder `katalog/`, `model_bentuk_wajah.joblib`, `fitur_wajah.py`, `klasifikasi_wajah.py` "
        "dan `virtual_tryon.py` ada di folder yang sama dengan app.py."
    )
    st.stop()
katalog = katalog_dasar  # diganti di bawah bila ada bingkai unggahan
bingkai = katalog["bingkai"]
DIR_UNGGAH = Path(katalog_dasar["folder"]) / "unggahan"


@st.cache_resource(show_spinner=False)
def rgba_bingkai(fid):
    return vt.load_frame(katalog, fid)


@st.cache_data(show_spinner=False)
def thumb(fid, lebar=260):
    """Thumbnail bingkai di atas latar krem hangat."""
    rgba = rgba_bingkai(fid)
    s = lebar / rgba.shape[1]
    r = cv2.resize(rgba, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    a = r[:, :, 3:4] / 255
    return np.clip(
        r[:, :, 2::-1] * a + np.array([247, 241, 234]) * (1 - a), 0, 255
    ).astype(np.uint8)


def pilih(fid):
    st.session_state.fid = fid


# =====================================================================
# Bingkai dari e-commerce (unggahan)
# =====================================================================
FLAG_TEKS = {
    "latar_ramai": "Latar foto ramai (foto model/lifestyle) sehingga bingkai sulit dipisahkan. "
    "Pakai foto produk berlatar polos, atau centang opsi latar ramai.",
    "bingkai_tidak_terdeteksi": "Bingkai tidak terdeteksi. Biasanya bingkai atau lensanya terlalu pucat terhadap latar.",
    "file_rusak": "File gambar tidak bisa dibaca.",
    "kurang_simetris": "Foto tampaknya tidak tampak depan (miring); hasil pemasangan bisa ikut miring.",
    "rasio_aspek_tidak_lazim": "Rasio lebar/tinggi tidak lazim: mungkin bukan tampak depan atau bingkai terpotong.",
    "menyentuh_tepi_gambar": "Bingkai menyentuh tepi gambar (terpotong). Pakai foto yang menampilkan bingkai utuh.",
    "resolusi_rendah": "Resolusi bingkai rendah; hasil bisa buram.",
    "terlalu_tipis_atau_pucat": "Bingkai sangat tipis/pucat; hasil pemotongan mungkin kurang utuh.",
}


@st.cache_data(show_spinner="Memotong bingkai dari fotonya…", max_entries=20)
def potong_bingkai(data, coba_latar_ramai):
    """Foto produk -> PNG transparan, memakai pipeline Tahap 4 (segment_frame)."""
    kb.GRABCUT_FALLBACK = bool(coba_latar_ramai)
    fd, tmp = tempfile.mkstemp(suffix=".img")
    os.close(fd)
    try:
        Path(tmp).write_bytes(data)
        gambar, alpha = kb.load_image(tmp)
    finally:
        os.unlink(tmp)
    if gambar is None:
        return None, {"flags": ["file_rusak"]}
    return kb.segment_frame(gambar, alpha)


def on_checker(rgba, size=14):
    """Pratinjau PNG transparan di atas kotak-kotak netral."""
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    bg = (
        np.where(((yy // size + xx // size) % 2)[:, :, None] == 0, 242, 226)
        .astype(np.float32)
        .repeat(3, axis=2)
    )
    a = rgba[:, :, 3:4].astype(np.float32) / 255
    return np.clip(rgba[:, :, :3][:, :, ::-1] * a + bg * (1 - a), 0, 255).astype(
        np.uint8
    )


def tampilkan_peringatan(flags):
    for f in flags:
        if f in FLAG_TEKS:
            st.warning(FLAG_TEKS[f])


def buat_bingkai_unggahan(
    data_kaca, nama_berkas, rgba_kaca, info_kaca, gaya_kaca, nama_kaca
):
    """Simpan PNG hasil potong dan susun entri katalog untuk sesi ini."""
    fid_up = "unggahan-" + hashlib.md5(data_kaca).hexdigest()[:8]
    DIR_UNGGAH.mkdir(parents=True, exist_ok=True)
    if not (DIR_UNGGAH / f"{fid_up}.png").exists():
        cv2.imencode(".png", rgba_kaca)[1].tofile(str(DIR_UNGGAH / f"{fid_up}.png"))
    flags_up = [f for f in info_kaca["flags"] if f != "sudah_transparan"]
    return {
        "id": fid_up,
        "nama": nama_kaca.strip() or "Bingkai unggahan",
        "gaya": gaya_kaca,
        "file": f"unggahan/{fid_up}.png",
        "produk_folder": fid_up,
        "sumber_file": nama_berkas,
        "url_sumber": None,
        "lebar_px": int(info_kaca["lebar_px"]),
        "tinggi_px": int(info_kaca["tinggi_px"]),
        "rasio_aspek": float(info_kaca["rasio_aspek"]),
        "simetri": float(info_kaca["simetri"]),
        "jembatan_y_rasio": float(info_kaca["jembatan_y_rasio"]),
        "status_qc": "PERIKSA" if flags_up else "OK",
        "catatan_qc": flags_up,
        "bentuk_wajah_sangat_cocok": kb.faces_for_style(gaya_kaca, "sangat_cocok"),
        "bentuk_wajah_cukup_cocok": kb.faces_for_style(gaya_kaca, "cukup_cocok"),
    }


# =====================================================================
# Input: foto wajah (kiri) dan bingkai e-commerce (kanan)
# =====================================================================
# Ukuran/posisi bingkai: slider-nya digambar di dekat foto (lihat kontrol_bingkai),
# nilainya dibaca dari session_state agar sudah tersedia sebelum slider tergambar.
skala = st.session_state.get("skala", 1.0)
geser = st.session_state.get("geser", 0.0)

# Setelah foto ada, kartu input dilipat agar hasil langsung terlihat di layar.
_sumber_lama = st.session_state.get("sumber", "Unggah")
_foto_lama = {"Unggah": "foto_unggah", "Kamera (jepret)": "foto_jepret"}.get(
    _sumber_lama
)
ada_foto = bool(_foto_lama and st.session_state.get(_foto_lama) is not None)
with st.expander("📷 Foto & bingkai kacamata", expanded=not ada_foto):
    kol_foto, kol_kaca = st.columns(2, gap="large")

with kol_foto:
    with st.container(border=True):
        kepala_kartu("1", "Foto wajah", "Tampak depan, cahaya merata, tanpa kacamata")
        sumber = st.radio(
            "Sumber foto",
            ["Unggah", "Kamera (jepret)", "Kamera langsung"],
            key="sumber",
            horizontal=True,
            label_visibility="collapsed",
        )
        LIVE = sumber == "Kamera langsung"
        berkas = None
        if sumber == "Unggah":
            berkas = st.file_uploader(
                "Foto wajah tampak depan",
                type=["jpg", "jpeg", "png", "webp"],
                key="foto_unggah",
                label_visibility="collapsed",
            )
        elif sumber == "Kamera (jepret)":
            berkas = st.camera_input(
                "Ambil foto", key="foto_jepret", label_visibility="collapsed"
            )
        else:
            st.caption(
                "Tekan START di panel kamera, lalu klik “Analisis wajah” untuk menghitung kecocokan."
            )

extra = None
with kol_kaca:
    with st.container(border=True):
        kepala_kartu(
            "2", "Bingkai dari e-commerce", "Opsional · coba kacamata dari foto produk"
        )
        berkas_kaca = st.file_uploader(
            "Foto produk kacamata (tampak depan)",
            type=["jpg", "jpeg", "png", "webp"],
            key="kaca",
            label_visibility="collapsed",
        )
        if berkas_kaca is not None:
            data_kaca = berkas_kaca.getvalue()
            rgba_kaca, info_kaca = potong_bingkai(
                data_kaca, st.session_state.get("ramai", False)
            )
            c_img, c_form = st.columns(2, gap="medium")
            with c_form:
                ramai = st.checkbox(
                    "Latar fotonya ramai (foto model)",
                    key="ramai",
                    help="Mencoba memisahkan bingkai dari latar ramai. Lebih lambat dan hasilnya kurang andal.",
                )
                gaya_kaca = st.selectbox(
                    "Gaya bingkai",
                    kb.STYLES,
                    index=None,
                    placeholder="Pilih sesuai bentuk lensa",
                    format_func=lambda g: GAYA.get(g, g),
                )
                nama_kaca = st.text_input("Nama produk (opsional)")
            with c_img:
                if rgba_kaca is not None:
                    st.image(
                        on_checker(rgba_kaca),
                        caption="Pastikan tepinya rapi dan lensa bening transparan.",
                        use_container_width=True,
                    )
            if rgba_kaca is None:
                st.error("Bingkai tidak berhasil dipisahkan dari latar.")
                tampilkan_peringatan(info_kaca["flags"])
            else:
                tampilkan_peringatan(info_kaca["flags"])
                if gaya_kaca is None:
                    st.info(
                        "Pilih gaya bingkai agar kecocokan dengan wajahmu bisa dihitung."
                    )
                else:
                    extra = buat_bingkai_unggahan(
                        data_kaca,
                        berkas_kaca.name,
                        rgba_kaca,
                        info_kaca,
                        gaya_kaca,
                        nama_kaca,
                    )
        else:
            st.caption(
                "Unggah foto produk berlatar polos agar pemotongan bingkai lebih rapi."
            )

# katalog aktif = katalog toko + bingkai unggahan (hanya untuk sesi ini; katalog asli tidak diubah)
if extra:
    katalog = {
        **katalog_dasar,
        "bingkai": [extra] + katalog_dasar["bingkai"],
        "indeks": {**katalog_dasar["indeks"], extra["id"]: extra},
    }
    bingkai = katalog["bingkai"]
    if (
        st.session_state.get("kaca_kunci") != extra["id"]
    ):  # unggahan baru -> langsung dicoba
        st.session_state.kaca_kunci = extra["id"]
        st.session_state.fid = extra["id"]
else:
    st.session_state.kaca_kunci = None


# =====================================================================
# Komponen tampilan yang dipakai berulang
# =====================================================================
def kontrol_bingkai():
    """Slider ukuran dan posisi bingkai (nilainya dibaca lewat session_state)."""
    with st.container(border=True):
        kepala_kartu("↔", "Penyesuaian bingkai", "Geser jika bingkai kurang pas")
        c1, c2 = st.columns(2, gap="medium")
        c1.slider("Ukuran bingkai", 0.80, 1.20, 1.00, 0.01, key="skala")
        c2.slider("Posisi vertikal", -0.15, 0.15, 0.0, 0.01, key="geser")


def pemilih_bingkai(fid_aktif, proba=None):
    judul_seksi("Pilih bingkai", "Klik salah satu untuk langsung mencobanya")
    gaya_ada = sorted({x["gaya"] for x in bingkai})
    filt = st.radio(
        "Gaya",
        ["semua"] + gaya_ada,
        horizontal=True,
        label_visibility="collapsed",
        format_func=lambda g: "Semua" if g == "semua" else GAYA.get(g, g),
        key="filter_gaya",
    )
    aturan = katalog["aturan_kecocokan"]
    daftar = [x for x in bingkai if filt in ("semua", x["gaya"])]
    with st.container(height=480, border=True):
        kol = st.columns(KOLOM_GRID)
        for i, x in enumerate(daftar):
            with kol[i % KOLOM_GRID]:
                st.image(thumb(x["id"]), use_container_width=True)
                teks = GAYA.get(x["gaya"], x["gaya"])
                if proba is not None:
                    teks += f" · cocok {ev.skor_bentuk(aturan, x['gaya'], proba):.0%}"
                st.caption(teks)
                st.button(
                    "Unggahanmu" if x["id"].startswith("unggahan-") else x["id"],
                    key=f'p_{x["id"]}',
                    on_click=pilih,
                    args=(x["id"],),
                    use_container_width=True,
                    type="primary" if x["id"] == fid_aktif else "secondary",
                )


# =====================================================================
# Ambil gambar: kamera langsung / unggah / jepret
# =====================================================================
kiri = kanan = None  # dibuat di sini bila mode kamera langsung
if LIVE:
    if not ADA_WEBRTC:
        st.error("Kamera langsung membutuhkan paket `streamlit-webrtc`.")
        st.code("pip install streamlit-webrtc", language="bash")
        st.info(
            "Pastikan juga `kamera_langsung.py` ada di folder yang sama dengan app.py. "
            "Sementara itu, pakai sumber “Unggah” atau “Kamera (jepret)”."
        )
        st.stop()
    html('<div style="height:.6rem"></div>')
    kiri, kanan = st.columns([1.3, 1], gap="large")
    fid_live = st.session_state.get("fid")
    if fid_live not in katalog["indeks"]:
        fid_live = bingkai[0]["id"]
    with kiri:
        ctx = webrtc_streamer(
            key="tryon-live",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=TryOnProcessor,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": KAMERA_LEBAR},
                    "height": {"ideal": KAMERA_TINGGI},
                },
                "audio": False,
            },
            rtc_configuration={
                "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
            },
            async_processing=True,  # frame yang tertinggal dibuang, video tetap lancar
        )
        proc = ctx.video_processor
        if proc is not None:  # sinkronkan bingkai, ukuran, dan posisi dari UI
            proc.atur(rgba_bingkai(fid_live), skala, geser)
        st.caption(f"Bingkai di kamera: **{katalog['indeks'][fid_live]['nama']}**")
        if st.button(
            "📸 Analisis wajah",
            type="primary",
            use_container_width=True,
            disabled=proc is None,
            help="Mengambil frame saat ini untuk klasifikasi bentuk wajah dan skor kecocokan.",
        ):
            frame = proc.frame_terakhir() if proc is not None else None
            if frame is None:
                st.warning(
                    "Belum ada gambar dari kamera. Tunggu sebentar lalu coba lagi."
                )
            else:
                st.session_state.snap = frame
                st.session_state.snap_n = st.session_state.get("snap_n", 0) + 1
        kontrol_bingkai()
    img = st.session_state.get("snap")
    if img is None:
        with kanan:
            kartu(
                '<div class="langkah">🎥</div><h4>Kamera langsung</h4>'
                '<p class="muted">1. Tekan START dan izinkan akses kamera.<br>'
                "2. Hadapkan wajah lurus ke kamera; bingkai langsung terpasang.<br>"
                "3. Geser ukuran/posisi, lalu klik “Analisis wajah”.</p>"
            )
            st.caption(
                "Kamera browser hanya jalan lewat localhost atau HTTPS. "
                "Bingkai bisa diganti dari daftar di bagian bawah."
            )
        pemilih_bingkai(fid_live)  # pemilih tetap tersedia sebelum analisis
        st.stop()
    data = f"live-{st.session_state.snap_n}".encode()
else:
    if berkas is None:
        with slot_judul:
            html(
                '<div class="judul-halaman"><h1>Temukan bingkai kacamata yang <em>serasi</em> '
                "dengan wajahmu</h1><p>Virtual try-on dan evaluasi kecocokan bingkai berdasarkan "
                "geometri wajah, lengkap dengan skor dan alasan di baliknya.</p></div>"
            )
        langkah = [
            (
                "📷",
                "Langkah 1",
                "Unggah foto",
                "Pilih foto wajah tampak depan atau ambil langsung dari kamera.",
            ),
            (
                "🧬",
                "Langkah 2",
                "Analisis wajah",
                "MediaPipe membaca 478 titik wajah, lalu model mengklasifikasi bentuknya.",
            ),
            (
                "✨",
                "Langkah 3",
                "Coba & nilai",
                "Bingkai dipasang otomatis, lengkap dengan skor kecocokan dan alasannya.",
            ),
        ]
        for k, (ikon, no, judul, isi) in zip(st.columns(3, gap="medium"), langkah):
            with k:
                kartu(
                    f'<div class="langkah">{ikon}</div><div class="langkah-no">{no}</div>'
                    f'<h4>{judul}</h4><p class="muted">{isi}</p>'
                )
        st.stop()

    data = berkas.getvalue()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Foto tidak bisa dibaca. Coba berkas JPG atau PNG lain.")
        st.stop()

s = MAKS_SISI / max(img.shape[:2])
if s < 1:
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
H, W = img.shape[:2]


# =====================================================================
# Analisis wajah (sekali per foto)
# =====================================================================
def analisis(bgr):
    t0 = time.perf_counter()
    lm, yaw, n = detector.detect(bgr)
    t1 = time.perf_counter()
    if lm is None:
        return None
    pred = predict_shape(bundle, extract_features(lm, bgr.shape[1], bgr.shape[0]))
    return {
        "lm": lm,
        "yaw": yaw,
        "n": n,
        "pred": pred,
        "t_deteksi": t1 - t0,
        "t_klasifikasi": time.perf_counter() - t1,
    }


kunci = hashlib.md5(data).hexdigest()
if st.session_state.get("kunci") != kunci:
    st.session_state.kunci = kunci
    st.session_state.A = analisis(img)
    if st.session_state.A:
        st.session_state.fid = (
            extra["id"]
            if extra
            else ev.rekomendasi(katalog_dasar, st.session_state.A["pred"], n=1)[0]
        )
        if LIVE:  # sinkronkan bingkai rekomendasi ke video langsung
            st.rerun()
A = st.session_state.A
if A is None:
    st.error("Wajah tidak terdeteksi. Gunakan foto tampak depan dengan cahaya cukup.")
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
    st.stop()
fid = st.session_state.get("fid")
if fid not in katalog["indeks"]:  # mis. unggahan sudah dihapus
    fid = ev.rekomendasi(katalog_dasar, A["pred"], n=1)[0]


def pasang(frame_id):
    t0 = time.perf_counter()
    out, geo = vt.try_on(img, rgba_bingkai(frame_id), A["lm"], skala, geser)
    t = time.perf_counter() - t0
    pipi = ev.lebar_pipi_px(A["lm"], W, H, geo["sudut_derajat"])
    return out, geo, ev.evaluasi(katalog, frame_id, A["pred"], geo, pipi), t


try:
    out, geo, hasil, t_overlay = pasang(fid)
except ValueError as e:
    st.error(str(e))
    st.stop()

peringatan = []
if A["n"] > 1:
    peringatan.append("Terdeteksi lebih dari satu wajah; dipakai yang terbesar.")
if A["yaw"] is not None and abs(A["yaw"]) > 15:
    peringatan.append(
        f"Kepala menoleh {abs(A['yaw']):.0f}°; pemasangan dan prediksi kurang akurat."
    )
if geo["lebar_pelipis_px"] < 150:
    peringatan.append("Wajah kecil di foto; hasil bingkai bisa kurang tajam.")


# =====================================================================
# Tampilan hasil
# =====================================================================
def tab_evaluasi(b, pred, warna):
    asal = "unggahan e-commerce" if fid.startswith("unggahan-") else fid
    kartu(
        f'<div class="ring" style="--p:{hasil["skor"]};--c:{warna}"><span>{hasil["skor"]}</span></div>'
        f'<div><span class="badge" style="--c:{warna}">{hasil["kategori"]}</span>'
        f'<h3>{b["nama"]}</h3><p class="muted">Gaya {GAYA.get(b["gaya"], b["gaya"])} · {asal}</p></div>',
        "hasil",
    )
    urut = sorted(pred["proba"].items(), key=lambda kv: -kv[1])[:3]
    bars = "".join(bar(ev.NAMA_WAJAH.get(c, c), p) for c, p in urut)
    kartu(
        f'<h4>Bentuk wajah: {ev.NAMA_WAJAH.get(pred["label"], pred["label"])}</h4>{bars}'
    )
    kartu(
        "<h4>Rincian skor</h4>"
        + bar("Kecocokan bentuk (60%)", hasil["skor_bentuk"])
        + bar("Proporsi geometri (40%)", hasil["skor_proporsi"])
    )
    rows = "".join(
        f'<div class="alasan"><b style="background:{WARNA_STATUS[st_]}">{IKON[st_]}</b><span>{txt}</span></div>'
        for st_, txt in hasil["alasan"]
    )
    kartu(f"<h4>Alasan</h4>{rows}")


def tab_alternatif(pred):
    st.caption(
        "Bingkai dengan kecocokan bentuk tertinggi untuk wajahmu, satu per gaya."
    )
    for alt in ev.rekomendasi(katalog_dasar, pred, kecuali=fid, n=3):
        _, _, h2, _ = pasang(alt)
        info = katalog["indeks"][alt]
        with st.container(border=True):
            c1, c2 = st.columns([1, 1.4], vertical_alignment="center")
            c1.image(thumb(alt), use_container_width=True)
            c2.markdown(
                f'**{info["nama"]}**  \n'
                f'<span class="muted">{GAYA.get(info["gaya"], "")} · skor {h2["skor"]} · {h2["kategori"]}</span>',
                unsafe_allow_html=True,
            )
            c2.button("Coba bingkai ini", key=f"alt_{alt}", on_click=pilih, args=(alt,))


def tab_teknis():
    total = A["t_deteksi"] + A["t_klasifikasi"] + t_overlay
    m1, m2 = st.columns(2)
    m1.metric("Deteksi wajah", f"{A['t_deteksi'] * 1000:.0f} ms")
    m2.metric("Fitur + klasifikasi", f"{A['t_klasifikasi'] * 1000:.0f} ms")
    m1.metric("Overlay bingkai", f"{t_overlay * 1000:.0f} ms")
    m2.metric("Total / gambar", f"{total * 1000:.0f} ms")
    tm = bundle.get("test_metrics", {})
    kartu(
        f'<h4>Informasi model</h4><p class="muted">{bundle.get("model_name", "-")} · '
        f'macro-F1 uji {tm.get("f1_macro", float("nan")):.2f} · akurasi uji {tm.get("akurasi", float("nan")):.2f}</p>'
        f'<p class="muted">Foto {W}×{H} px · lebar pelipis {geo["lebar_pelipis_px"]:.0f} px · '
        f'jarak pupil {geo["jarak_pupil_px"]:.0f} px · sudut {geo["sudut_derajat"]:.1f}°</p>'
    )


if kiri is None:
    html('<div style="height:.6rem"></div>')
    kiri, kanan = st.columns([1.3, 1], gap="large")
b, pred, warna = katalog["indeks"][fid], A["pred"], WARNA[hasil["kategori"]]

with kiri:
    if LIVE:
        st.caption("Foto yang dianalisis (dari kamera, dengan bingkai terpilih):")
    st.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
    st.download_button(
        "⬇ Unduh hasil",
        cv2.imencode(".png", out)[1].tobytes(),
        f"tryon_{fid}.png",
        "image/png",
    )
    for w in peringatan:
        st.warning(w)
    if not LIVE:
        kontrol_bingkai()

with kanan:
    tab1, tab2, tab3 = st.tabs(["Evaluasi", "Alternatif", "Teknis"])
    with tab1:
        tab_evaluasi(b, pred, warna)
    with tab2:
        tab_alternatif(pred)
    with tab3:
        tab_teknis()

pemilih_bingkai(fid, pred["proba"])
html(
    '<div class="jejak">FrameFit · rekomendasi berdasarkan geometri wajah, bukan pengganti saran optisi.</div>'
)
