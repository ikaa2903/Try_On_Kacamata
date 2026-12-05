# Tahap 6: evaluasi kecocokan bingkai (dipakai oleh app.py).
# Skor akhir = BOBOT_BENTUK x kecocokan bentuk + BOBOT_PROPORSI x proporsi geometri (0-100).
import math

import numpy as np

CHEEK = (234, 454)  # tepi pipi (sama dengan Tahap 2)
BOBOT_BENTUK, BOBOT_PROPORSI = 0.6, 0.4
SKOR_TIER = {"sangat_cocok": 1.0, "cukup_cocok": 0.6, "lainnya": 0.2}
AMBANG = (75, 55)  # >= 75 Sangat Cocok, >= 55 Cukup Cocok, selain itu Kurang Cocok
# Rentang ideal (parameter empiris; setel dari median r_pelipis_pipi di Tahap 2, lalu catat di laporan)
LEBAR_IDEAL = (0.90, 1.05)  # lebar bingkai / lebar pipi
GAP_ALIS_IDEAL = (
    0.0,
    0.10,
)  # tepi atas bingkai di bawah alis, dalam satuan lebar pelipis
TOLERANSI_LEBAR, TOLERANSI_ALIS = 0.20, 0.20

NAMA_WAJAH = {
    "oval": "Oval",
    "round": "Bulat",
    "square": "Kotak",
    "oblong": "Lonjong",
    "heart": "Hati",
    "diamond": "Berlian",
    "triangle": "Segitiga",
}
TEKS_TIER = {
    "sangat_cocok": "sangat direkomendasikan",
    "cukup_cocok": "cukup direkomendasikan",
    "lainnya": "kurang direkomendasikan",
}
STATUS_TIER = {"sangat_cocok": "baik", "cukup_cocok": "sedang", "lainnya": "buruk"}


# ---------- 6.1 kecocokan bentuk ----------
def tier(aturan, gaya, wajah):
    r = aturan.get(wajah, {})
    if gaya in r.get("sangat_cocok", []):
        return "sangat_cocok"
    return "cukup_cocok" if gaya in r.get("cukup_cocok", []) else "lainnya"


def skor_bentuk(aturan, gaya, proba):
    """Rata-rata skor tier berbobot peluang tiap bentuk wajah (memakai seluruh keluaran model, bukan hanya top-1)."""
    return float(sum(p * SKOR_TIER[tier(aturan, gaya, c)] for c, p in proba.items()))


# ---------- 6.2 proporsi geometri ----------
def _skor_rentang(x, lo, hi, toleransi):
    jarak = 0.0 if lo <= x <= hi else (lo - x if x < lo else x - hi)
    return float(max(0.0, 1 - jarak / toleransi))


def lebar_pipi_px(landmarks, width, height, sudut_derajat):
    a = math.radians(sudut_derajat)
    ux = np.array([math.cos(a), math.sin(a)])
    p = lambda i: np.array([landmarks[i].x * width, landmarks[i].y * height])
    return abs(float(np.dot(p(CHEEK[1]) - p(CHEEK[0]), ux)))


def _status(s):
    return "baik" if s >= 0.99 else "sedang" if s >= 0.5 else "buruk"


# ---------- 6.3 skor, kategori, alasan ----------
def evaluasi(katalog, frame_id, prediksi, geo, lebar_pipi):
    b, aturan = katalog["indeks"][frame_id], katalog["aturan_kecocokan"]
    sb = skor_bentuk(aturan, b["gaya"], prediksi["proba"])
    rasio = geo["lebar_bingkai_px"] / lebar_pipi
    gap = (geo["atas_bingkai_y_relatif_px"] - geo["alis_y_relatif_px"]) / geo[
        "lebar_pelipis_px"
    ]
    s_lebar = _skor_rentang(rasio, *LEBAR_IDEAL, TOLERANSI_LEBAR)
    s_alis = _skor_rentang(gap, *GAP_ALIS_IDEAL, TOLERANSI_ALIS)
    sp = 0.5 * s_lebar + 0.5 * s_alis
    skor = round(100 * (BOBOT_BENTUK * sb + BOBOT_PROPORSI * sp))
    kategori = (
        "Sangat Cocok"
        if skor >= AMBANG[0]
        else "Cukup Cocok" if skor >= AMBANG[1] else "Kurang Cocok"
    )

    t = tier(aturan, b["gaya"], prediksi["label"])
    alasan = [
        (
            STATUS_TIER[t],
            f"Wajah {NAMA_WAJAH.get(prediksi['label'], prediksi['label'])} "
            f"(keyakinan {prediksi['confidence']:.0%}): gaya {b['gaya']} {TEKS_TIER[t]}.",
        )
    ]
    if prediksi["confidence"] < 0.5:
        alasan.append(
            (
                "sedang",
                "Bentuk wajah kurang pasti; skor bentuk memakai gabungan peluang semua kelas.",
            )
        )
    if rasio < LEBAR_IDEAL[0]:
        txt = f"Bingkai {rasio:.2f}× lebar pipi: agak sempit, wajah tampak lebih lebar."
    elif rasio > LEBAR_IDEAL[1]:
        txt = f"Bingkai {rasio:.2f}× lebar pipi: melebar melewati sisi wajah."
    else:
        txt = f"Lebar bingkai {rasio:.2f}× lebar pipi: proporsional."
    alasan.append((_status(s_lebar), txt))
    if gap < GAP_ALIS_IDEAL[0]:
        txt = "Tepi atas bingkai menutupi alis; turunkan bingkai atau pilih yang lebih rendah."
    elif gap > GAP_ALIS_IDEAL[1]:
        txt = "Ada jarak antara alis dan tepi atas bingkai; bingkai terlihat kecil atau rendah."
    else:
        txt = "Garis alis sejajar dengan tepi atas bingkai."
    alasan.append((_status(s_alis), txt))
    return {
        "skor": int(skor),
        "kategori": kategori,
        "skor_bentuk": sb,
        "skor_proporsi": sp,
        "rasio_lebar_pipi": float(rasio),
        "gap_alis": float(gap),
        "alasan": alasan,
    }


def rekomendasi(katalog, prediksi, kecuali=None, n=3):
    """Bingkai alternatif dengan skor bentuk tertinggi, satu per gaya agar bervariasi."""
    aturan = katalog["aturan_kecocokan"]
    daftar = sorted(
        (
            (
                skor_bentuk(aturan, b["gaya"], prediksi["proba"]),
                b["simetri"],
                b["id"],
                b["gaya"],
            )
            for b in katalog["bingkai"]
            if b["id"] != kecuali
        ),
        reverse=True,
    )
    hasil, gaya_dipakai = [], set()
    for _, _, fid, gaya in daftar:
        if gaya not in gaya_dipakai:
            hasil.append(fid)
            gaya_dipakai.add(gaya)
    sisa = [f for _, _, f, _ in daftar if f not in hasil]
    return (hasil + sisa)[:n]
