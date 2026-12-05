"""Saran gaya bingkai otomatis dari bentuk siluet PNG bingkai.

Dilatih dari katalog yang sudah kamu beri label (katalog/catalog_frames.json): fitur bentuk
dihitung dari kanal alpha tiap PNG, lalu RandomForest kecil belajar membedakan gaya.
Hasilnya hanya SARAN. Aplikasi menampilkan akurasi uji silang di katalogmu supaya kelihatan
seberapa bisa dipercaya, dan pengguna tetap memeriksa serta boleh mengubahnya.
"""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

LEBAR = 240  # siluet diperkecil ke lebar ini agar fitur tidak bergantung resolusi
PROFIL_BARIS = (0.1, 0.3, 0.5, 0.7, 0.9)
PROFIL_KOLOM = (0.05, 0.15, 0.30, 0.45)
MIN_PER_GAYA = 3  # gaya dengan bingkai berlabel lebih sedikit dari ini dilewati
NAMA_FITUR = (
    [
        "aspek",
        "isi",
        "aspek_lensa_kiri",
        "solid_kiri",
        "bulat_kiri",
        "isi_kotak_kiri",
        "simpul_kiri",
    ]
    + [f"lebar_baris_{int(p * 100)}" for p in PROFIL_BARIS]
    + [f"atas_kolom_{int(p * 100)}" for p in PROFIL_KOLOM]
    + [f"bawah_kolom_{int(p * 100)}" for p in PROFIL_KOLOM]
)


def _siluet(rgba):
    """Siluet terisi (lensa ikut terisi) dari kanal alpha, dipotong tepat di tepinya."""
    a = (rgba[:, :, 3] > 127).astype(np.float32)
    h, w = a.shape
    a = cv2.resize(
        a, (LEBAR, max(8, round(h * LEBAR / w))), interpolation=cv2.INTER_AREA
    )
    m = (a > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    kontur, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not kontur:
        return None
    isi = np.zeros_like(m)
    cv2.drawContours(isi, kontur, -1, 1, thickness=cv2.FILLED)
    ys, xs = np.nonzero(isi)
    return isi[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def fitur_gaya(rgba):
    m = _siluet(rgba)
    if m is None or m.shape[0] < 4 or m.shape[1] < 8:
        raise ValueError("Siluet bingkai kosong.")
    h, w = m.shape
    kiri = m[:, : max(w // 2, 2)]
    kontur, _ = cv2.findContours(kiri, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not kontur:
        raise ValueError("Lensa kiri tidak ditemukan.")
    c = max(kontur, key=cv2.contourArea)
    luas = cv2.contourArea(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    keliling = cv2.arcLength(c, True)
    _, _, bw, bh = cv2.boundingRect(c)
    f = [
        w / h,
        float(m.mean()),
        bw / max(bh, 1),
        luas / max(hull, 1),
        4 * np.pi * luas / max(keliling**2, 1),
        luas / max(bw * bh, 1),
        len(cv2.approxPolyDP(c, 0.02 * keliling, True)),
    ]
    f += [
        float(m[max(0, int(p * h) - 2) : int(p * h) + 3].mean()) for p in PROFIL_BARIS
    ]

    def tepi(ci):
        ys = np.nonzero(m[:, ci])[0]
        return (ys.min() / h, (ys.max() + 1) / h) if len(ys) else (0.5, 0.5)

    atas, bawah = [], []
    for p in PROFIL_KOLOM:  # kiri dan kanan dirata-ratakan (bingkai simetris)
        ci = int(p * (w - 1))
        a1, b1 = tepi(ci)
        a2, b2 = tepi(w - 1 - ci)
        atas.append((a1 + a2) / 2)
        bawah.append((b1 + b2) / 2)
    return np.array(f + atas + bawah, dtype=np.float64)


def _baca_rgba(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    return img if img is not None and img.ndim == 3 and img.shape[2] == 4 else None


def latih(katalog, seed=42):
    """Latih dari bingkai katalog berlabel. Mengembalikan dict model, atau None bila datanya kurang."""
    X, y = [], []
    for b in katalog["bingkai"]:
        if str(b["id"]).startswith("unggahan-"):
            continue
        rgba = _baca_rgba(Path(katalog["folder"]) / b["file"])
        if rgba is None:
            continue
        try:
            X.append(fitur_gaya(rgba))
            y.append(b["gaya"])
        except ValueError:
            continue
    cnt = Counter(y)
    pakai = {g for g, n in cnt.items() if n >= MIN_PER_GAYA}
    if len(pakai) < 2:
        return None
    idx = [i for i, g in enumerate(y) if g in pakai]
    X, y = np.array([X[i] for i in idx]), np.array([y[i] for i in idx])
    model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1
    )
    lipat = min(5, min(Counter(y).values()))
    akurasi = None
    if lipat >= 2:
        pred = cross_val_predict(
            model, X, y, cv=StratifiedKFold(lipat, shuffle=True, random_state=seed)
        )
        akurasi = float((pred == y).mean())
    model.fit(X, y)
    return {
        "model": model,
        "kelas": list(model.classes_),
        "akurasi_cv": akurasi,
        "n": int(len(y)),
        "per_gaya": dict(Counter(y)),
    }


def sarankan(info, rgba):
    """Peringkat gaya untuk satu PNG bingkai: {'gaya', 'yakin', 'urut': [(gaya, peluang), ...]}."""
    proba = info["model"].predict_proba(fitur_gaya(rgba)[None, :])[0]
    urut = sorted(zip(info["kelas"], proba), key=lambda kv: -kv[1])
    return {
        "gaya": urut[0][0],
        "yakin": float(urut[0][1]),
        "urut": [(g, float(p)) for g, p in urut],
    }
