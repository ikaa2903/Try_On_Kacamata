import re
import cv2
import numpy as np

STYLES = ['square', 'round', 'aviator', 'cat-eye', 'rectangular', 'wayfarer']
STYLE_ALIAS = {'cateye': 'cat-eye', 'cat eye': 'cat-eye', 'cat_eye': 'cat-eye', 'kotak': 'square',
               'bulat': 'round', 'rectangle': 'rectangular', 'persegi panjang': 'rectangular',
               'persegi': 'square', 'pilot': 'aviator'}
# kata kunci pada nama folder produk -> gaya (hanya untuk tebakan awal, wajib diperiksa)
NAME_KEYWORDS = [('cat eye', 'cat-eye'), ('cateye', 'cat-eye'), ('aviator', 'aviator'), ('pilot', 'aviator'),
                 ('wayfarer', 'wayfarer'), ('rectang', 'rectangular'), ('persegi panjang', 'rectangular'),
                 ('square', 'square'), ('kotak', 'square'), ('round', 'round'), ('bulat', 'round')]

# bentuk wajah -> gaya bingkai (sangat cocok / cukup cocok); gaya lain dianggap kurang cocok
FACE_RULES = {
    'oval':     {'sangat_cocok': ['rectangular', 'square', 'wayfarer', 'aviator'], 'cukup_cocok': ['round', 'cat-eye']},
    'round':    {'sangat_cocok': ['rectangular', 'square', 'wayfarer'],            'cukup_cocok': ['cat-eye', 'aviator']},
    'square':   {'sangat_cocok': ['round', 'aviator', 'cat-eye'],                  'cukup_cocok': ['wayfarer']},
    'oblong':   {'sangat_cocok': ['round', 'aviator', 'wayfarer'],                 'cukup_cocok': ['square', 'cat-eye']},
    'heart':    {'sangat_cocok': ['round', 'aviator'],                             'cukup_cocok': ['wayfarer', 'rectangular']},
    'diamond':  {'sangat_cocok': ['cat-eye', 'round'],                             'cukup_cocok': ['aviator', 'wayfarer']},
    'triangle': {'sangat_cocok': ['cat-eye', 'aviator'],                           'cukup_cocok': ['wayfarer', 'round']},
}

# parameter segmentasi (jarak warna Lab, skala 0-100 untuk L)
T_LOW, T_HIGH = 12.0, 30.0     # di bawah T_LOW = latar/bayangan, di atas T_HIGH = bingkai penuh
PLAIN_SPREAD = 4.0             # sebaran warna tepi gambar; di atas ini latar dianggap tidak rata (ambang dinaikkan)
BUSY_SPREAD = 12.0             # di atas ini latar dianggap ramai (foto model/lifestyle)
GRABCUT_FALLBACK = False       # True = coba GrabCut untuk latar ramai (lambat, hasil kurang andal)
MIN_COMP_FRAC = 0.02           # komponen < 2% komponen terbesar dibuang
FRONT_SPAN_FRAC = 0.15         # kolom bertinggi < 15% kolom tertinggi di tepi kiri/kanan dianggap tangkai
MAX_SIDE = 1600
MIN_WIDTH_PX = 400             # lebar bingkai di bawah ini ditandai resolusi rendah
MIN_SYMMETRY = 0.85            # di bawah ini ditandai miring / bukan tampak depan
ASPECT_RANGE = (1.8, 4.5)      # rentang lebar/tinggi bingkai tampak depan yang wajar

def faces_for_style(style, tier):
    return [f for f, r in FACE_RULES.items() if style in r[tier]]

def normalize_style(s):
    s = str(s).strip().lower()
    return STYLE_ALIAS.get(s, s)

def guess_style_from_name(name):
    n = re.sub(r'[\s_\-]+', ' ', str(name).lower())
    for kw, style in NAME_KEYWORDS:
        if kw in n:
            return style
    return ''

def slugify(name):
    return re.sub(r'[^\w\-]+', '_', str(name).strip(), flags=re.UNICODE).strip('_')[:60] or 'produk'

def load_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    if img is None:
        return None, None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    alpha = None
    if img.shape[2] == 4:
        a = img[:, :, 3]
        if (a < 250).mean() > 0.05:          # PNG yang sudah transparan: pakai alpha aslinya
            alpha = a.astype(np.float32) / 255
        af = a[:, :, None].astype(np.float32) / 255
        img = (img[:, :, :3] * af + 255 * (1 - af)).astype(np.uint8)
    scale = MAX_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    return img, alpha

def _border(arr, ring=6):
    return np.concatenate([arr[:ring].reshape(-1, 3), arr[-ring:].reshape(-1, 3),
                           arr[:, :ring].reshape(-1, 3), arr[:, -ring:].reshape(-1, 3)])

def _grabcut_alpha(bgr):
    h, w = bgr.shape[:2]
    m = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.03), int(h * 0.03), int(w * 0.94), int(h * 0.94))
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(bgr, m, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    fg = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    return cv2.GaussianBlur(fg, (0, 0), 1.0)

def segment_frame(bgr, given_alpha=None):
    # mengembalikan (rgba terpotong, info); rgba = None bila bingkai tidak terdeteksi
    flags = []
    border_bgr = np.median(_border(bgr), axis=0)
    if given_alpha is not None:
        soft = given_alpha
        flags.append('sudah_transparan')
    else:
        lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (0, 0), 0.8).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        bg = np.median(_border(lab), axis=0)
        spread = float(np.linalg.norm(_border(lab) - bg, axis=1).mean())
        t_low, t_high = T_LOW, T_HIGH
        if spread > BUSY_SPREAD:
            flags.append('latar_ramai')
            if not GRABCUT_FALLBACK:
                return None, {'flags': flags}
            soft = _grabcut_alpha(bgr)
        else:
            if spread > PLAIN_SPREAD:
                flags.append('latar_tidak_rata')
                t_low = max(T_LOW, 2.5 * spread)
                t_high = t_low + (T_HIGH - T_LOW)
            d = np.linalg.norm(lab - bg, axis=2)
            soft = np.clip((d - t_low) / (t_high - t_low), 0, 1).astype(np.float32)

    binary = (soft > 0.25).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None, {'flags': flags + ['bingkai_tidak_terdeteksi']}
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_ids = [i + 1 for i, a in enumerate(areas) if a >= MIN_COMP_FRAC * areas.max()]
    keep = np.isin(labels, keep_ids).astype(np.uint8)

    # buang tangkai yang menjulur di kiri/kanan: lebar yang dipakai try-on adalah lebar bagian depan bingkai
    fgc = keep.astype(bool)
    has = fgc.any(axis=0)
    top = np.where(has, fgc.argmax(axis=0), 0)
    bottom = np.where(has, fgc.shape[0] - 1 - fgc[::-1].argmax(axis=0), 0)
    span = np.where(has, bottom - top + 1, 0)
    good = np.nonzero(span >= FRONT_SPAN_FRAC * span.max())[0]
    keep[:, :good.min()] = 0
    keep[:, good.max() + 1:] = 0
    alpha = soft * cv2.dilate(keep, np.ones((3, 3), np.uint8), iterations=2)

    ys, xs = np.nonzero(keep)
    pad = 3
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, keep.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, keep.shape[1])
    if y0 == 0 or x0 == 0 or y1 == keep.shape[0] or x1 == keep.shape[1]:
        flags.append('menyentuh_tepi_gambar')
    alpha_c = alpha[y0:y1, x0:x1]
    bgr_c = bgr[y0:y1, x0:x1].astype(np.float32)

    # buang sisa warna latar pada piksel setengah transparan: F = (I - (1-a)B) / a
    a3 = alpha_c[:, :, None]
    fg = np.where(a3 > 0.05, (bgr_c - (1 - a3) * border_bgr) / np.maximum(a3, 0.05), bgr_c)
    rgba = np.dstack([np.clip(fg, 0, 255), alpha_c * 255]).astype(np.uint8)

    h, w = alpha_c.shape
    m = (alpha_c > 0.5).astype(np.uint8)
    f = m[:, ::-1]
    r = max(2, int(0.02 * w))
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    sym = 0.5 * ((m & cv2.dilate(f, k)).sum() / max(m.sum(), 1) + (f & cv2.dilate(m, k)).sum() / max(f.sum(), 1))
    band = m[:, int(w * 0.45):int(w * 0.55) + 1].astype(bool)
    rows = np.nonzero(band.any(axis=1))[0]
    bridge_y = float(np.median(rows) / h) if len(rows) else 0.35
    fill = float(m.sum() / (h * w))

    if w < MIN_WIDTH_PX: flags.append('resolusi_rendah')
    if sym < MIN_SYMMETRY: flags.append('kurang_simetris')
    if not (ASPECT_RANGE[0] <= w / h <= ASPECT_RANGE[1]): flags.append('rasio_aspek_tidak_lazim')
    if fill < 0.03: flags.append('terlalu_tipis_atau_pucat')
    return rgba, {'lebar_px': int(w), 'tinggi_px': int(h), 'rasio_aspek': round(w / h, 3),
                  'simetri': round(float(sym), 3), 'jembatan_y_rasio': round(bridge_y, 3),
                  'isi_bingkai': round(fill, 3), 'flags': flags}

PENALTI = {'rasio_aspek_tidak_lazim': 0.30, 'menyentuh_tepi_gambar': 0.50,   # bingkai terpotong = paling buruk
           'latar_tidak_rata': 0.10, 'terlalu_tipis_atau_pucat': 0.15}

def front_score(info):
    # makin tinggi makin mirip tampak depan yang bersih dan utuh
    s = info['simetri'] - sum(v for f, v in PENALTI.items() if f in info['flags'])
    return round(s + 0.1 * min(info['lebar_px'], 1000) / 1000, 4)
