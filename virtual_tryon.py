# Tahap 5: virtual try-on bingkai kacamata (dipakai lagi oleh evaluasi dan aplikasi).
import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# indeks landmark MediaPipe (478 titik, termasuk iris)
EYE_R, EYE_L = 33, 263              # sudut luar mata
IRIS_R, IRIS_L = 468, 473           # pusat iris (perkiraan posisi pupil)
TEMPLE = (127, 356)                 # tepi pelipis
NOSE_BRIDGE = 168                   # pangkal hidung
BROW_TOP = (105, 334)               # puncak alis, disimpan untuk Tahap 6

# parameter pemasangan (boleh disetel, lalu catat nilai akhirnya di laporan)
SKALA_LEBAR = 1.00        # lebar bingkai = SKALA_LEBAR x lebar pelipis
POSISI_PUPIL_Y = 0.43     # garis pupil berada di 43% tinggi bingkai, diukur dari atas

MODEL_PATH = 'face_landmarker.task'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/'
             'float16/latest/face_landmarker.task')


# ---------- berkas ----------
def read_image(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(str(path), dtype=np.uint8)       # aman untuk path Windows non-ASCII
    return cv2.imdecode(data, flags) if data.size else None


def write_image(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or '.png', img)
    if not ok:
        raise IOError(f'Gagal menyimpan gambar: {path}')
    buf.tofile(str(path))


def load_catalog(path='katalog/catalog_frames.json'):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Katalog tidak ditemukan: {path.resolve()}')
    doc = json.loads(path.read_text(encoding='utf-8'))
    doc['folder'] = path.parent
    doc['indeks'] = {b['id']: b for b in doc['bingkai']}
    return doc


def load_frame(catalog, frame_id):
    if frame_id not in catalog['indeks']:
        raise KeyError(f'ID bingkai tidak ada di katalog: {frame_id}')
    rgba = read_image(catalog['folder'] / catalog['indeks'][frame_id]['file'], cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f'PNG bingkai harus punya 4 kanal (BGRA): {frame_id}')
    return rgba


# ---------- deteksi wajah ----------
class FaceDetector:
    def __init__(self, model_path=MODEL_PATH):
        sys.modules.setdefault('tensorflow', None)      # tidak dipakai MediaPipe di sini
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not Path(model_path).exists():
            urllib.request.urlretrieve(MODEL_URL, model_path)
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            running_mode=vision.RunningMode.IMAGE, num_faces=2,
            output_facial_transformation_matrixes=True))

    def detect(self, bgr):
        """Kembalikan (landmarks, yaw_derajat, jumlah_wajah). Wajah terbesar yang dipakai."""
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        res = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None, None, 0
        lebar = [abs(f[TEMPLE[1]].x - f[TEMPLE[0]].x) for f in res.face_landmarks]
        i = int(np.argmax(lebar))
        yaw = None
        if res.facial_transformation_matrixes:
            R = np.array(res.facial_transformation_matrixes[i])[:3, :3]
            R = R / np.linalg.norm(R, axis=0)
            yaw = math.degrees(math.asin(float(np.clip(-R[2, 0], -1, 1))))
        return res.face_landmarks[i], yaw, len(res.face_landmarks)


# ---------- 5.1 titik pasang dan skala ----------
def fit_geometry(landmarks, width, height, skala=1.0, geser_y=0.0):
    """Hitung sudut, lebar, dan titik pasang. geser_y: fraksi lebar pelipis, positif = turun."""
    pt = lambda i: np.array([landmarks[i].x * width, landmarks[i].y * height], dtype=np.float64)
    if len(landmarks) > IRIS_L:
        pupil_r, pupil_l = pt(IRIS_R), pt(IRIS_L)
    else:                                               # cadangan bila model tanpa iris
        pupil_r = (pt(33) + pt(133)) / 2
        pupil_l = (pt(263) + pt(362)) / 2
    dx, dy = pt(EYE_L) - pt(EYE_R)
    sudut = math.atan2(dy, dx)
    ux = np.array([math.cos(sudut), math.sin(sudut)])   # arah garis mata
    uy = np.array([-math.sin(sudut), math.cos(sudut)])  # tegak lurus, ke bawah wajah
    lebar_pelipis = abs(float(np.dot(pt(TEMPLE[1]) - pt(TEMPLE[0]), ux)))
    if lebar_pelipis < 10:
        raise ValueError('Wajah terlalu kecil atau titik pelipis tidak wajar.')
    pupil_tengah = (pupil_r + pupil_l) / 2
    # kiri-kanan mengikuti pangkal hidung, atas-bawah mengikuti garis pupil
    anchor = pupil_tengah + ux * np.dot(pt(NOSE_BRIDGE) - pupil_tengah, ux)
    anchor = anchor + uy * (geser_y * lebar_pelipis)
    return {
        'sudut_derajat': math.degrees(sudut),
        'lebar_pelipis_px': lebar_pelipis,
        'jarak_pupil_px': float(np.linalg.norm(pupil_l - pupil_r)),
        'jarak_sudut_mata_px': float(math.hypot(dx, dy)),
        'lebar_bingkai_px': lebar_pelipis * SKALA_LEBAR * skala,
        'anchor': (float(anchor[0]), float(anchor[1])),
        # tinggi puncak alis terhadap garis pupil (px, negatif = di atas pupil)
        'alis_y_relatif_px': float(np.mean([np.dot(pt(i) - pupil_tengah, uy) for i in BROW_TOP])),
        'geser_y_px': float(geser_y * lebar_pelipis),
    }


# ---------- 5.2 transformasi dan overlay ----------
def overlay_frame(image, rgba, geo):
    """Tempel bingkai BGRA ke gambar BGR dengan alpha blending. Gambar asli tidak diubah."""
    H, W = image.shape[:2]
    target_w = geo['lebar_bingkai_px']
    s = target_w / rgba.shape[1]
    # premultiplied alpha: mencegah warna piksel transparan merembes menjadi halo
    f = rgba.astype(np.float32) / 255
    f[:, :, :3] *= f[:, :, 3:4]
    if s < 1:       # perkecil dulu dengan INTER_AREA agar bingkai kawat tidak putus-putus
        size = (max(1, round(rgba.shape[1] * s)), max(1, round(rgba.shape[0] * s)))
        f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
    h, w = f.shape[:2]
    k = target_w / w
    a = math.radians(geo['sudut_derajat'])
    A = k * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    src = np.array([w / 2, h * POSISI_PUPIL_Y])
    t = np.array(geo['anchor']) - A @ src
    M = np.hstack([A, t[:, None]])
    sudut = np.array([[0, 0], [w, 0], [w, h], [0, h]]) @ A.T + t
    x0, y0 = np.maximum(np.floor(sudut.min(axis=0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(sudut.max(axis=0)).astype(int) + 2, [W, H])
    out = image.copy()
    if x1 <= x0 or y1 <= y0:
        return out, sudut
    M[:, 2] -= (x0, y0)                                 # hanya hitung area bingkai (lebih cepat)
    warped = cv2.warpAffine(f, M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    roi = out[y0:y1, x0:x1].astype(np.float32)
    blended = warped[:, :, :3] * 255 + roi * (1 - warped[:, :, 3:4])
    out[y0:y1, x0:x1] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
    return out, sudut


def try_on(image, rgba, landmarks, skala=1.0, geser_y=0.0):
    geo = fit_geometry(landmarks, image.shape[1], image.shape[0], skala, geser_y)
    out, sudut = overlay_frame(image, rgba, geo)
    tinggi = geo['lebar_bingkai_px'] * rgba.shape[0] / rgba.shape[1]
    geo['tinggi_bingkai_px'] = tinggi
    # posisi tepi atas bingkai terhadap garis pupil, sejajar dengan alis_y_relatif_px
    geo['atas_bingkai_y_relatif_px'] = geo['geser_y_px'] - POSISI_PUPIL_Y * tinggi
    geo['sudut_bingkai_px'] = sudut.tolist()
    return out, geo


def try_on_photo(path, catalog, frame_id, detector, skala=1.0, geser_y=0.0):
    img = read_image(path)
    if img is None:
        raise ValueError(f'Foto tidak bisa dibaca: {path}')
    lm, yaw, n = detector.detect(img)
    if lm is None:
        raise ValueError('Wajah tidak terdeteksi. Pakai foto tampak depan dengan cahaya cukup.')
    out, geo = try_on(img, load_frame(catalog, frame_id), lm, skala, geser_y)
    peringatan = []
    if n > 1:
        peringatan.append('lebih dari satu wajah; dipakai yang terbesar')
    if yaw is not None and abs(yaw) > 15:
        peringatan.append(f'kepala menoleh {abs(yaw):.0f} derajat; pemasangan kurang akurat')
    if geo['lebar_pelipis_px'] < 150:
        peringatan.append('wajah kecil di foto; hasil bingkai bisa kurang tajam')
    geo.update(yaw=yaw, peringatan=peringatan)
    return out, geo


# ---------- kamera ----------
class Smoother:
    """Perata eksponensial agar bingkai tidak bergetar antar-frame."""
    def __init__(self, alpha=0.5):
        self.alpha, self.prev = alpha, None

    def __call__(self, geo):
        now = np.array([*geo['anchor'], geo['lebar_bingkai_px'], geo['sudut_derajat']])
        if self.prev is not None and np.linalg.norm(now[:2] - self.prev[:2]) < 0.25 * now[2]:
            now = self.alpha * now + (1 - self.alpha) * self.prev
        self.prev = now
        return {**geo, 'anchor': (now[0], now[1]), 'lebar_bingkai_px': now[2], 'sudut_derajat': now[3]}


def run_camera(catalog, detector, frame_id=None, camera=0, out_dir='hasil_tahap5'):
    ids = [b['id'] for b in catalog['bingkai']]
    if not ids:
        raise ValueError('Katalog kosong.')
    idx = ids.index(frame_id) if frame_id else 0
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError('Kamera tidak bisa dibuka. Tutup aplikasi lain atau coba --nomor-kamera 1.')
    smooth, skala, geser, cache, fps, t_prev = Smoother(), 1.0, 0.0, {}, 0.0, time.time()
    print('n/p: ganti bingkai | +/-: ukuran | w/s: naik/turun | c: simpan foto | q: keluar')
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.flip(img, 1)                      # seperti cermin
            lm, _, _ = detector.detect(img)
            fid = ids[idx]
            if fid not in cache:
                cache[fid] = load_frame(catalog, fid)
            view = img
            if lm is None:
                smooth.prev = None
            else:
                try:
                    geo = smooth(fit_geometry(lm, img.shape[1], img.shape[0], skala, geser))
                    view, _ = overlay_frame(img, cache[fid], geo)
                except ValueError:
                    smooth.prev = None
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            show = view.copy()
            cv2.putText(show, f'{fid} | {fps:.1f} FPS', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Virtual Try-On', show)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('n'): idx = (idx + 1) % len(ids)
            elif key == ord('p'): idx = (idx - 1) % len(ids)
            elif key in (ord('+'), ord('=')): skala = min(skala + 0.02, 1.3)
            elif key == ord('-'): skala = max(skala - 0.02, 0.7)
            elif key == ord('w'): geser -= 0.01
            elif key == ord('s'): geser += 0.01
            elif key == ord('c'):
                dst = Path(out_dir) / f'kamera_{fid}_{int(now)}.png'
                write_image(dst, view)
                print('Tersimpan:', dst, f'| skala={skala:.2f} geser_y={geser:.2f}')
            if cv2.getWindowProperty('Virtual Try-On', cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description='Virtual try-on kacamata')
    ap.add_argument('--katalog', default='katalog/catalog_frames.json')
    ap.add_argument('--id', help='ID bingkai, mis. round-001')
    ap.add_argument('--daftar', action='store_true', help='tampilkan ID bingkai')
    ap.add_argument('--foto', help='path foto wajah')
    ap.add_argument('--kamera', action='store_true')
    ap.add_argument('--nomor-kamera', type=int, default=0)
    ap.add_argument('--hasil', default='hasil_tahap5/tryon.png')
    ap.add_argument('--skala', type=float, default=1.0)
    ap.add_argument('--geser-y', type=float, default=0.0)
    args = ap.parse_args()
    catalog = load_catalog(args.katalog)
    if args.daftar:
        for b in catalog['bingkai']:
            print(f"{b['id']:18s} {b['nama']}")
    elif args.kamera:
        run_camera(catalog, FaceDetector(), args.id, args.nomor_kamera)
    elif args.foto and args.id:
        out, geo = try_on_photo(args.foto, catalog, args.id, FaceDetector(), args.skala, args.geser_y)
        write_image(args.hasil, out)
        print('Tersimpan:', args.hasil)
        for p in geo['peringatan']:
            print('Peringatan:', p)
    else:
        ap.error('pakai --daftar, --kamera, atau --foto FOTO --id ID')


if __name__ == '__main__':
    main()
