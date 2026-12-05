import math
import numpy as np

# indeks landmark MediaPipe Face Mesh
TOP, CHIN = 10, 152
EYE_R, EYE_L = 33, 263            # sudut luar mata
CHEEK = (234, 454)                # lebar pipi / wajah
TEMPLE = (127, 356)               # lebar pelipis
FOREHEAD = (54, 284)              # lebar dahi
JAW = (172, 397)                  # sudut rahang
LOWER_JAW = (150, 379)
CHIN_W = (148, 377)
NOSE_BRIDGE, NOSE_BASE = 168, 2
FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
             152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]

RATIO_COLS = ['r_panjang_pipi', 'r_dahi_pipi', 'r_rahang_pipi', 'r_rahang_dahi',
              'r_pelipis_pipi', 'r_rahangbawah_pipi', 'r_dagu_pipi', 'r_dagu_rahang',
              'r_wajahbawah', 'r_wajahatas', 'sudut_rahang', 'sudut_dagu']
CONTOUR_COLS = [f'k{axis}{i:02d}' for i in range(len(FACE_OVAL)) for axis in 'xy']

def aligned_points(landmarks, width, height):
    """Landmark ternormalisasi -> piksel, lalu diputar sehingga garis mata mendatar."""
    pts = np.array([[p.x * width, p.y * height] for p in landmarks], dtype=np.float64)
    dx, dy = pts[EYE_L] - pts[EYE_R]
    a = -math.atan2(dy, dx)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    center = (pts[EYE_L] + pts[EYE_R]) / 2
    return (pts - center) @ rot.T + center

def _angle(a, vertex, b):
    u, v = a - vertex, b - vertex
    c = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return math.degrees(math.acos(float(np.clip(c, -1, 1))))

def extract_features(landmarks, width, height):
    p = aligned_points(landmarks, width, height)
    dist = lambda i, j: float(np.linalg.norm(p[i] - p[j]))
    length, cheek = dist(TOP, CHIN), dist(*CHEEK)
    f = {
        'r_panjang_pipi': length / cheek,
        'r_dahi_pipi': dist(*FOREHEAD) / cheek,
        'r_rahang_pipi': dist(*JAW) / cheek,
        'r_rahang_dahi': dist(*JAW) / dist(*FOREHEAD),
        'r_pelipis_pipi': dist(*TEMPLE) / cheek,
        'r_rahangbawah_pipi': dist(*LOWER_JAW) / cheek,
        'r_dagu_pipi': dist(*CHIN_W) / cheek,
        'r_dagu_rahang': dist(*CHIN_W) / dist(*JAW),
        'r_wajahbawah': dist(NOSE_BASE, CHIN) / length,
        'r_wajahatas': dist(TOP, NOSE_BRIDGE) / length,
        'sudut_rahang': (_angle(p[CHEEK[0]], p[JAW[0]], p[CHIN]) +
                         _angle(p[CHEEK[1]], p[JAW[1]], p[CHIN])) / 2,
        'sudut_dagu': _angle(p[JAW[0]], p[CHIN], p[JAW[1]]),
    }
    # bentuk kontur wajah: berpusat di tengah, diskalakan terhadap lebar pipi
    contour = (p[FACE_OVAL] - p[FACE_OVAL].mean(axis=0)) / cheek
    f.update(zip(CONTOUR_COLS, contour.flatten().tolist()))
    return f
