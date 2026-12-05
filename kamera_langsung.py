# Kamera langsung (real-time) untuk app.py, lewat streamlit-webrtc.
# Memakai pipeline Tahap 5 yang sama dengan `python virtual_tryon.py --kamera`:
# deteksi wajah -> fit_geometry -> Smoother -> overlay_frame.
import threading

import cv2

import virtual_tryon as vt

try:
    from streamlit_webrtc import VideoProcessorBase
except Exception:  # modul ini tetap bisa diimpor/diuji tanpa streamlit-webrtc
    VideoProcessorBase = object


class TryOnProcessor(VideoProcessorBase):
    """Satu instans per sesi kamera. recv() jalan di thread terpisah dari skrip Streamlit,
    jadi semua pengaturan dari UI lewat atur() dengan lock."""

    def __init__(self, detector=None):
        # detektor sendiri: MediaPipe mode IMAGE tidak aman dipakai bersama antar-thread
        self.detector = detector or vt.FaceDetector()
        self.smooth = vt.Smoother()
        self.ada_wajah = False
        self._lock = threading.Lock()
        self._rgba, self._skala, self._geser = None, 1.0, 0.0
        self._mentah = None

    def atur(self, rgba, skala, geser):
        """Dipanggil dari skrip Streamlit setiap rerun."""
        with self._lock:
            self._rgba, self._skala, self._geser = rgba, float(skala), float(geser)

    def frame_terakhir(self):
        """Frame mentah (BGR, sudah dicerminkan) terakhir, tanpa bingkai. None bila belum ada."""
        with self._lock:
            return None if self._mentah is None else self._mentah.copy()

    def proses(self, img):
        with self._lock:
            rgba, skala, geser = self._rgba, self._skala, self._geser
            self._mentah = img.copy()
        try:
            lm, _, _ = self.detector.detect(img)
        except Exception:
            lm = None
        self.ada_wajah = lm is not None
        view = img
        if lm is None:
            self.smooth.prev = None
            view = img.copy()
            cv2.putText(
                view,
                "Wajah tidak terdeteksi",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
        elif rgba is not None:
            try:
                geo = self.smooth(
                    vt.fit_geometry(lm, img.shape[1], img.shape[0], skala, geser)
                )
                view, _ = vt.overlay_frame(img, rgba, geo)
            except ValueError:
                self.smooth.prev = None
        return view

    def recv(self, frame):
        import av

        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)  # seperti cermin
        return av.VideoFrame.from_ndarray(self.proses(img), format="bgr24")
