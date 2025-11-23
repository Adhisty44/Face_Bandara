import cv2
import json
import os
import numpy as np
from numpy.linalg import norm

import insightface
from insightface.app import FaceAnalysis

# Folder dasar (root project), anggap skrip dijalankan dari folder "utama"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # ...\utama\verification
BASE_DIR = os.path.dirname(BASE_DIR)  # naik satu level -> ...\utama

DB_DIR = os.path.join(BASE_DIR, "database")
EMBEDDINGS_PATH = os.path.join(DB_DIR, "embeddings.json")


# ------------------------------
# Helper untuk database embedding
# ------------------------------
def load_embeddings():
    if not os.path.exists(EMBEDDINGS_PATH):
        print("[ERROR] embeddings.json tidak ditemukan. Jalankan register_face.py dulu.")
        return []

    with open(EMBEDDINGS_PATH, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            print("[ERROR] embeddings.json kosong/korup.")
            return []

    if not isinstance(data, list):
        print("[ERROR] Format embeddings.json tidak sesuai.")
        return []

    return data


def cosine_similarity(a, b):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)

    na = norm(a)
    nb = norm(b)
    if na == 0 or nb == 0:
        return -1.0

    return float(np.dot(a, b) / (na * nb))


def find_best_match(embedding, threshold=0.35):
    """
    Cari user terbaik yang paling mirip di database.
    threshold: makin tinggi -> makin ketat.
    """
    db = load_embeddings()
    if not db:
        return None, -1.0

    best_score = -1.0
    best_user = None

    for person in db:
        db_emb = person.get("embedding", None)
        if db_emb is None:
            continue

        score = cosine_similarity(embedding, db_emb)
        if score > best_score:
            best_score = score
            best_user = person

    if best_score >= threshold:
        return best_user, best_score
    else:
        return None, best_score


# ------------------------------
# InsightFace init & capture kamera
# ------------------------------
def init_face_app():
    print("[INFO] Loading InsightFace model...")
    app = FaceAnalysis(providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("[INFO] InsightFace siap.")
    return app


def capture_face_embedding(app):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak bisa dibuka.")
        return None

    print("\n[INFO] Tekan 'c' untuk capture wajah, 'q' untuk batal.\n")
    embedding = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal membaca frame dari kamera.")
            break

        faces = app.get(frame)

        # Gambar bounding box
        for face in faces:
            box = face.bbox.astype(int)
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                "Face detected",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.putText(
            frame,
            "Press 'c' to capture, 'q' to quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Verification - Kamera", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("[INFO] Batal ambil wajah.")
            break

        if key == ord("c"):
            if len(faces) == 0:
                print("[WARN] Tidak ada wajah terdeteksi.")
                continue

            if len(faces) > 1:
                print("[WARN] Lebih dari satu wajah, pastikan hanya satu orang.")
                continue

            face = faces[0]
            embedding = face.embedding
            print(f"[INFO] Embedding captured, dimensi: {embedding.shape}")
            break

    cap.release()
    cv2.destroyAllWindows()
    return embedding


# ------------------------------
# Main: verifikasi penumpang
# ------------------------------
def verify_passenger():
    print("=== VERIFIKASI PENUMPANG (WAJAH + TIKET) ===")
    ticket_input = input("Masukkan nomor tiket: ")

    app = init_face_app()
    face_emb = capture_face_embedding(app)

    if face_emb is None:
        print("[INFO] Tidak ada embedding wajah yang diambil.")
        return

    matched_user, score = find_best_match(face_emb)

    if matched_user is None:
        print("\n[RESULT] ❌ Wajah tidak dikenali di database.")
        print(f"[INFO] Similarity tertinggi: {score:.4f}")
        return

    print(f"\n[INFO] Wajah terdeteksi sebagai: {matched_user['name']}")
    print(f"[INFO] ID        : {matched_user['id_number']}")
    print(f"[INFO] Tiket DB  : {matched_user['ticket_number']}")
    print(f"[INFO] Similarity: {score:.4f}")
    print(f"[INFO] Tiket Input: {ticket_input}")

    if matched_user["ticket_number"] == ticket_input:
        print("\n[RESULT] ✅ VERIFIKASI BERHASIL — Wajah cocok dengan tiket.")
        # Di sini nanti bisa simulasi buka gate, misalnya:
        # open_gate()
    else:
        print("\n[RESULT] ❌ VERIFIKASI GAGAL — Tiket tidak cocok dengan identitas wajah.")


if __name__ == "__main__":
    verify_passenger()
