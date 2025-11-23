import cv2
import json
import os
import numpy as np
from numpy.linalg import norm

import insightface
from insightface.app import FaceAnalysis

# ------------------------------
# PATH DATABASE
# ------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../utama
DB_DIR = os.path.join(BASE_DIR, "database")
EMBEDDINGS_PATH = os.path.join(DB_DIR, "embeddings.json")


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
    db = load_embeddings()
    if not db:
        return None, -1.0

    best_score = -1.0
    best_user = None

    for person in db:
        db_emb = person.get("embedding")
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


def init_face_app():
    print("[INFO] Loading InsightFace model...")
    app = FaceAnalysis(providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("[INFO] InsightFace siap.")
    return app


def live_verify():
    print("=== VERIFIKASI LIVE PENUMPANG (WAJAH + TIKET) ===")
    ticket_input = input("Masukkan nomor tiket: ")

    face_app = init_face_app()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Kamera tidak bisa dibuka.")
        return

    # Untuk menghindari hasil 'kedip' (flicker), kita minta beberapa frame berturut-turut cocok
    REQUIRED_CONSECUTIVE_MATCH = 20
    match_count = 0
    last_result_text = "Mencari wajah..."

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal membaca frame dari kamera.")
            break

        faces = face_app.get(frame)

        status_color = (0, 255, 255)  # default kuning (proses)
        gate_text = "MENUNGGU WAJAH..."

        if len(faces) == 0:
            match_count = 0
            last_result_text = "Tidak ada wajah terdeteksi"
        elif len(faces) > 1:
            match_count = 0
            last_result_text = "Lebih dari satu wajah, harap 1 orang saja"
        else:
            face = faces[0]
            box = face.bbox.astype(int)
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            embedding = face.embedding
            matched_user, score = find_best_match(embedding)

            if matched_user is None:
                match_count = 0
                last_result_text = f"Wajah tidak dikenali (sim: {score:.2f})"
            else:
                # Info user dari database
                name = matched_user["name"]
                db_ticket = matched_user["ticket_number"]

                info_text = f"{name} | DB Ticket: {db_ticket} | Input: {ticket_input} | sim: {score:.2f}"
                cv2.putText(
                    frame, info_text, (10, frame.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
                )

                if db_ticket == ticket_input:
                    match_count += 1
                    last_result_text = f"WAJAH & TIKET COCOK ({match_count}/{REQUIRED_CONSECUTIVE_MATCH})"
                else:
                    match_count = 0
                    last_result_text = "TIKET TIDAK COCOK DENGAN WAJAH"

        # Cek apakah sudah cukup banyak frame cocok berturut-turut
        if match_count >= REQUIRED_CONSECUTIVE_MATCH:
            gate_text = "GATE OPEN ✅"
            status_color = (0, 255, 0)  # hijau
        else:
            # Kalau belum match stabil
            if "TIDAK COCOK" in last_result_text or "tidak dikenali" in last_result_text.lower():
                status_color = (0, 0, 255)  # merah
                gate_text = "ACCESS DENIED ❌"

        # Tampilkan teks status di atas
        cv2.putText(
            frame, gate_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2
        )
        cv2.putText(
            frame, last_result_text, (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        cv2.putText(
            frame, "Tekan 'q' untuk keluar", (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
        )

        cv2.imshow("Live Verification - Face Gate", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Keluar dari verifikasi live.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    live_verify()