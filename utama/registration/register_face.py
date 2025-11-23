import cv2
import insightface
from insightface.app import FaceAnalysis
import numpy as np
import json
import os

# ------------------------------
# Konfigurasi path database
# ------------------------------
DB_DIR = "database"
DB_PATH = os.path.join(DB_DIR, "embeddings.json")


def ensure_db():
    """Pastikan folder dan file database ada."""
    if not os.path.exists(DB_DIR):
        os.makedirs(DB_DIR)

    if not os.path.exists(DB_PATH):
        with open(DB_PATH, "w") as f:
            json.dump([], f)


def load_db():
    """Load database embedding dari file JSON."""
    ensure_db()
    with open(DB_PATH, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            data = []
    return data


def save_db(data):
    """Simpan database embedding ke file JSON."""
    with open(DB_PATH, "w") as f:
        json.dump(data, f, indent=2)


def add_new_passenger(name, id_number, ticket_number, embedding):
    """Tambah data penumpang baru ke database."""
    db = load_db()

    record = {
        "name": name,
        "id_number": id_number,
        "ticket_number": ticket_number,
        "embedding": embedding.tolist(),  # numpy array -> list agar bisa di-JSON
    }

    db.append(record)
    save_db(db)
    print(f"[INFO] Data penumpang {name} dengan tiket {ticket_number} tersimpan.")


def init_face_app():
    """Inisialisasi InsightFace FaceAnalysis."""
    print("[INFO] Loading face recognition model (InsightFace)...")
    app = FaceAnalysis(
        providers=["CPUExecutionProvider"]  # pakai CPU dulu
    )
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("[INFO] Model loaded.")
    return app


def register_face():
    # 1. Input data penumpang
    print("=== REGISTRASI WAJAH PENUMPANG ===")
    name = input("Nama penumpang        : ")
    id_number = input("Nomor identitas (KTP/Paspor): ")
    ticket_number = input("Nomor tiket           : ")

    # 2. Inisialisasi model InsightFace
    app = init_face_app()

    # 3. Buka kamera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak bisa dibuka.")
        return

    print("\n[INFO] Tekan 'c' untuk capture wajah, 'q' untuk keluar tanpa menyimpan.\n")

    captured_embedding = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal membaca frame dari kamera.")
            break

        # InsightFace expect BGR image (OpenCV default sudah BGR)
        faces = app.get(frame)

        # Gambar bounding box kalau ada wajah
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

        cv2.imshow("Registration - Kamera", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("[INFO] Keluar tanpa menyimpan.")
            break

        if key == ord("c"):
            if len(faces) == 0:
                print("[WARN] Tidak ada wajah terdeteksi, coba lagi.")
                continue

            if len(faces) > 1:
                print("[WARN] Lebih dari satu wajah terdeteksi, pastikan hanya satu orang di depan kamera.")
                continue

            # Ambil wajah pertama
            face = faces[0]
            embedding = face.embedding  # numpy array
            print(f"[INFO] Embedding captured, dimensi: {embedding.shape}")

            captured_embedding = embedding
            break

    cap.release()
    cv2.destroyAllWindows()

    # 4. Simpan ke database jika sudah capture
    if captured_embedding is not None:
        add_new_passenger(name, id_number, ticket_number, captured_embedding)
        print("[INFO] Registrasi wajah selesai.")
    else:
        print("[INFO] Tidak ada embedding yang disimpan.")


if __name__ == "__main__":
    register_face()