import os
import json
import numpy as np
from numpy.linalg import norm

import streamlit as st
from PIL import Image

import insightface
from insightface.app import FaceAnalysis


# =========================
# PATH DATABASE
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # .../utama
DB_DIR = os.path.join(BASE_DIR, "database")
EMBEDDINGS_PATH = os.path.join(DB_DIR, "embeddings.json")
PASSENGERS_PATH = os.path.join(DB_DIR, "passengers.json")


def ensure_db():
    if not os.path.exists(DB_DIR):
        os.makedirs(DB_DIR)
    if not os.path.exists(EMBEDDINGS_PATH):
        with open(EMBEDDINGS_PATH, "w") as f:
            json.dump([], f)
    if not os.path.exists(PASSENGERS_PATH):
        with open(PASSENGERS_PATH, "w") as f:
            json.dump([], f)


def load_json(path):
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# =========================
# FACE MODEL (InsightFace)
# =========================
@st.cache_resource
def load_face_model():
    app = FaceAnalysis(providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def image_to_bgr(img: Image.Image):
    """PIL Image (RGB) -> numpy BGR (buat InsightFace)."""
    rgb = np.array(img)  # H, W, 3 (RGB)
    bgr = rgb[:, :, ::-1]  # balik channel
    return bgr


def cosine_similarity(a, b):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    na = norm(a)
    nb = norm(b)
    if na == 0 or nb == 0:
        return -1.0
    return float(np.dot(a, b) / (na * nb))


def find_best_match(embedding, threshold=0.35):
    db = load_json(EMBEDDINGS_PATH)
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


# =========================
# STREAMLIT UI
# =========================
def page_registration(face_app):
    st.header("📝 Registrasi Penumpang")

    ensure_db()

    with st.form("register_form"):
        name = st.text_input("Nama Penumpang")
        id_number = st.text_input("Nomor Identitas (KTP/Paspor)")
        ticket_number = st.text_input("Nomor Tiket")

        captured_image = st.camera_input("Ambil foto wajah penumpang")

        submitted = st.form_submit_button("Simpan Registrasi")

    if submitted:
        if not (name and id_number and ticket_number):
            st.error("Harap isi semua data penumpang.")
            return

        if captured_image is None:
            st.error("Harap ambil foto wajah dulu.")
            return

        # Proses gambar jadi embedding
        pil_img = Image.open(captured_image)
        bgr = image_to_bgr(pil_img)
        faces = face_app.get(bgr)

        if len(faces) == 0:
            st.error("Tidak ada wajah terdeteksi. Coba ambil foto lagi.")
            return
        if len(faces) > 1:
            st.error("Terdeteksi lebih dari satu wajah. Harap hanya satu orang di dalam frame.")
            return

        face = faces[0]
        embedding = face.embedding  # numpy array

        # Simpan ke passengers.json
        passengers = load_json(PASSENGERS_PATH)
        passengers.append({
            "name": name,
            "id_number": id_number,
            "ticket_number": ticket_number
        })
        save_json(PASSENGERS_PATH, passengers)

        # Simpan ke embeddings.json
        embeddings = load_json(EMBEDDINGS_PATH)
        embeddings.append({
            "name": name,
            "id_number": id_number,
            "ticket_number": ticket_number,
            "embedding": embedding.tolist()
        })
        save_json(EMBEDDINGS_PATH, embeddings)

        st.success(f"Registrasi berhasil untuk {name} (Tiket: {ticket_number})")
        st.json({
            "name": name,
            "id_number": id_number,
            "ticket_number": ticket_number
        })


def page_verification(face_app):
    st.header("🛂 Verifikasi Penumpang (Wajah + Tiket)")

    ensure_db()

    ticket_input = st.text_input("Masukkan Nomor Tiket")

    captured_image = st.camera_input("Scan wajah penumpang untuk verifikasi")

    if st.button("Verifikasi"):
        if not ticket_input:
            st.error("Masukkan nomor tiket dulu.")
            return

        if captured_image is None:
            st.error("Ambil foto wajah dulu.")
            return

        pil_img = Image.open(captured_image)
        bgr = image_to_bgr(pil_img)
        faces = face_app.get(bgr)

        if len(faces) == 0:
            st.error("Tidak ada wajah terdeteksi.")
            return
        if len(faces) > 1:
            st.error("Lebih dari satu wajah terdeteksi. Harap hanya satu orang di frame.")
            return

        face = faces[0]
        embedding = face.embedding

        matched_user, score = find_best_match(embedding)

        if matched_user is None:
            st.error(f"Wajah tidak dikenali di database. Similarity tertinggi: {score:.4f}")
            return

        st.write("### Data dari Database:")
        st.json({
            "name": matched_user["name"],
            "id_number": matched_user["id_number"],
            "ticket_number": matched_user["ticket_number"],
            "similarity": score
        })

        if matched_user["ticket_number"] == ticket_input:
            st.success("✅ VERIFIKASI BERHASIL — Wajah cocok dengan tiket. (Gate Open)")
        else:
            st.error("❌ VERIFIKASI GAGAL — Tiket tidak cocok dengan identitas wajah.")


def main():
    st.set_page_config(page_title="Face Gate Bandara", page_icon="✈️", layout="centered")

    st.title("✈️ Face Gate Bandara")
    st.caption("Face Recognition + Ticket Matching menggunakan InsightFace")

    face_app = load_face_model()

    menu = st.sidebar.radio(
        "Menu",
        ["Registrasi Penumpang", "Verifikasi Penumpang"]
    )

    if menu == "Registrasi Penumpang":
        page_registration(face_app)
    else:
        page_verification(face_app)


if __name__ == "__main__":
    main()
