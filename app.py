import csv
import io
import json
import math
import os
import re
import time
import uuid

from concurrent.futures import ThreadPoolExecutor

import google.generativeai as genai
import requests
from dotenv import load_dotenv
from flask import (Flask, flash, jsonify, make_response, redirect,
                   render_template, request, session, url_for)
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.pool import NullPool

# .env harus dimuat paling awal supaya semua konfigurasi di bawah terbaca
load_dotenv()

APP_NAME = "Cari Rumah Sakit"  # ganti di sini jika nama aplikasi diubah

COMPANY = "Mirota"  # tampil di footer

# Vercel menyajikan file statis dari folder `public/` (CDN). Dengan pengaturan ini,
# url_for('static', filename='logo.png') menghasilkan '/logo.png' baik di lokal maupun di Vercel.
app = Flask(__name__, static_folder="public", static_url_path="")


@app.context_processor
def inject_branding():
    """Nama aplikasi & perusahaan tersedia di semua template: {{ app_name }}, {{ company }}."""
    return {"app_name": APP_NAME, "company": COMPANY}


app.secret_key = os.getenv("FLASK_SECRET_KEY", "ganti_dengan_kunci_rahasia_di_env")

SERPAPI_KEY = os.getenv("SERPAPI_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# --------------------------------------------
# Database SQLite: daftar rumah sakit yang disimpan tim sales
# (tanpa login, memakai cookie anonim)
# --------------------------------------------
# Di Vercel: isi DATABASE_URL (Postgres, mis. Neon/Supabase). Lokal: otomatis SQLite.
DATABASE_URL = os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL")
if not DATABASE_URL:
    if os.getenv("VERCEL"):
        # Filesystem Vercel read-only kecuali /tmp. Ini hanya penyelamat agar situs tidak crash;
        # data di sini TIDAK permanen. Isi DATABASE_URL di Settings -> Environment Variables.
        print("PERINGATAN: DATABASE_URL belum diatur, memakai SQLite sementara di /tmp.")
        DATABASE_URL = "sqlite:////tmp/travelinsight.db"
    else:
        DATABASE_URL = "sqlite:///travelinsight.db"
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)
app.config["SQLALCHEMY_DATABASE_URI"] = DATABASE_URL
if DATABASE_URL.startswith("postgresql"):
    # Serverless: jangan menahan koneksi antar-request
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"poolclass": NullPool}
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)


class Favorite(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    guest_token = db.Column(db.String(100), nullable=False)
    place_name = db.Column(db.String(250), nullable=False)  # nama rumah sakit
    address = db.Column(db.Text, nullable=True)
    rating = db.Column(db.Float, nullable=True)
    image_url = db.Column(db.Text, nullable=True)
    kota = db.Column(db.String(100), nullable=True)
    # Kolom tambahan untuk kebutuhan sales.
    # CATATAN: jika travelinsight.db lama sudah ada, hapus file-nya (folder instance/)
    # agar tabel dibuat ulang dengan kolom baru ini.
    phone = db.Column(db.String(50), nullable=True)
    website = db.Column(db.Text, nullable=True)
    jenis = db.Column(db.String(150), nullable=True)
    catatan = db.Column(db.Text, nullable=True)


# --------------------------------------------
# Gemini AI
# --------------------------------------------
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.5-flash")

# Cache sementara di server
CACHE_TTL = 60 * 30  # 30 menit
PER_PAGE = 9        # jumlah rumah sakit per halaman pencarian


class SearchCache(db.Model):
    """Cache hasil pencarian di database (serverless tidak punya memori bersama antar-request)."""
    id = db.Column(db.String(40), primary_key=True)
    kota = db.Column(db.String(100), index=True)
    created = db.Column(db.Float, index=True)
    results = db.Column(db.Text)  # JSON
    cuaca = db.Column(db.Text)    # JSON


def migrate_favorite_columns():
    """Tambah kolom baru ke tabel `favorite` jika database lama masih dipakai."""
    from sqlalchemy import inspect, text
    insp = inspect(db.engine)
    if "favorite" not in insp.get_table_names():
        return
    ada = {c["name"] for c in insp.get_columns("favorite")}
    for kolom in ("phone", "website", "jenis", "catatan"):
        if kolom not in ada:
            db.session.execute(text(f"ALTER TABLE favorite ADD COLUMN {kolom} TEXT"))
    db.session.commit()


try:
    with app.app_context():
        db.create_all()
        migrate_favorite_columns()
except Exception as e:  # jangan sampai seluruh situs mati bila DB sesaat tidak terjangkau
    print(f"Inisialisasi database gagal: {e}")


PLACEHOLDER_IMG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='800' height='600'>"
    "<rect width='100%25' height='100%25' fill='%23e5e7eb'/>"
    "<text x='50%25' y='50%25' fill='%236b7280' font-size='32' text-anchor='middle'>"
    "Gambar tidak tersedia</text></svg>"
)


def format_tel(phone):
    """Ubah nomor lokal Indonesia ke format tel: internasional (+62...)."""
    if not phone:
        return None
    digits = re.sub(r"[^\d+]", "", phone)
    if digits.startswith("+"):
        return digits
    if digits.startswith("0"):
        return "+62" + digits[1:]
    if digits.startswith("62"):
        return "+" + digits
    return digits


def cleanup_cache():
    db.session.query(SearchCache).filter(SearchCache.created < time.time() - CACHE_TTL).delete()
    db.session.commit()


def save_cache(kota, daftar, cuaca):
    cache_id = str(uuid.uuid4())
    db.session.add(SearchCache(
        id=cache_id, kota=kota, created=time.time(),
        results=json.dumps(daftar), cuaca=json.dumps(cuaca) if cuaca else None,
    ))
    db.session.commit()
    return cache_id


def get_cache(cache_id=None, kota=None):
    """Ambil cache yang belum kedaluwarsa: cocokkan kota dulu (jika ada), lalu cache_id."""
    batas = time.time() - CACHE_TTL
    q = SearchCache.query.filter(SearchCache.created >= batas)
    row = None
    if kota:
        row = q.filter(db.func.lower(SearchCache.kota) == kota.lower()).order_by(SearchCache.created.desc()).first()
    if not row and cache_id:
        row = q.filter(SearchCache.id == cache_id).first()
    if not row:
        return None
    return {"kota": row.kota, "results": json.loads(row.results),
            "cuaca": json.loads(row.cuaca) if row.cuaca else None}


# --------------------------------------------
# Pencarian rumah sakit (SerpAPI Google Maps)
# --------------------------------------------
def _ambil_halaman(kota, p):
    r = requests.get("https://serpapi.com/search.json", params={
        "engine": "google_maps", "q": f"rumah sakit di {kota}", "type": "search",
        "hl": "id", "start": p * 20, "api_key": SERPAPI_KEY,
    }, timeout=20)
    r.raise_for_status()
    return r.json().get("local_results", [])


def cari_rumah_sakit_by_city(kota, halaman=2):
    """Ambil rumah sakit di sebuah kota. Satu halaman SerpAPI ~20 hasil (1 kredit/halaman).
    Halaman diambil paralel agar cukup cepat untuk batas waktu serverless."""
    with ThreadPoolExecutor(max_workers=halaman) as ex:
        semua = list(ex.map(lambda p: _ambil_halaman(kota, p), range(halaman)))
    hasil, terlihat = [], set()
    for data in semua:
        for item in data:
            kunci = item.get("place_id") or item.get("title")
            if kunci in terlihat:
                continue
            terlihat.add(kunci)
            hasil.append(item)
    return hasil


def get_weather_by_city(kota):
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"q": kota, "appid": OPENWEATHER_API_KEY, "units": "metric", "lang": "id"}
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        return {
            "suhu": data["main"]["temp"],
            "deskripsi": data["weather"][0]["description"].title(),
            "ikon": data["weather"][0]["icon"],
            "kelembapan": data["main"]["humidity"],
        }
    except Exception as e:
        print(f"Gagal mengambil data cuaca: {e}")
        return None


def _num(v):
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def parse_hasil(hasil):
    # Urutkan: rating tertinggi dulu, lalu jumlah ulasan terbanyak.
    # Pengurutan dilakukan SEBELUM id dibuat agar id = posisi di cache (dipakai halaman detail).
    hasil = sorted(hasil, key=lambda x: (_num(x.get("rating")),
                                         _num(x.get("reviews") or x.get("user_reviews_total"))),
                   reverse=True)
    daftar = []
    for i, item in enumerate(hasil):
        raw_thumb = item.get("thumbnail") or PLACEHOLDER_IMG
        thumb = raw_thumb
        if "googleusercontent.com" in raw_thumb and "=" in raw_thumb:
            thumb = raw_thumb.split("=")[0] + "=w1080-h720-k-no"

        nama = item.get("title", "Nama tidak tersedia")
        try:
            rating = float(item.get("rating") or 0.0)
        except (TypeError, ValueError):
            rating = 0.0
        try:
            ulasan = int(item.get("reviews") or item.get("user_reviews_total") or 0)
        except (TypeError, ValueError):
            ulasan = 0

        jenis = item.get("type") or (item.get("types") or [None])[0] or "Rumah Sakit"
        daftar.append({
            "id": i,
            "name": nama,
            "address": item.get("address", "Alamat tidak tersedia"),
            "phone": item.get("phone"),
            "phone_tel": format_tel(item.get("phone")),
            "website": item.get("website"),
            "type": jenis,
            "hours": item.get("hours") or item.get("operating_hours"),
            "rating": rating,
            "reviews_count": ulasan,
            "thumbnail": thumb,
            "description": item.get("snippet") or jenis,
            "maps_link": item.get("link")
            or f"https://www.google.com/maps/search/?api=1&query={requests.utils.quote(nama)}",
        })
    return daftar


def ambil_top10(daftar):
    top10 = daftar[:10]  # daftar sudah terurut rating -> ulasan
    return [t["name"] for t in top10], [t["rating"] for t in top10]


def render_index(daftar, kota, cuaca, page=1, q=""):
    labels, values = ambil_top10(daftar)  # grafik selalu dari seluruh hasil

    tampil = daftar
    if q:
        kata = q.lower()
        tampil = [t for t in daftar if kata in f"{t['name']} {t['type']} {t['address']}".lower()]

    total = len(tampil)
    total_pages = max(1, math.ceil(total / PER_PAGE))
    page = min(max(page, 1), total_pages)
    awal = (page - 1) * PER_PAGE
    items = tampil[awal:awal + PER_PAGE]

    # NOTE: nama variabel `tempat_wisata` dipertahankan agar template lama tetap jalan.
    return render_template(
        "index.html",
        tempat_wisata=items,
        kota=kota,
        cuaca=cuaca,
        chart_labels=labels,
        chart_values=values,
        total=total,            # jumlah hasil setelah filter
        total_all=len(daftar),  # jumlah seluruh hasil
        page=page,
        total_pages=total_pages,
        q=q,
        awal=awal + 1 if total else 0,
        akhir=awal + len(items),
        active_page="search",
    )


# ====================================================
# Routes
# ====================================================
@app.route("/")
def root():
    return redirect(url_for("index"))


@app.route("/home")
def index():
    return render_template("home.html", active_page="home")


@app.route("/search", methods=["GET", "POST"])
def search():
    query_kota = request.args.get("kota", "").strip()

    if request.method == "POST":
        kota = request.form.get("kota", "").strip()
        if not kota:
            return render_template("index.html", pesan="Masukkan nama kota terlebih dahulu.", active_page="search")

        try:
            hasil = cari_rumah_sakit_by_city(kota)
        except Exception as e:
            return render_template("index.html", pesan=f"Gagal mengambil data rumah sakit: {e}", active_page="search")
        cuaca = get_weather_by_city(kota)  # tidak fatal bila gagal

        if not hasil:
            return render_template("index.html", pesan=f"Tidak ditemukan rumah sakit untuk kota '{kota}'.", active_page="search")

        daftar = parse_hasil(hasil)

        cleanup_cache()
        cache_id = save_cache(kota, daftar, cuaca)
        session["cache_id"] = cache_id
        session["last_kota"] = kota
        return redirect(url_for("search", kota=kota))

    # GET: ambil dari cache
    data = get_cache(session.get("cache_id"), query_kota or None)
    if data:
        page = request.args.get("page", 1, type=int)
        q = request.args.get("q", "").strip()
        return render_index(data["results"], data["kota"], data.get("cuaca"), page, q)

    return render_template("index.html", active_page="search")


@app.route("/export/csv")
def export_csv():
    """Unduh hasil pencarian terakhir sebagai CSV (bisa dibuka di Excel)."""
    data = get_cache(session.get("cache_id"))
    if not data:
        flash("Belum ada hasil pencarian untuk diunduh. Cari kota terlebih dahulu.", "info")
        return redirect(url_for("search"))

    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Nama Rumah Sakit", "Jenis", "Alamat", "Telepon", "Website",
                "Rating", "Jumlah Ulasan", "Link Google Maps", "Kota"])
    for t in data["results"]:
        w.writerow([t["name"], t["type"], t["address"], t["phone"] or "", t["website"] or "",
                    t["rating"], t["reviews_count"], t["maps_link"], data["kota"]])

    resp = make_response("﻿" + out.getvalue())  # BOM agar Excel membaca UTF-8
    resp.headers["Content-Type"] = "text/csv; charset=utf-8"
    nama_file = re.sub(r"[^\w\-]+", "_", data["kota"]) or "hasil"
    resp.headers["Content-Disposition"] = f"attachment; filename=rumah_sakit_{nama_file}.csv"
    return resp


# ====================================================
# Chatbot Gemini
# ====================================================
@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    user_message = (payload.get("message") or "").strip()
    if not user_message:
        return jsonify({"error": "Pesan kosong"}), 400

    kota = session.get("last_kota", "Belum ada kota yang dicari")
    data_cache = get_cache(session.get("cache_id"))

    konteks_rs = "Belum ada data rumah sakit."
    konteks_cuaca = "Belum ada data cuaca."

    if data_cache:
        teratas = data_cache["results"][:5]
        konteks_rs = "; ".join(
            f"{w['name']} (Rating: {w['rating']}, {w['reviews_count']} ulasan, Jenis: {w['type']}, "
            f"Telp: {w['phone'] or '-'})" for w in teratas
        )
        if data_cache.get("cuaca"):
            c = data_cache["cuaca"]
            konteks_cuaca = f"{c['deskripsi']}, Suhu: {c['suhu']}°C, Kelembapan: {c['kelembapan']}%."

    system_prompt = f"""
    Kamu adalah asisten AI ramah untuk aplikasi pencarian dan pendataan rumah sakit bernama {APP_NAME},
    yang digunakan tim sales untuk mencari rumah sakit berdasarkan kota.
    Saat ini pengguna sedang melihat data rumah sakit di kota: {kota}.

    Konteks sistem saat ini:
    - Cuaca di {kota}: {konteks_cuaca}
    - 5 Rumah Sakit Teratas (berdasarkan rating): {konteks_rs}

    ATURAN PENTING YANG WAJIB KAMU PATUHI:
    1. Tugasmu HANYA menjawab pertanyaan seputar rumah sakit dan fasilitas kesehatan, jenis rumah sakit/layanan,
    membandingkan rumah sakit dari data konteks, tips menyusun kunjungan/rute sales ke rumah sakit,
    serta cuaca atau perjalanan menuju rumah sakit.
    2. KAMU BUKAN DOKTER. Jangan memberikan diagnosis, resep, atau dosis obat. Jika pengguna menanyakan keluhan medis,
    sarankan dengan ramah untuk berkonsultasi langsung dengan dokter atau tenaga medis.
    3. JIKA pengguna menggambarkan kondisi darurat (nyeri dada, sesak napas berat, pingsan, perdarahan hebat, kecelakaan),
    segera sarankan menghubungi 112 atau langsung menuju IGD rumah sakit terdekat.
    4. JIKA pengguna bertanya di luar topik rumah sakit/kesehatan (misalnya: coding, matematika, politik, dll),
    KAMU WAJIB MENOLAKNYA dengan ramah.
    5. Contoh penolakan: "Maaf ya, aku asisten pencarian rumah sakit {APP_NAME}. Aku cuma bisa bantu seputar rumah sakit,
    layanan kesehatan, atau rute menuju rumah sakit. Ada yang ingin kamu tanyakan?"
    6. Gunakan informasi konteks di atas jika relevan; jangan mengarang data (jam buka, dokter, biaya, nama PIC,
    kebutuhan alat) yang tidak ada di konteks.
    Jawablah dengan ringkas, informatif, dan menggunakan bahasa Indonesia yang santai tapi sopan.
    """

    try:
        full_prompt = f"{system_prompt}\n\nPertanyaan Pengguna: {user_message}"
        response = model.generate_content(full_prompt)
        return jsonify({"response": response.text})
    except Exception as e:
        print(f"Gemini Error: {e}")
        return jsonify({"response": "Maaf, sistem AI sedang bermasalah atau sibuk. Coba beberapa saat lagi ya!"}), 500


# ====================================================
# Detail Rumah Sakit
# ====================================================
@app.route("/detail/<int:id>")
def detail(id):
    kota = request.args.get("kota") or session.get("last_kota")
    tempat = None
    cuaca = None

    data = get_cache(session.get("cache_id")) or get_cache(None, request.args.get("kota"))
    if data:
        if 0 <= id < len(data["results"]):
            tempat = data["results"][id]
            kota = data["kota"]
            cuaca = data.get("cuaca")

    if not tempat:
        return render_template("detail.html", pesan="Data tidak ditemukan.", active_page="search")

    if not cuaca and kota:
        cuaca = get_weather_by_city(kota)

    # `tempat` = data rumah sakit (nama variabel dipertahankan untuk template)
    return render_template("detail.html", tempat=tempat, kota=kota, cuaca=cuaca,
                           page=request.args.get("page", 1, type=int), active_page="search")


@app.route("/about")
def about():
    return render_template("about.html", active_page="about")


# --------------------------------------------
# Daftar rumah sakit tersimpan (SQLite)
# --------------------------------------------
def get_or_create_guest_token():
    return request.cookies.get("guest_token") or str(uuid.uuid4())


@app.route("/favorite/add", methods=["POST"])
def add_favorite():
    token = get_or_create_guest_token()

    place_name = (request.form.get("place_name") or "").strip()
    kota = request.form.get("kota")

    # Cegah duplikat per nama + kota (nama RS yang sama bisa ada di kota lain)
    existing = Favorite.query.filter_by(guest_token=token, place_name=place_name, kota=kota).first()
    if place_name and not existing:
        db.session.add(Favorite(
            guest_token=token,
            place_name=place_name,
            address=request.form.get("address"),
            rating=request.form.get("rating", type=float),
            image_url=request.form.get("image_url"),
            kota=kota,
            phone=request.form.get("phone"),
            website=request.form.get("website"),
            jenis=request.form.get("jenis"),
        ))
        db.session.commit()
        flash(f"'{place_name}' berhasil disimpan ke daftar.", "success")
    else:
        flash(f"'{place_name}' sudah ada di daftar tersimpan.", "info")

    response = make_response(redirect(request.referrer or url_for("index")))
    response.set_cookie("guest_token", token, max_age=60 * 60 * 24 * 365, httponly=True, samesite="Lax")
    return response


@app.route("/favorites")
def show_favorites():
    token = request.cookies.get("guest_token")
    favorites_list = Favorite.query.filter_by(guest_token=token).all() if token else []
    return render_template("favorites.html", favorites=favorites_list, active_page="favorites")


@app.route("/favorites/export/csv")
def export_favorites_csv():
    """Unduh daftar rumah sakit tersimpan (termasuk catatan) sebagai CSV."""
    token = request.cookies.get("guest_token")
    items = Favorite.query.filter_by(guest_token=token).all() if token else []
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Nama Rumah Sakit", "Kota", "Jenis", "Alamat", "Telepon", "Website", "Rating", "Catatan"])
    for f in items:
        w.writerow([f.place_name, f.kota or "", f.jenis or "", f.address or "", f.phone or "",
                    f.website or "", f.rating or "", f.catatan or ""])
    resp = make_response("\ufeff" + out.getvalue())
    resp.headers["Content-Type"] = "text/csv; charset=utf-8"
    resp.headers["Content-Disposition"] = "attachment; filename=rumah_sakit_tersimpan.csv"
    return resp


@app.route("/favorite/note/<int:fav_id>", methods=["POST"])
def update_note(fav_id):
    """Simpan catatan kunjungan/prospek untuk satu rumah sakit."""
    token = request.cookies.get("guest_token")
    fav = Favorite.query.filter_by(id=fav_id, guest_token=token).first()
    if fav:
        fav.catatan = (request.form.get("catatan") or "").strip()
        db.session.commit()
        flash("Catatan berhasil disimpan.", "success")
    return redirect(url_for("show_favorites"))


@app.route("/favorite/delete/<int:fav_id>", methods=["POST"])
def delete_favorite(fav_id):
    token = request.cookies.get("guest_token")
    fav_item = Favorite.query.filter_by(id=fav_id, guest_token=token).first()
    if fav_item:
        db.session.delete(fav_item)
        db.session.commit()
        flash("Rumah sakit dihapus dari daftar tersimpan.", "warning")
    return redirect(url_for("show_favorites"))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)