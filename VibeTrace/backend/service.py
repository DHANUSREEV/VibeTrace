from __future__ import annotations

import hashlib
import json
import math
import os
from contextlib import asynccontextmanager
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Optional

import redis
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row

from .audio_model import AudioSceneModel, encode_vector, extract_audio
from .seed import PROFILES

ROOT = Path(__file__).resolve().parent.parent
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://vibetrace:vibetrace@localhost:5432/vibetrace")
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MODEL: AudioSceneModel | None = None
pool: ConnectionPool | None = None
cache: redis.Redis | None = None

LANDMARKS = {
    "temple": {"label": "Temple", "hours": [(5, 9), (17, 21)]}, "market": {"label": "Market", "hours": [(8, 22)]},
    "main_road": {"label": "Main road", "hours": [(0, 24)]}, "bus_stand": {"label": "Bus stand", "hours": [(5, 23)]},
    "school": {"label": "School", "hours": [(8, 17)]}, "hospital": {"label": "Hospital", "hours": [(0, 24)]},
    "office": {"label": "Office", "hours": [(9, 20)]}, "residential": {"label": "Residential", "hours": [(0, 24)]},
    "factory": {"label": "Factory", "hours": [(6, 22)]}, "beach": {"label": "Beach", "hours": [(6, 22)]},
    "park": {"label": "Park", "hours": [(5, 21)]}, "hill_station": {"label": "Hill station", "hours": [(0, 24)]},
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    global MODEL, pool, cache
    pool = ConnectionPool(DATABASE_URL, min_size=1, max_size=8, kwargs={"row_factory": dict_row}, open=False)
    pool.open(wait=True)
    cache = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    cache.ping()
    MODEL = AudioSceneModel()
    with pool.connection() as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("""CREATE TABLE IF NOT EXISTS tn_digipin_profiles (
            digipin_id TEXT PRIMARY KEY, city TEXT NOT NULL, lat DOUBLE PRECISION NOT NULL,
            lon DOUBLE PRECISION NOT NULL, urban_type TEXT NOT NULL, label TEXT NOT NULL,
            characteristic_sounds TEXT[] NOT NULL DEFAULT '{}', embedding vector(512), model_version TEXT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS validation_logs (
            id BIGSERIAL PRIMARY KEY, user_id TEXT, digipin_id TEXT REFERENCES tn_digipin_profiles(digipin_id),
            raw_address TEXT NOT NULL, city TEXT NOT NULL, confidence DOUBLE PRECISION NOT NULL,
            verification_method TEXT NOT NULL, audio_hash TEXT, gps_distance_meters DOUBLE PRECISION,
            scene_type TEXT, scene_confidence DOUBLE PRECISION, landmark_type TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
        conn.execute("""CREATE TABLE IF NOT EXISTS verification_confirmations (
            id BIGSERIAL PRIMARY KEY, digipin_id TEXT NOT NULL REFERENCES tn_digipin_profiles(digipin_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
        for row in PROFILES:
            digipin, city, lat, lon, kind, label, sounds = row
            conn.execute("""INSERT INTO tn_digipin_profiles(digipin_id,city,lat,lon,urban_type,label,characteristic_sounds)
                VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(digipin_id) DO NOTHING""",
                (digipin, city, lat, lon, kind, label, sounds.split(",")))
    yield
    if cache:
        cache.close()
    if pool:
        pool.close()


app = FastAPI(title="VibeTrace API", version="2.0.0", description="Audio ML + DIGIPIN k-NN verification prototype", lifespan=lifespan)


def haversine(lat1, lon1, lat2, lon2):
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((math.radians(lat2-lat1))/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(math.radians(lon2-lon1)/2)**2
    return 2*r*math.asin(math.sqrt(a))


def profile_knn(city: str, embedding, version: str, audio_hash: str):
    key = f"knn:{version}:{city.lower()}:{audio_hash}"
    cached = cache.get(key) if cache else None
    if cached:
        return json.loads(cached)
    vector = encode_vector(embedding)
    with pool.connection() as conn:
        rows = conn.execute("""SELECT p.digipin_id,p.city,p.lat,p.lon,p.urban_type,p.label,
            (p.embedding <=> %s::vector) AS cosine_distance
            FROM tn_digipin_profiles p WHERE lower(p.city)=lower(%s) AND p.embedding IS NOT NULL
            AND p.model_version=%s ORDER BY p.embedding <=> %s::vector LIMIT 4""",
            (vector, city, version, vector)).fetchall()
    result = [{**row, "similarity": max(0.0, min(1.0, 1-float(row["cosine_distance"])))} for row in rows]
    if cache:
        cache.setex(key, 300, json.dumps(result))
    return result


def nearby_profiles(city, gps_lat, gps_lon):
    with pool.connection() as conn:
        rows = conn.execute("SELECT digipin_id,city,lat,lon,urban_type,label FROM tn_digipin_profiles WHERE lower(city)=lower(%s)", (city,)).fetchall()
    for row in rows:
        row["distance"] = haversine(gps_lat, gps_lon, row["lat"], row["lon"]) if gps_lat is not None else None
        row["similarity"] = None
    return sorted(rows, key=lambda x: x["distance"] if x["distance"] is not None else 1e20)


@app.get("/api/health")
def health():
    with pool.connection() as conn:
        conn.execute("SELECT 1")
    cache.ping()
    return {"status": "ok", "database": "postgresql+pgvector", "cache": "redis", "ml_model": "loaded" if MODEL and MODEL.model else "checkpoint_missing", "embedding_mode": MODEL.version if MODEL else "unavailable"}


@app.get("/api/landmarks")
def landmarks():
    return [{"id": key, "label": item["label"]} for key, item in LANDMARKS.items()]


@app.post("/api/verify_tn_address")
async def verify_tn_address(
    user_id: str = Form("demo-user"), raw_address: str = Form(...), city: str = Form(...),
    pincode: str = Form(""), landmark_type: str = Form("residential"),
    gps_lat: Optional[float] = Form(None), gps_lon: Optional[float] = Form(None),
    current_hour: Optional[int] = Form(None), audio: Optional[UploadFile] = File(None),
):
    if landmark_type not in LANDMARKS:
        raise HTTPException(422, "Unknown landmark category")
    if not raw_address.strip() or len(raw_address) > 500:
        raise HTTPException(422, "Enter an address up to 500 characters")
    if (gps_lat is None) != (gps_lon is None) or (gps_lat is not None and not (-90 <= gps_lat <= 90 and -180 <= gps_lon <= 180)):
        raise HTTPException(422, "Provide valid latitude and longitude together")
    audio_bytes = await audio.read() if audio else b""
    if len(audio_bytes) > 12 * 1024 * 1024:
        raise HTTPException(413, "Audio file must be 12 MB or smaller")
    features = spectral = metrics = prediction = None
    if audio_bytes:
        try:
            features, spectral, metrics = extract_audio(audio_bytes)
        except Exception as exc:
            raise HTTPException(422, f"Could not decode audio: {exc}") from exc
        if not 2 <= metrics["duration"] <= 60:
            raise HTTPException(422, "Recording must be between 2 and 60 seconds")
        prediction = MODEL.infer(features, spectral)
    audio_hash = hashlib.sha256(audio_bytes).hexdigest() if audio_bytes else None
    hour = datetime.now(ZoneInfo("Asia/Kolkata")).hour if current_hour is None else max(0, min(23, current_hour))
    active = any(start <= hour < end for start, end in LANDMARKS[landmark_type]["hours"])
    knn = profile_knn(city, prediction["embedding"], prediction["model_version"], audio_hash) if prediction else []
    gps = nearby_profiles(city, gps_lat, gps_lon) if gps_lat is not None else []
    by_id = {p["digipin_id"]: p for p in knn}
    for profile in gps:
        current = by_id.get(profile["digipin_id"], profile)
        current["distance"] = profile["distance"]
        by_id[profile["digipin_id"]] = current
    candidates = list(by_id.values())
    for c in candidates:
        sound_score = c.get("similarity") or 0.0
        gps_score = max(0, 1-c["distance"]/500) if c.get("distance") is not None else 0.0
        scene_match = prediction and prediction["scene"] == landmark_type
        time_score = 1.0 if active else 0.0
        c["confidence"] = min(0.99, 0.60*sound_score + 0.25*gps_score + 0.10*time_score + 0.05*bool(scene_match))
    candidates.sort(key=lambda x: x["confidence"], reverse=True)
    best = candidates[0] if candidates else None
    gps_verified = bool(best and best.get("distance") is not None and best["distance"] <= 100)
    sound_verified = bool(best and MODEL.model and prediction and prediction["scene"] == landmark_type and prediction["scene_confidence"] >= .75 and best.get("similarity", 0) >= .85 and active)
    if gps_verified or sound_verified:
        status = "verified"
        method = "sound+gps" if gps_verified and sound_verified else "gps" if gps_verified else "sound+knn"
        confidence = max(best["confidence"], .82 if gps_verified else .85)
    else:
        status = "candidates" if best else "retry"
        method = "candidates"
        confidence = best["confidence"] if best else 0.0
    scene = prediction["scene"] if prediction else None
    with pool.connection() as conn:
        if best:
            conn.execute("""INSERT INTO validation_logs(user_id,digipin_id,raw_address,city,confidence,verification_method,audio_hash,gps_distance_meters,scene_type,scene_confidence,landmark_type)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (user_id[:120], best["digipin_id"], raw_address.strip(), city, confidence, method, audio_hash, best.get("distance"), scene, prediction["scene_confidence"] if prediction else None, landmark_type))
    return {"status": status, "digipin_id": best["digipin_id"] if best else None,
        "verified_address": {"full": f"{raw_address.strip()}, {city}{' '+pincode if pincode else ''}", "area": best["label"] if best else None},
        "confidence": round(confidence, 3), "verification_method": method, "scene_type": scene,
        "analysis_note": "Trained CNN + DIGIPIN k-NN." if MODEL and MODEL.model else "No trained scene checkpoint; using spectral fingerprints, k-NN templates and GPS. Sound alone cannot verify.",
        "audio_metrics": {"duration_seconds": round(metrics["duration"],1), "sample_rate":metrics["sample_rate"],"rms":round(metrics["rms"],4)} if metrics else None,
        "gps_distance_meters": round(best["distance"],1) if best and best.get("distance") is not None else None,
        "candidates": [{"digipin_id":c["digipin_id"],"label":c["label"],"city":c["city"],"confidence":round(c["confidence"],3),"distance_meters":round(c["distance"],1) if c.get("distance") is not None else None} for c in candidates[:4]] if status != "verified" else []}


@app.post("/api/profiles/{digipin_id}/audio-template")
async def enroll_audio_template(digipin_id: str, audio: UploadFile = File(...)):
    data = await audio.read()
    if len(data) > 12*1024*1024:
        raise HTTPException(413, "Audio file must be 12 MB or smaller")
    try:
        features, spectral, metrics = extract_audio(data)
        if metrics["duration"] < 2:
            raise ValueError("Template recording must be at least 2 seconds")
        vector = MODEL.infer(features, spectral)
    except Exception as exc:
        raise HTTPException(422, f"Could not process template audio: {exc}") from exc
    with pool.connection() as conn:
        changed = conn.execute("UPDATE tn_digipin_profiles SET embedding=%s::vector, model_version=%s WHERE digipin_id=%s RETURNING digipin_id", (encode_vector(vector["embedding"]), vector["model_version"], digipin_id)).fetchone()
    if not changed:
        raise HTTPException(404, "DIGIPIN profile not found")
    for key in cache.scan_iter("knn:*", count=200):
        cache.delete(key)
    return {"status":"template_saved", "digipin_id":digipin_id,"model_version":vector["model_version"],"duration_seconds":round(metrics["duration"],1),"scene":vector["scene"]}


@app.post("/api/confirm")
def confirm(digipin_id: str = Form(...)):
    with pool.connection() as conn:
        profile = conn.execute("SELECT * FROM tn_digipin_profiles WHERE digipin_id=%s", (digipin_id,)).fetchone()
        if not profile:
            raise HTTPException(404, "DIGIPIN candidate not found")
        conn.execute("INSERT INTO verification_confirmations(digipin_id) VALUES(%s)", (digipin_id,))
    return {"status":"confirmed","digipin_id":digipin_id,"label":profile["label"],"city":profile["city"]}


@app.get("/api/stats")
def stats():
    with pool.connection() as conn:
        return {"profiles":conn.execute("SELECT COUNT(*) AS n FROM tn_digipin_profiles").fetchone()["n"],"verifications":conn.execute("SELECT COUNT(*) AS n FROM validation_logs").fetchone()["n"]}


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


app.mount("/static", StaticFiles(directory=ROOT), name="static")
