# VibeTrace

VibeTrace is an acoustic-assisted DIGIPIN verification prototype using the requested service layout:

```text
HTML / JavaScript → FastAPI → Audio model → PostgreSQL + pgvector + Redis
                                  ↓
                      DIGIPIN k-NN → Decision engine → Result
```

## Start the complete stack

Install Docker Desktop, then from this folder run:

```powershell
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000). FastAPI docs: [http://localhost:8000/docs](http://localhost:8000/docs). `docker compose down` stops services; `docker compose down -v` also removes the local PostgreSQL data volume.

The Compose stack starts FastAPI, PostgreSQL with the pgvector extension, and Redis. PostgreSQL stores demo DIGIPIN profiles, enrolled audio embeddings, and verification audit logs. Redis caches nearest-neighbor query results for five minutes. Seed profile rows and coordinates are illustrative only.

## Audio model and k-NN templates

The repository includes a PyTorch CNN scene model and a training command, but no trained checkpoint or real location recordings are included. Without a checkpoint, the service reports scene classification as unavailable and uses a spectral audio embedding for k-NN only when profile templates have been enrolled. Sound alone cannot produce a verified result in that mode; GPS can still match a demo profile.

Arrange consented WAV training clips into scene folders, with multiple recordings under each location folder, such as `data/tn_audio/temple/DIGIPIN_A/*.wav` and `data/tn_audio/market/DIGIPIN_B/*.wav`, then train from the project directory:

```powershell
docker compose run --rm trainer
```

The training service reads `./data/tn_audio` and writes `./models/scene_classifier.pt`. It trains scene classification plus a batch triplet objective for the location subfolders. After training, restart the API so it loads the model. The model returns scene probabilities and a 512-dimensional embedding; DIGIPIN k-NN only compares templates created using the same model version. Re-enroll templates after changing the model. Evaluate on recordings from held-out locations before relying on these scores.

Enroll a sound template for a profile through `POST /api/profiles/{digipin_id}/audio-template` using multipart field `audio` and a WAV clip. Each profile currently stores one template; a later iteration can aggregate multiple recordings per location and time window.

## API

- `GET /api/health` — PostgreSQL, Redis, and model status
- `GET /api/landmarks` — landmark categories
- `POST /api/verify_tn_address` — address verification with multipart audio and optional GPS
- `POST /api/profiles/{digipin_id}/audio-template` — enroll a profile audio embedding
- `POST /api/confirm` — confirm a suggested profile
- `GET /api/stats` — profile and verification counts

## Project layout

- `index.html`, `styles.css`, `app.js` — mobile-first frontend and recording flow
- `backend/service.py` — FastAPI endpoints, k-NN, decision engine, persistence/cache calls
- `backend/audio_model.py` — MFCC feature extraction, spectral embedding fallback, model loader
- `backend/train_model.py` — CNN definition and training script
- `backend/seed.py` — illustrative DIGIPIN profile seed data
- `docker-compose.yml` — API, PostgreSQL/pgvector, and Redis
- `Dockerfile` — API container

## Important limits

This is a hackathon-ready architecture prototype, not a production address verification authority. Accuracy claims require a real Tamil Nadu dataset, location-separated evaluation, model calibration, and field testing. The seed coordinates are samples, not an authoritative DIGIPIN grid. Add authentication/authorization to template enrollment and confirmation before exposing the API publicly. Audio is processed in memory; only a SHA-256 hash and verification metadata are persisted.
