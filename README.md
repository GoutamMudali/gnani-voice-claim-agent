# Roadside Voice Motor Claim Agent (Gnani AI Only)

A phone-browser **Push-to-Talk** motor insurance claim intake voice agent built exclusively on the **Gnani AI Vachana API Platform** (no Agent Builder).

## Gnani AI Models & Endpoints Used
- **Streaming & REST STT**: `prisma-v3.0` (`wss://api.vachana.ai/stt/v3/stream` and `POST https://api.vachana.ai/stt/v3`) with `language_code=indic-auto`, `format=codemix`, domain `topic`, and RTO/accident `keyterms`.
- **LLM**: `evon-v3.5` (`POST https://api.vachana.ai/v1/chat/completions`) for multilingual code-mix extraction, short follow-ups, voice corrections, and read-back.
- **TTS**: `timbre-v3.0` (`POST https://api.vachana.ai/api/v1/tts/inference` and `/api/v1/tts/sse`) using voice `Shivani`.
- **Auth**: `X-API-Key-ID` header loaded strictly on the backend from `.env`.

## Setup
1. Get your Gnani API key from `https://app.gnani.ai/voice`.
2. Copy `.env.example` to `.env` and set `GNANI_API_KEY`:
   ```powershell
   Copy-Item .env.example .env
   ```
3. (Optional) Replace `data/synthetic_policies.json` if you have a custom synthetic policy/vehicle dataset.
4. Run the server:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
5. Open `http://localhost:8000` (or your LAN IP on a phone browser over HTTPS/localhost) and hold **HOLD TO TALK**.

## Running Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
