# Chat Style AI — Local MVP

Private local web app for training a small language model on an exported two-person chat and generating a style-simulation reply.

## 1. Setup

Create/activate a Python environment, then:

Windows:
```bash 
python -m venv .venv
.venv\Scripts\activate
```

MacOS/Linux:
```bash 
python3 -m venv .venv
source .venv/bin/activate
```

Then install backend:
```bash
cd backend
pip install -r requirements.txt
```

## 2. Start the server

From the project root:

```bash
uvicorn backend.main:app --reload
```
If not work run :
```bash
uvicorn backend.main:app 
```

Open http://127.0.0.1:8000

## 3. Flow

1. Upload WhatsApp `.txt` export.
2. Backend parses messages locally.
3. Participant names are detected automatically.
4. Choose which participant to simulate.
5. LoRA fine-tuning runs locally.
6. Progress is streamed to the browser with WebSockets.
7. The resulting adapter is stored under `models/<session_id>/`.
8. Chat requests use that local adapter.

## 4. Notes

- The first model download requires internet access to Hugging Face. After downloading, you can work offline if the model is cached.
- For a one-year chat, increase `EPOCHS`/`CONTEXT_SIZE` carefully and consider batching/gradient accumulation.
- This is an AI style simulation, not the actual person. Keep it private and do not use it to impersonate someone deceptively.
