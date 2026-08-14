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

## 4.How it works
Step 1 — Upload
Upload a WhatsApp exported .txt conversation.

Step 2 — Select a Person
Choose the participant whose conversational style you want the model to simulate.
Eg:
```bash 
Participants:
○ A
○ B
```
Selecting B means the model will learn B's response patterns. OR
Selecting A means the model will learn A's response patterns.

Step 3 Configure Training
```bash
Epochs
Context Size
Max Sequence Length
Learning Rate
Batch Size
Gradient Accumulation
LoRA Rank
LoRA Alpha
LoRA Dropout
```
For a quick local test, start with:
```bash 
Epochs: 3
Context Size: 12
Max Sequence Length: 512
Learning Rate: 0.0002
Batch Size: 1
Gradient Accumulation: 4
LoRA Rank: 8
LoRA Alpha: 16
LoRA Dropout: 0.05
```

Step 4 — Local Training
The backend:
```bash
1. Parses the conversation.
2. Builds context → response training examples.
3. Loads the base Qwen model.
4. Applies a LoRA adapter.
5. Tokenizes the training examples.
6. Performs response-focused fine-tuning.
7. Saves the trained adapter locally.

Training progress is streamed to the browser using WebSockets.
```

## 📁 Project Structure

```bash 
chat-style-ai/
│
├── backend/
│   ├── main.py
│   └── requirements.txt
│
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── style.css
│
├── models/
│   └── .gitkeep
│
├── uploads/
│   └── .gitkeep
│
├── .gitignore
├── README.md
└── LICENSE
```
