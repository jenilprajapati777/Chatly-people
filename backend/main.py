import asyncio
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Dict, List

import torch
from datasets import Dataset
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

UPLOAD_DIR = ROOT / "uploads"
MODEL_DIR = ROOT / "models"
FRONTEND_DIR = ROOT / "frontend"

UPLOAD_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ============================================================
# CONFIG
# ============================================================

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "Qwen/Qwen2.5-0.5B-Instruct"
)

MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))
CONTEXT_SIZE = int(os.getenv("CONTEXT_SIZE", "12"))
EPOCHS = int(os.getenv("EPOCHS", "3"))

# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(title="Chat Style AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# GLOBAL STATE
# ============================================================

sessions: Dict[str, dict] = {}

progress_connections: Dict[str, List[WebSocket]] = {}

train_locks: Dict[str, threading.Lock] = {}

# IMPORTANT:
# Background training threads will use this event loop
# to send progress messages to the browser.
MAIN_LOOP = None


@app.on_event("startup")
async def startup_event():
    global MAIN_LOOP
    MAIN_LOOP = asyncio.get_running_loop()
    print("Main asyncio event loop registered.")


# ============================================================
# REQUEST MODELS
# ============================================================

class TrainingSettings(BaseModel):
    epochs: int = 3
    context_size: int = 12
    max_length: int = 512
    learning_rate: float = 2e-4
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05


class SelectPersonRequest(BaseModel):
    person: str
    settings: TrainingSettings = TrainingSettings()


class PredictRequest(BaseModel):
    message: str
    history: List[dict] = []


# ============================================================
# WHATSAPP PARSER
# ============================================================

WA_PATTERN = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2}),\s+"
    r"(\d{1,2}:\d{2}\s?[AP]M)\s-\s"
    r"([^:]+):\s(.*)$"
)

SYSTEM_SENDERS = {
    "You were added",
    "You left",
}


def parse_chat(text: str):
    messages = []
    current = None

    for raw in text.splitlines():

        line = raw.rstrip("\n")

        match = WA_PATTERN.match(line)

        if match:
            date, time, sender, message = match.groups()

            current = {
                "date": date,
                "time": time,
                "sender": sender.strip(),
                "message": message.strip(),
            }

            messages.append(current)

        elif current is not None:

            # Handles WhatsApp multiline messages.
            extra = line.strip()

            if extra:
                current["message"] += " " + extra

    cleaned = []

    for message in messages:

        sender = message["sender"].strip()
        text = message["message"].strip()

        # Remove obvious system messages.
        if sender in SYSTEM_SENDERS:
            continue

        # Remove empty messages.
        if not text:
            continue

        # Remove media-only entries.
        if text == "<Media omitted>":
            continue

        cleaned.append(message)

    return cleaned


# ============================================================
# DATASET CREATION
# ============================================================

def detect_language_style(text):
    """
    Lightweight language/style detector.

    We do NOT translate the text.

    This is only metadata that helps us later with
    context-aware response generation.

    Returns:
        'gujarati'
        'english'
        'mixed'
        'other'
    """

    text_lower = text.lower()

    # Common Gujarati transliteration patterns.
    gujarati_words = [
        "kem",
        "che",
        "chhe",
        "su",
        "shu",
        "kare",
        "kar",
        "majama",
        "mja",
        "kai",
        "nai",
        "kyare",
        "kya",
        "aaje",
        "avse",
        "aavse",
        "ghare",
        "tame",
        "tu",
        "tari",
        "maru",
        "mare",
        "bhai",
        "ha",
        "haa",
        "haji",
    ]

    english_words = [
        "how",
        "are",
        "you",
        "what",
        "where",
        "why",
        "when",
        "doing",
        "fine",
        "good",
        "okay",
        "ok",
        "hello",
        "hi",
        "bro",
        "come",
        "going",
        "today",
        "tomorrow",
    ]

    words = re.findall(
        r"[A-Za-z']+",
        text_lower
    )

    gujarati_score = sum(
        1
        for word in words
        if word in gujarati_words
    )

    english_score = sum(
        1
        for word in words
        if word in english_words
    )

    if gujarati_score > 0 and english_score > 0:
        return "mixed"

    if gujarati_score > 0:
        return "gujarati"

    if english_score > 0:
        return "english"

    return "other"

def build_examples(messages, target_person, context_size=None):

    examples = []

    if context_size is None:
        context_size = CONTEXT_SIZE

    # In a two-person chat, this is the other participant.
    other_people = [
        person
        for person in sorted(
            {
                m["sender"]
                for m in messages
            }
        )
        if person != target_person
    ]

    if not other_people:
        return examples

    other_person = other_people[0]

    for i, message in enumerate(messages):

        # We only predict the selected person's messages.
        if message["sender"] != target_person:
            continue

        # Look backwards for the most recent message from
        # the other participant.
        previous_other_index = None

        for j in range(i - 1, -1, -1):

            if messages[j]["sender"] == other_person:
                previous_other_index = j
                break

        # There is no user message before this response.
        if previous_other_index is None:
            continue

        # ----------------------------------------------------
        # Context
        #
        # IMPORTANT:
        # Keep the conversation exactly as it appeared.
        # No translation.
        # No normalization.
        # Gujarati stays Gujarati.
        # English stays English.
        # Mixed language stays mixed.
        # ----------------------------------------------------

        start = max(
            0,
            i - context_size
        )

        context_messages = messages[start:i]

        context = "\n".join(
            f"{m['sender']}: {m['message']}"
            for m in context_messages
        )

        # Make sure the immediately preceding relevant
        # conversational event is from the other person.
        recent_other_messages = [
            m
            for m in context_messages
            if m["sender"] == other_person
        ]

        if not recent_other_messages:
            continue

        target_response = message["message"].strip()

        if not target_response:
            continue

        examples.append(
            {
                "context": context,
                "response": target_response,
                "language_context": detect_language_style(
                    context
                ),
            }
        )

    return examples


# ============================================================
# RESPONSE-ONLY TRAINING FORMAT
# ============================================================

def create_training_prompt(context: str, target_person: str):

    # IMPORTANT:
    # We do NOT tell the model to explain anything.
    #
    # We simply create a natural conversation ending
    # at the target person's speaker prefix.
    #
    # Example:
    #
    # Yug: Hiii
    # Jenil: Hello
    # Yug:
    #
    # The model must learn to complete the Yug message.

    return (
        f"{context}\n"
        f"{target_person}:"
    )


# ============================================================
# DATASET TOKENIZATION
# ============================================================

def tokenize_response_only(
    examples,
    tokenizer,
    target_person,
    max_length=MAX_LENGTH,
):
    input_ids = []
    attention_masks = []
    labels = []

    for context, response in zip(
        examples["context"],
        examples["response"],
    ):

        prompt = create_training_prompt(
            context,
            target_person,
        )

        response_text = " " + response

        # Tokenize prompt separately.
        prompt_tokens = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=False,
        )

        # Tokenize response separately.
        response_tokens = tokenizer(
            response_text,
            add_special_tokens=False,
            truncation=False,
        )

        prompt_ids = prompt_tokens["input_ids"]
        response_ids = response_tokens["input_ids"]

        # Add EOS to the response.
        response_ids = response_ids + [
            tokenizer.eos_token_id
        ]

        combined_ids = prompt_ids + response_ids

        # We only calculate loss on response tokens.
        combined_labels = (
            [-100] * len(prompt_ids)
            + response_ids
        )

        # Truncate from the LEFT if necessary so the most
        # recent conversation stays available.
        if len(combined_ids) > max_length:

            # Keep the response completely intact.
            response_len = len(response_ids)

            # Maximum number of prompt tokens we can keep.
            max_prompt_len = max_length - response_len

            if max_prompt_len < 1:
                max_prompt_len = 1

            prompt_ids = prompt_ids[-max_prompt_len:]

            combined_ids = prompt_ids + response_ids

            combined_labels = (
                [-100] * len(prompt_ids)
                + response_ids
            )

        attention = [1] * len(combined_ids)

        input_ids.append(combined_ids)
        attention_masks.append(attention)
        labels.append(combined_labels)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels,
    }


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


# ============================================================
# WEBSOCKET PROGRESS
# ============================================================

async def broadcast(session_id: str, payload: dict):

    connections = progress_connections.get(
        session_id,
        []
    )

    if not connections:
        return

    dead = []

    for websocket in list(connections):

        try:
            await websocket.send_json(payload)

        except Exception:
            dead.append(websocket)

    for websocket in dead:

        if websocket in progress_connections.get(
            session_id,
            []
        ):
            progress_connections[
                session_id
            ].remove(websocket)


def send_progress(
    session_id: str,
    status: str,
    message: str,
    percent=None,
    loss=None,
    epoch=None,
    step=None,
):

    payload = {
        "status": status,
        "message": message,
    }

    if percent is not None:
        payload["percent"] = percent

    if loss is not None:
        payload["loss"] = loss

    if epoch is not None:
        payload["epoch"] = epoch

    if step is not None:
        payload["step"] = step

    # The training worker is running in another thread.
    #
    # asyncio.run_coroutine_threadsafe safely schedules
    # the WebSocket broadcast on FastAPI's main event loop.

    global MAIN_LOOP

    if MAIN_LOOP is None:

        print(
            f"[PROGRESS] {message}"
        )

        return

    try:

        future = asyncio.run_coroutine_threadsafe(
            broadcast(session_id, payload),
            MAIN_LOOP,
        )

        # Don't block training while browser receives message.
        future.add_done_callback(
            lambda f: None
        )

    except Exception as exc:

        print(
            "Progress send error:",
            exc
        )


# ============================================================
# TRAINING CALLBACK
# ============================================================

class ProgressCallback(TrainerCallback):

    def __init__(
        self,
        session_id,
        total_epochs,
    ):
        self.session_id = session_id
        self.total_epochs = total_epochs

    def on_log(
        self,
        args,
        state,
        control,
        logs=None,
        **kwargs,
    ):

        if not logs:
            return

        loss = logs.get("loss")

        epoch = logs.get(
            "epoch",
            0
        )

        step = state.global_step

        # Training percentage.
        if state.max_steps and state.max_steps > 0:

            percent = min(
                95,
                35
                + int(
                    (
                        step
                        / state.max_steps
                    )
                    * 60
                ),
            )

        else:

            percent = 50

        message = (
            f"Training step {step}"
        )

        if loss is not None:

            message += (
                f" | loss: {loss:.4f}"
            )

        if epoch:

            message += (
                f" | epoch: {epoch:.2f}"
            )

        send_progress(
            self.session_id,
            "training",
            message,
            percent=percent,
            loss=loss,
            epoch=epoch,
            step=step,
        )


# ============================================================
# TRAINING WORKER
# ============================================================

def train_worker(session_id: str):

    s = sessions[session_id]

    try:

        messages = s["messages"]

        target = s["target_person"]

        settings = s.get("training_settings", {})

        epochs = int(settings.get("epochs", EPOCHS))
        context_size = int(settings.get("context_size", CONTEXT_SIZE))
        max_length = int(settings.get("max_length", MAX_LENGTH))
        learning_rate = float(settings.get("learning_rate", 2e-4))
        batch_size = int(settings.get("batch_size", 1))
        gradient_accumulation_steps = int(
            settings.get("gradient_accumulation_steps", 4)
        )
        lora_r = int(settings.get("lora_r", 8))
        lora_alpha = int(settings.get("lora_alpha", 16))
        lora_dropout = float(settings.get("lora_dropout", 0.05))

        # ----------------------------------------------------
        # STEP 1
        # ----------------------------------------------------

        send_progress(
            session_id,
            "preparing",
            "Building training examples…",
            percent=10,
        )

        examples = build_examples(
            messages,
            target,
            context_size=context_size,
        )

        if len(examples) < 2:

            raise RuntimeError(
                "Not enough training examples for "
                "the selected person."
            )

        s["examples"] = examples
        print("\n" + "=" * 70)
        print("TRAINING DATA PREVIEW")
        print("=" * 70)

        for idx, example in enumerate(examples[:5], 1):

            print(f"\nExample {idx}")
            print("-" * 70)

            print("LANGUAGE:", example["language_context"])

            print("CONTEXT:")
            print(example["context"])

            print("TARGET:")
            print(example["response"])

        print("=" * 70 + "\n")

        send_progress(
            session_id,
            "preparing",
            f"Created {len(examples)} training examples.",
            percent=15,
        )

        # ----------------------------------------------------
        # STEP 2
        # ----------------------------------------------------

        send_progress(
            session_id,
            "loading",
            f"Loading model on {get_device().upper()}…",
            percent=20,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        if tokenizer.pad_token is None:

            tokenizer.pad_token = (
                tokenizer.eos_token
            )

        dtype = (
            torch.float16
            if torch.cuda.is_available()
            else torch.float32
        )

        # Use torch_dtype for compatibility
        # with your current environment.

        model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                torch_dtype=dtype,
            )
        )

        if torch.cuda.is_available():

            model = model.cuda()

        send_progress(
            session_id,
            "loading",
            "Base model loaded successfully.",
            percent=25,
        )

        # ----------------------------------------------------
        # STEP 3
        # ----------------------------------------------------

        send_progress(
            session_id,
            "preparing",
            "Applying LoRA adapter…",
            percent=30,
        )

        lora = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
            ],
        )

        model = get_peft_model(
            model,
            lora,
        )

        # Print trainable parameters.
        model.print_trainable_parameters()

        send_progress(
            session_id,
            "preparing",
            "LoRA adapter ready.",
            percent=35,
        )

        # ----------------------------------------------------
        # STEP 4
        # ----------------------------------------------------

        dataset = Dataset.from_list(
            examples
        )

        # For very small test datasets,
        # keep at least one validation example.

        if len(dataset) >= 5:

            split = dataset.train_test_split(
                test_size=0.2,
                seed=42,
            )

            train_dataset = split["train"]
            eval_dataset = split["test"]

        else:

            # Tiny test data:
            # train on all examples.
            train_dataset = dataset
            eval_dataset = None

        # ----------------------------------------------------
        # RESPONSE-ONLY TOKENIZATION
        # ----------------------------------------------------

        def tokenize_batch(batch):

            return tokenize_response_only(
                batch,
                tokenizer,
                target,
                max_length=max_length,
            )

        train_ds = train_dataset.map(
            tokenize_batch,
            batched=True,
            remove_columns=[
                "context",
                "response",
                "language_context",
            ],
        )

        if eval_dataset is not None:

            eval_ds = eval_dataset.map(
                tokenize_batch,
                batched=True,
                remove_columns=[
                    "context",
                    "response",
                    "language_context",
                ],
            )

        else:

            eval_ds = None

        # ----------------------------------------------------
        # STEP 5
        # ----------------------------------------------------

        output_dir = (
            MODEL_DIR
            / session_id
        )

        output_dir.mkdir(
            exist_ok=True
        )

        args = TrainingArguments(

            output_dir=str(
                output_dir
            ),

            num_train_epochs=epochs,

            per_device_train_batch_size=batch_size,

            per_device_eval_batch_size=batch_size,

            gradient_accumulation_steps=gradient_accumulation_steps,

            learning_rate=learning_rate,

            logging_steps=1,

            # Evaluation only when we actually have
            # a separate validation set.
            eval_strategy=(
                "epoch"
                if eval_ds is not None
                else "no"
            ),

            save_strategy="epoch",

            report_to="none",

            fp16=torch.cuda.is_available(),

            bf16=False,

            save_total_limit=1,

            remove_unused_columns=False,

        )

        collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            label_pad_token_id=-100,
            return_tensors="pt",
        )

        trainer = Trainer(

            model=model,

            args=args,

            train_dataset=train_ds,

            eval_dataset=eval_ds,

            processing_class=tokenizer,

            data_collator=collator,

            callbacks=[
                ProgressCallback(
                    session_id,
                    epochs,
                )
            ],
        )

        # ----------------------------------------------------
        # STEP 6
        # ----------------------------------------------------

        send_progress(
            session_id,
            "training",
            (
                f"Starting training: {epochs} epochs · "
                f"context {context_size} · max length {max_length}"
            ),
            percent=40,
            epoch=0,
        )

        result = trainer.train()

        # ----------------------------------------------------
        # STEP 7
        # ----------------------------------------------------

        send_progress(
            session_id,
            "saving",
            "Saving personalized adapter…",
            percent=95,
        )

        trainer.save_model(
            str(output_dir)
        )

        tokenizer.save_pretrained(
            str(output_dir)
        )

        # ----------------------------------------------------
        # STEP 8
        # ----------------------------------------------------

        s["model_dir"] = str(
            output_dir
        )

        s["ready"] = True

        training_loss = float(
            getattr(
                result,
                "training_loss",
                0.0,
            )
        )

        s["loss"] = training_loss

        send_progress(
            session_id,
            "ready",
            "Training complete. Model saved locally.",
            percent=100,
            loss=training_loss,
            epoch=epochs,
        )

    except Exception as exc:

        error_message = str(exc)

        print(
            f"[TRAINING ERROR] {error_message}"
        )

        s["error"] = error_message

        send_progress(
            session_id,
            "error",
            error_message,
        )

    finally:

        s["training"] = False


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_session_model(session_id: str):

    s = sessions[session_id]

    model_dir = s.get(
        "model_dir"
    )

    if not model_dir:

        raise RuntimeError(
            "Model is not ready yet."
        )

    # Reuse loaded model.
    if (
        "runtime_model" in s
        and "runtime_tokenizer" in s
    ):

        return (
            s["runtime_tokenizer"],
            s["runtime_model"],
        )

    send_progress(
        session_id,
        "loading",
        "Loading personalized model for chat…",
        percent=100,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_dir
    )

    if tokenizer.pad_token is None:

        tokenizer.pad_token = (
            tokenizer.eos_token
        )

    dtype = (
        torch.float16
        if torch.cuda.is_available()
        else torch.float32
    )

    base = (
        AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=dtype,
        )
    )

    model = PeftModel.from_pretrained(
        base,
        model_dir,
    )

    model.eval()

    if torch.cuda.is_available():

        model = model.cuda()

    s["runtime_tokenizer"] = tokenizer
    s["runtime_model"] = model

    return tokenizer, model


# ============================================================
# FRONTEND FILES
# ============================================================

@app.get("/")
def index():

    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


@app.get("/app.js")
def app_js():

    return FileResponse(
        FRONTEND_DIR / "app.js"
    )


@app.get("/style.css")
def style_css():

    return FileResponse(
        FRONTEND_DIR / "style.css"
    )


# ============================================================
# UPLOAD
# ============================================================

@app.post("/api/upload")
async def upload_chat(
    file: UploadFile = File(...)
):

    if not file.filename.lower().endswith(
        ".txt"
    ):

        raise HTTPException(
            400,
            "Please upload a .txt chat export.",
        )

    session_id = uuid.uuid4().hex

    path = (
        UPLOAD_DIR
        / f"{session_id}.txt"
    )

    content = await file.read()

    path.write_bytes(content)

    text = content.decode(
        "utf-8",
        errors="replace",
    )

    messages = parse_chat(text)

    participants = sorted(
        {
            m["sender"]
            for m in messages
        }
    )

    if len(participants) < 2:

        raise HTTPException(
            400,
            "Could not detect at least two participants.",
        )

    sessions[session_id] = {
        "path": str(path),
        "messages": messages,
        "participants": participants,
        "ready": False,
        "training": False,
    }

    return {
        "session_id": session_id,
        "participants": participants,
        "message_count": len(messages),
    }


# ============================================================
# START TRAINING
# ============================================================

@app.post(
    "/api/train/{session_id}"
)
def start_training(
    session_id: str,
    req: SelectPersonRequest,
):

    if session_id not in sessions:

        raise HTTPException(
            404,
            "Session not found.",
        )

    s = sessions[session_id]

    if req.person not in s[
        "participants"
    ]:

        raise HTTPException(
            400,
            "Unknown participant.",
        )

    if s.get("training"):

        raise HTTPException(
            409,
            "Training is already running.",
        )

    settings = req.settings.model_dump()

    # Basic safety bounds for user-configurable training.
    if not 1 <= settings["epochs"] <= 100:
        raise HTTPException(400, "Epochs must be between 1 and 100.")
    if not 1 <= settings["context_size"] <= 100:
        raise HTTPException(400, "Context size must be between 1 and 100.")
    if not 64 <= settings["max_length"] <= 4096:
        raise HTTPException(400, "Max sequence length must be between 64 and 4096.")
    if settings["learning_rate"] <= 0:
        raise HTTPException(400, "Learning rate must be greater than 0.")
    if not 1 <= settings["batch_size"] <= 32:
        raise HTTPException(400, "Batch size must be between 1 and 32.")
    if not 1 <= settings["gradient_accumulation_steps"] <= 64:
        raise HTTPException(400, "Gradient accumulation must be between 1 and 64.")
    if not 1 <= settings["lora_r"] <= 128:
        raise HTTPException(400, "LoRA rank must be between 1 and 128.")
    if not 1 <= settings["lora_alpha"] <= 256:
        raise HTTPException(400, "LoRA alpha must be between 1 and 256.")
    if not 0 <= settings["lora_dropout"] < 1:
        raise HTTPException(400, "LoRA dropout must be between 0 and 1.")

    s["target_person"] = req.person
    s["training_settings"] = settings

    s["training"] = True

    s["ready"] = False

    s.pop(
        "error",
        None,
    )

    train_locks.setdefault(
        session_id,
        threading.Lock(),
    )

    thread = threading.Thread(
        target=train_worker,
        args=(session_id,),
        daemon=True,
    )

    thread.start()

    return {
        "ok": True,
        "target_person": req.person,
        "settings": settings,
    }


# ============================================================
# WEBSOCKET
# ============================================================

@app.websocket(
    "/ws/{session_id}"
)
async def progress_ws(
    websocket: WebSocket,
    session_id: str,
):

    await websocket.accept()

    progress_connections.setdefault(
        session_id,
        [],
    ).append(websocket)

    try:

        while True:

            await websocket.receive_text()

    except WebSocketDisconnect:

        pass

    finally:

        if websocket in progress_connections.get(
            session_id,
            [],
        ):

            progress_connections[
                session_id
            ].remove(websocket)


# ============================================================
# PREDICT
# ============================================================

@app.post(
    "/api/predict/{session_id}"
)
def predict(
    session_id: str,
    req: PredictRequest,
):

    if session_id not in sessions:

        raise HTTPException(
            404,
            "Session not found.",
        )

    s = sessions[session_id]

    if not s.get("ready"):

        raise HTTPException(
            409,
            "Model is not ready.",
        )

    tokenizer, model = (
        load_session_model(
            session_id
        )
    )

    target_person = s[
        "target_person"
    ]

    settings = s.get("training_settings", {})
    prediction_context_size = int(
        settings.get("context_size", CONTEXT_SIZE)
    )
    prediction_max_length = int(
        settings.get("max_length", MAX_LENGTH)
    )

    # --------------------------------------------------------
    # Determine the OTHER speaker.
    # --------------------------------------------------------

    other_people = [
        person
        for person in s[
            "participants"
        ]
        if person != target_person
    ]

    if not other_people:

        raise HTTPException(
            400,
            "Could not determine the other participant.",
        )

    user_person = other_people[0]

    # --------------------------------------------------------
    # Build conversation history.
    # --------------------------------------------------------

    history_lines = []

    for item in req.history[-prediction_context_size:]:

        speaker = item.get(
            "sender",
            user_person,
        )

        text = item.get(
            "message",
            "",
        ).strip()

        if not text:
            continue

        history_lines.append(
            f"{speaker}: {text}"
        )

    # Current user message.
    history_lines.append(
        f"{user_person}: {req.message.strip()}"
    )

    history = "\n".join(
        history_lines
    )

    # IMPORTANT:
    # End with the TARGET speaker prefix.
    #
    # Example:
    #
    # Yug: Hiii
    # Jenil: hi
    # Yug:
    #
    # The model now has a very clear completion target.

    prompt = (
        f"{history}\n"
        f"{target_person}:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    if torch.cuda.is_available():

        inputs = {
            key: value.cuda()
            for key, value in inputs.items()
        }

    with torch.no_grad():

        outputs = model.generate(

            **inputs,

            max_new_tokens=40,

            do_sample=True,

            temperature=0.85,

            top_p=0.90,

            top_k=50,

            num_return_sequences=5,

            repetition_penalty=1.10,

            pad_token_id=(
                tokenizer.pad_token_id
            ),

            eos_token_id=(
                tokenizer.eos_token_id
            ),
        )

    start = inputs[
        "input_ids"
    ].shape[1]

    replies = []

    for output in outputs:

        generated = output[start:]

        text = tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()

        # ----------------------------------------------------
        # CLEAN GENERATED SPEAKER PREFIXES.
        # ----------------------------------------------------

        text = re.sub(
            rf"^{re.escape(target_person)}\s*:\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

        # Stop if model begins another speaker.
        text = re.split(
            r"\n(?:[^:\n]+):",
            text,
            maxsplit=1,
        )[0].strip()

        # Remove accidental instruction-like artifacts.
        text = re.sub(
            r"^(reply|answer)\s*:\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

        if (
            text
            and text not in replies
        ):

            replies.append(text)

    return {
        "replies": replies[:3],
        "target_person": target_person,
    }