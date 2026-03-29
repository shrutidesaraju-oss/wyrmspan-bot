#!/usr/bin/env python3
"""
Wyrmspan FAQ Email Bot
─────────────────────
Polls a Gmail inbox every 15 minutes. For each unread email it:
  1. Extracts the question from the email body
  2. Retrieves the most relevant rulebook passages via Ollama embeddings
  3. Generates a natural-language answer via Ollama chat
  4. Replies to the sender and marks the email as read

Requirements:
  - Ollama running locally with `nomic-embed-text` and your chosen chat model pulled
  - Gmail account with IMAP enabled and an App Password set in config.py

Usage:
  python3 wyrmspan_email_bot.py
"""

import imaplib
import smtplib
import email
import email.mime.text
import email.mime.multipart
import email.utils
import json
import math
import os
import pickle
import re
import logging
import time
import textwrap
import uuid
from datetime import datetime
from email.header import decode_header

import numpy as np
import requests

import config

# ── Logging ───────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), "bot.log")),
    ],
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
CHUNKS_PATH   = os.path.join(BASE_DIR, "wyrmspan_chunks.json")
EMB_CACHE     = os.path.join(BASE_DIR, "embeddings_cache.pkl")
SEEN_IDS_PATH = os.path.join(BASE_DIR, "seen_email_ids.txt")
SENT_IDS_PATH = os.path.join(BASE_DIR, "sent_email_ids.txt")

# Gmail IMAP / SMTP settings
IMAP_HOST = "imap.gmail.com"
IMAP_PORT = 993
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587

# ─────────────────────────────────────────────────────────────────
#  Rulebook data + embeddings
# ─────────────────────────────────────────────────────────────────

def load_chunks():
    """Load the pre-extracted rulebook passages."""
    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            f"Rulebook chunks not found at {CHUNKS_PATH}\n"
            "Make sure wyrmspan_chunks.json is in the same folder as this script."
        )
    with open(CHUNKS_PATH) as f:
        return json.load(f)


def ollama_embed(texts: list[str]) -> list[list[float]]:
    """Get embeddings from Ollama's nomic-embed-text model."""
    embeddings = []
    for text in texts:
        resp = requests.post(
            f"{config.OLLAMA_URL}/api/embeddings",
            json={"model": config.OLLAMA_EMBED_MODEL, "prompt": text[:2048]},
            timeout=30,
        )
        resp.raise_for_status()
        embeddings.append(resp.json()["embedding"])
    return embeddings


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def load_or_compute_embeddings(chunks):
    """
    Load cached chunk embeddings from disk, or compute & cache them.
    Re-computes if the chunks file is newer than the cache.
    """
    chunks_mtime = os.path.getmtime(CHUNKS_PATH)
    cache_mtime  = os.path.getmtime(EMB_CACHE) if os.path.exists(EMB_CACHE) else 0

    if os.path.exists(EMB_CACHE) and cache_mtime >= chunks_mtime:
        log.info("Loading cached embeddings from %s", EMB_CACHE)
        with open(EMB_CACHE, "rb") as f:
            return pickle.load(f)

    log.info("Computing embeddings for %d chunks via Ollama (%s)…",
             len(chunks), config.OLLAMA_EMBED_MODEL)
    texts = [c["text"][:2048] for c in chunks]
    raw   = ollama_embed(texts)
    embs  = np.array(raw, dtype=np.float32)

    with open(EMB_CACHE, "wb") as f:
        pickle.dump(embs, f)
    log.info("Embeddings cached to %s", EMB_CACHE)
    return embs


def retrieve(query: str, chunks, chunk_embs: np.ndarray, top_k: int = 5):
    """Return the top_k most semantically relevant chunks for a query."""
    q_emb = np.array(ollama_embed([query])[0], dtype=np.float32)
    scores = [cosine_similarity(q_emb, chunk_embs[i]) for i in range(len(chunks))]
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [(chunks[i], score) for i, score in ranked[:top_k] if score > 0.1]


# ─────────────────────────────────────────────────────────────────
#  Ollama generation
# ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert on the board game Wyrmspan by Stonemaier Games.
Answer the player's question clearly and helpfully based ONLY on the provided rulebook passages.

Guidelines:
- Use plain, friendly language suitable for both new and experienced players.
- For rules questions: be precise and cite which source applies using [Source N].
- For strategy questions: reason from the rules to give practical, actionable advice.
- Format your answer as clean plain text — no markdown, no bullet symbols, no asterisks.
- Use short paragraphs. If multiple points are needed, separate them with blank lines.
- If the passages don't fully cover the question, say so honestly.
- Never invent rules not present in the passages."""


def generate_answer(question: str, top_chunks: list) -> str:
    """Call Ollama to synthesise an answer from the retrieved passages."""
    context = "\n\n---\n\n".join(
        f"[Source {i+1} — {c['source']}, Page {c['page']}]\n{c['text']}"
        for i, (c, _) in enumerate(top_chunks)
    )
    user_msg = f"Rulebook passages:\n\n{context}\n\n---\n\nQuestion: {question}"

    resp = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": config.OLLAMA_CHAT_MODEL,
            "stream": False,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def format_sources(top_chunks: list) -> str:
    """Format the source citations for the email footer."""
    lines = ["Sources used:"]
    for i, (chunk, score) in enumerate(top_chunks):
        lines.append(
            f"  [{i+1}] {chunk['source']}, Page {chunk['page']} "
            f"({int(score * 100)}% relevant)"
        )
    lines.append("Verify all rules at: https://stonemaiergames.com/games/wyrmspan/rules-faq/")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────
#  Gmail helpers
# ─────────────────────────────────────────────────────────────────

def decode_str(value) -> str:
    """Decode an encoded email header string."""
    if value is None:
        return ""
    parts = decode_header(value)
    result = []
    for raw, charset in parts:
        if isinstance(raw, bytes):
            result.append(raw.decode(charset or "utf-8", errors="replace"))
        else:
            result.append(raw)
    return "".join(result)


def get_text_body(msg) -> str:
    """Extract plain-text body from an email message."""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                charset = part.get_content_charset() or "utf-8"
                return part.get_payload(decode=True).decode(charset, errors="replace")
    else:
        if msg.get_content_type() == "text/plain":
            charset = msg.get_content_charset() or "utf-8"
            return msg.get_payload(decode=True).decode(charset, errors="replace")
    return ""


def clean_question(body: str) -> str:
    """
    Strip quoted reply chains and signatures from the email body
    so we only feed the actual question to the model.
    """
    lines = body.splitlines()
    cleaned = []
    for line in lines:
        # Stop at common reply-chain markers
        if re.match(r"^(>|On .+ wrote:|From:|Sent:|To:|Subject:)", line.strip()):
            break
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def load_seen_ids() -> set:
    if not os.path.exists(SEEN_IDS_PATH):
        return set()
    with open(SEEN_IDS_PATH) as f:
        return set(line.strip() for line in f if line.strip())


def save_seen_id(uid: str):
    with open(SEEN_IDS_PATH, "a") as f:
        f.write(uid + "\n")


def load_sent_ids() -> set:
    """Load Message-IDs of emails the bot has previously sent."""
    if not os.path.exists(SENT_IDS_PATH):
        return set()
    with open(SENT_IDS_PATH) as f:
        return set(line.strip() for line in f if line.strip())


def save_sent_id(msg_id: str):
    with open(SENT_IDS_PATH, "a") as f:
        f.write(msg_id + "\n")


# Social-reply patterns — short acknowledgments that aren't questions
_SOCIAL_RE = re.compile(
    r"^\s*(thanks?[\s!.]*|thank\s+you[\s!.]*|thx[\s!.]*|ty[\s!.]*|"
    r"cheers[\s!.]*|great[\s!.]*|awesome[\s!.]*|perfect[\s!.]*|"
    r"got\s+it[\s!.]*|sounds\s+good[\s!.]*|ok(ay)?[\s!.]*|cool[\s!.]*|"
    r"no\s+worries[\s!.]*|np[\s!.]*|noted[\s!.]*|wonderful[\s!.]*|"
    r"helpful[\s!.]*|very\s+helpful[\s!.]*|much\s+appreciated[\s!.]*)\s*$",
    re.IGNORECASE,
)

_QUESTION_WORDS_RE = re.compile(
    r"\b(how|what|when|where|why|which|who|can|could|should|would|does|do|is|are|will)\b",
    re.IGNORECASE,
)


def is_genuine_question(text: str, is_reply_to_bot: bool) -> bool:
    """
    Return True if the text looks like a genuine rules or strategy question.

    For brand-new emails: only filter out completely empty or pure social messages.
    For replies to a bot email: apply stricter criteria — the message must contain
    a question mark, a recognised question word, or be substantive (>15 words).
    This prevents the bot from replying to 'Thanks!' threads indefinitely.
    """
    stripped = text.strip()
    if not stripped:
        return False

    # Always skip pure social acknowledgments regardless of thread context
    if _SOCIAL_RE.match(stripped):
        return False

    if is_reply_to_bot:
        has_question_mark = "?" in stripped
        has_question_word  = bool(_QUESTION_WORDS_RE.search(stripped))
        is_substantial     = len(stripped.split()) > 15
        return has_question_mark or has_question_word or is_substantial

    return True


# ─────────────────────────────────────────────────────────────────
#  Core bot loop
# ─────────────────────────────────────────────────────────────────

def process_inbox(chunks, chunk_embs: np.ndarray):
    """Connect to Gmail, process unread emails, send replies."""
    seen_ids = load_seen_ids()
    sent_ids = load_sent_ids()

    # ── Connect IMAP ──────────────────────────────────────────────
    log.info("Connecting to IMAP…")
    imap = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
    imap.login(config.BOT_EMAIL, config.APP_PASSWORD)
    imap.select("INBOX")

    _, msg_nums = imap.search(None, "UNSEEN")
    uids = msg_nums[0].split()

    if not uids:
        log.info("No new messages.")
        imap.logout()
        return

    log.info("Found %d unread message(s).", len(uids))

    # ── Connect SMTP (reuse for all replies this cycle) ───────────
    smtp = smtplib.SMTP(SMTP_HOST, SMTP_PORT)
    smtp.ehlo()
    smtp.starttls()
    smtp.login(config.BOT_EMAIL, config.APP_PASSWORD)

    for num in uids:
        try:
            _, data = imap.fetch(num, "(RFC822)")
            raw   = data[0][1]
            msg   = email.message_from_bytes(raw)
            uid   = decode_str(msg.get("Message-ID", "")) or num.decode()

            if uid in seen_ids:
                log.info("Already processed message %s — skipping.", uid)
                continue

            sender  = decode_str(msg.get("From", ""))
            subject = decode_str(msg.get("Subject", "(no subject)"))
            body    = get_text_body(msg)
            question = clean_question(body)

            # ── Detect if this is a reply to one of our own emails ─
            in_reply_to = decode_str(msg.get("In-Reply-To", ""))
            references  = decode_str(msg.get("References", ""))
            is_reply_to_bot = any(
                sid and (sid in in_reply_to or sid in references)
                for sid in sent_ids
            )

            log.info(
                "Email from %s | Subject: %s | Reply-to-bot: %s",
                sender, subject, is_reply_to_bot,
            )

            # ── Filter out social replies ──────────────────────────
            if not is_genuine_question(question, is_reply_to_bot):
                log.info(
                    "Skipping non-question message: %r", question[:80]
                )
                imap.store(num, "+FLAGS", "\\Seen")
                save_seen_id(uid)
                continue

            log.info("Question: %s", question[:120])

            # ── RAG pipeline ──────────────────────────────────────
            top_chunks = retrieve(question, chunks, chunk_embs, config.TOP_K)

            if not top_chunks:
                answer = (
                    "I couldn't find any relevant rules for that question. "
                    "Please check the official rules at "
                    "https://stonemaiergames.com/games/wyrmspan/rules-faq/ "
                    "or try rephrasing your question."
                )
                sources_text = ""
            else:
                answer       = generate_answer(question, top_chunks)
                sources_text = "\n\n" + format_sources(top_chunks)

            # ── Compose reply ─────────────────────────────────────
            reply_subject = f"Re: {subject}" if not subject.startswith("Re:") else subject
            reply_body = (
                f"Hi,\n\n"
                f"Here's the answer to your Wyrmspan question:\n\n"
                f"{answer}"
                f"{sources_text}"
                f"{config.EMAIL_SIGNATURE}"
            )

            reply_to  = email.utils.parseaddr(sender)[1]
            our_msg_id = f"<{uuid.uuid4()}@wyrmspan-bot>"

            out = email.mime.multipart.MIMEMultipart()
            out["From"]        = config.BOT_EMAIL
            out["To"]          = reply_to
            out["Subject"]     = reply_subject
            out["Message-ID"]  = our_msg_id
            out["In-Reply-To"] = msg.get("Message-ID", "")
            out["References"]  = msg.get("Message-ID", "")
            out.attach(email.mime.text.MIMEText(reply_body, "plain", "utf-8"))

            smtp.sendmail(config.BOT_EMAIL, reply_to, out.as_string())
            log.info("Reply sent to %s", reply_to)

            # Record inbound UID and our outbound Message-ID
            imap.store(num, "+FLAGS", "\\Seen")
            save_seen_id(uid)
            save_sent_id(our_msg_id)

        except Exception as e:
            log.error("Error processing message %s: %s", num, e, exc_info=True)

    smtp.quit()
    imap.logout()


def check_ollama():
    """Verify Ollama is reachable and required models are available."""
    try:
        resp = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        log.info("Ollama connected. Available models: %s", models)

        for required in [config.OLLAMA_CHAT_MODEL, config.OLLAMA_EMBED_MODEL]:
            base = required.split(":")[0]
            if not any(m.startswith(base) for m in models):
                log.warning(
                    "Model '%s' not found in Ollama. Run: ollama pull %s",
                    required, required
                )
    except Exception as e:
        raise RuntimeError(
            f"Cannot reach Ollama at {config.OLLAMA_URL}: {e}\n"
            "Make sure Ollama is running before starting the bot."
        ) from e


# ─────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────

CHECK_INTERVAL_MINUTES = 1

def main():
    log.info("=" * 60)
    log.info("Wyrmspan FAQ Email Bot starting up")
    log.info("Bot address : %s", config.BOT_EMAIL)
    log.info("Chat model  : %s", config.OLLAMA_CHAT_MODEL)
    log.info("Embed model : %s", config.OLLAMA_EMBED_MODEL)
    log.info("Check every : %d minutes", CHECK_INTERVAL_MINUTES)
    log.info("=" * 60)

    # Startup checks
    check_ollama()
    chunks    = load_chunks()
    chunk_embs = load_or_compute_embeddings(chunks)
    log.info("Loaded %d rulebook passages. Bot is ready.", len(chunks))

    # Main loop
    while True:
        try:
            log.info("--- Checking inbox ---")
            process_inbox(chunks, chunk_embs)
        except KeyboardInterrupt:
            log.info("Interrupted by user. Shutting down.")
            break
        except Exception as e:
            log.error("Unexpected error: %s", e, exc_info=True)

        next_check = datetime.now().strftime("%H:%M:%S")
        log.info("Next check in %d minutes. (Ctrl+C to stop)", CHECK_INTERVAL_MINUTES)
        time.sleep(CHECK_INTERVAL_MINUTES * 60)


if __name__ == "__main__":
    main()
