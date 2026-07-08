"""
conversation_handlers.py -- multi-turn reply logic for the bot.

Exposes respond(state, merchant_message, merchant=None) -> dict, where `state` is a plain
dict the caller persists per conversation_id (see bot.py). This module implements the
"open challenges" from challenge-brief.md Sec.12:
  1. Auto-reply detection (same message verbatim 3x -> treat as auto-reply, exit gracefully)
  2. Intent-transition handling ("yes let's do it" -> action mode immediately)
  3. Knowing when to stop (hostile / repeated non-response / explicit STOP)
  4. Staying on-mission through hostility or off-topic curveballs

Classification (auto-reply? hostile? intent-accept?) stays rule-based/regex -- that's
structural routing, not prose, and needs to be fast + auditable. The actual TEXT sent in
each situation is AI-generated via composer.generate_situational_reply() (Gemini), not a
fixed string -- see composer.py for the prompt and fallback behavior.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from composer import generate_situational_reply

# --------------------------------------------------------------------------------------
# Lightweight, transparent classifiers (regex/keyword based -- deterministic and auditable,
# which the judge's rationale field can point back to).
# --------------------------------------------------------------------------------------

STOP_WORDS = {"stop", "unsubscribe", "band karo", "mat bhejo", "no thanks", "not interested"}

HOSTILE_MARKERS = [
    "spam", "useless", "harass", "stupid", "idiot", "shut up", "f*ck", "fuck",
    "bakwas", "bewakoof", "chutiya",
]

INTENT_ACCEPT_MARKERS = [
    "yes", "ok let's", "okay let's", "let's do it", "lets do it", "go ahead",
    "sounds good", "sure do it", "haan kar do", "kar do", "chalo kar do",
    "please proceed", "proceed", "confirm", "book it", "yes please", "i want to join",
    "join karna hai", "start karo",
]

OFF_TOPIC_MARKERS = ["gst", "income tax", "loan", "insurance claim", "visa", "passport"]


def _norm(msg: str) -> str:
    return re.sub(r"\s+", " ", msg.strip().lower())


def _looks_like_auto_reply(msg: str) -> bool:
    canned_signals = [
        "thank you for contacting", "we will get back to you", "automated assistant",
        "aapki jaankari ke liye", "team tak pahuncha", "hamari team",
        "this is an automated",
    ]
    low = _norm(msg)
    return any(sig in low for sig in canned_signals)


def new_state(merchant_id: str, conversation_id: str) -> dict:
    return {
        "merchant_id": merchant_id,
        "conversation_id": conversation_id,
        "turns": [],              # list of {"from": "vera"|"merchant", "body": str}
        "auto_reply_streak": 0,
        "unanswered_nudges": 0,
        "ended": False,
        "mode": "pitch",          # "pitch" | "action"
    }


def respond(state: dict, merchant_message: str, merchant: Optional[dict] = None) -> dict:
    """Given the running conversation state and the merchant's latest message,
    decide the bot's next move: send / wait / end. `merchant` (optional) grounds the
    generated reply text with the merchant's real name."""
    merchant_name = (merchant or {}).get("identity", {}).get("owner_first_name") or \
                     (merchant or {}).get("identity", {}).get("name") or "there"

    if state.get("ended"):
        return {"action": "end", "rationale": "Conversation already concluded; not re-engaging."}

    state.setdefault("turns", [])
    norm_msg = _norm(merchant_message)

    # 1. Explicit opt-out -- always honor immediately, no further nudges.
    if any(w in norm_msg for w in STOP_WORDS):
        state["ended"] = True
        return {
            "action": "end",
            "rationale": "Merchant explicitly opted out / said not interested; exiting immediately per compliance.",
        }

    # 2. Auto-reply detection -- same canned text, or literal repeat of merchant's own prior message.
    prior_merchant_msgs = [t["body"] for t in state["turns"] if t["from"] == "merchant"]
    is_repeat = norm_msg in {_norm(m) for m in prior_merchant_msgs}
    if _looks_like_auto_reply(merchant_message) or is_repeat:
        state["auto_reply_streak"] += 1
    else:
        state["auto_reply_streak"] = 0

    state["turns"].append({"from": "merchant", "body": merchant_message})

    if state["auto_reply_streak"] >= 3:
        state["ended"] = True
        body = generate_situational_reply("graceful_exit_autoreply", merchant_name)
        state["turns"].append({"from": "vera", "body": body})
        return {
            "action": "end",
            "body": body,
            "rationale": "Detected 3+ verbatim/canned auto-replies; stopping to avoid wasting turns, per anti-auto-reply-pollution guidance.",
        }

    if state["auto_reply_streak"] in (1, 2):
        situation = "auto_reply_probe_2" if state["auto_reply_streak"] == 2 else "auto_reply_probe_1"
        body = generate_situational_reply(situation, merchant_name)
        state["turns"].append({"from": "vera", "body": body})
        return {
            "action": "send",
            "body": body,
            "cta": "open_ended",
            "rationale": f"Auto-reply suspected (streak={state['auto_reply_streak']}); probing once more before exiting gracefully.",
        }

    # 3. Hostility -- apologize once, stay polite, and disengage if hostility persists.
    if any(w in norm_msg for w in HOSTILE_MARKERS):
        hostile_count = sum(1 for t in state["turns"] if t["from"] == "merchant" and
                             any(w in _norm(t["body"]) for w in HOSTILE_MARKERS))
        if hostile_count >= 2:
            state["ended"] = True
            body = generate_situational_reply("hostile_persistent_exit", merchant_name)
            state["turns"].append({"from": "vera", "body": body})
            return {"action": "end", "body": body,
                    "rationale": "Repeated hostility; disengaging politely rather than persisting."}
        situation = "off_topic_redirect" if any(w in norm_msg for w in OFF_TOPIC_MARKERS) else "hostile_apology"
        body = generate_situational_reply(situation, merchant_name)
        state["turns"].append({"from": "vera", "body": body})
        return {"action": "send", "body": body, "cta": "none",
                "rationale": "Acknowledged hostility, apologized once, and offered a clean exit rather than pushing further."}

    # 4. Intent transition -- merchant explicitly said yes/go-ahead: switch straight to action mode.
    if any(m in norm_msg for m in INTENT_ACCEPT_MARKERS):
        state["mode"] = "action"
        body = generate_situational_reply("intent_transition", merchant_name)
        state["turns"].append({"from": "vera", "body": body})
        return {"action": "send", "body": body, "cta": "none",
                "rationale": "Merchant gave explicit go-ahead; switched immediately from pitch to action mode, no further qualifying questions."}

    # 5. Off-topic curveball while otherwise on-mission -- answer briefly, redirect.
    if any(w in norm_msg for w in OFF_TOPIC_MARKERS):
        body = generate_situational_reply("off_topic_redirect", merchant_name)
        state["turns"].append({"from": "vera", "body": body})
        return {"action": "send", "body": body, "cta": "open_ended",
                "rationale": "Off-topic request outside scope; answered briefly and redirected back to the core mission without refusing rudely."}

    # 6. Default -- plain engaged reply, advance the conversation one step.
    body = generate_situational_reply("default_ack", merchant_name)
    state["turns"].append({"from": "vera", "body": body})
    return {"action": "send", "body": body, "cta": "open_ended",
            "rationale": "Neutral engaged reply; advancing conversation while leaving room for merchant steer."}
