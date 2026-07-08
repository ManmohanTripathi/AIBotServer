"""
bot.py — magicpin AI Challenge submission server.

Implements the 5-endpoint contract from challenge-testing-brief.md:
  POST /v1/context   — idempotent context push (category/merchant/customer/trigger)
  POST /v1/tick       — periodic wake-up; bot may initiate messages
  POST /v1/reply      — respond to a merchant/customer reply
  GET  /v1/healthz    — liveness probe
  GET  /v1/metadata   — bot identity

Run:
    pip install fastapi uvicorn --break-system-packages
    export USE_LLM_POLISH=true            # optional
    export ANTHROPIC_API_KEY=sk-ant-...   # optional (only needed if USE_LLM_POLISH=true)
    uvicorn bot:app --host 0.0.0.0 --port 8080
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel

from composer import compose_message
from conversation_handlers import new_state, respond as ch_respond

app = FastAPI(title="Vera-beater bot")
START_TIME = time.time()

# --------------------------------------------------------------------------------------
# In-memory state (fine for the 60-min test window; swap for Redis/SQLite for real prod)
# --------------------------------------------------------------------------------------

# (scope, context_id) -> {"version": int, "payload": dict}
contexts: dict[tuple[str, str], dict] = {}

# conversation_id -> conversation_handlers state dict
conversations: dict[str, dict] = {}

# suppression_key -> set of conversation_ids already sent (dedup across ticks)
sent_suppression_keys: set[str] = set()

# merchant_id -> count of consecutive un-replied nudges (graceful-stop bookkeeping)
unanswered_nudges: dict[str, int] = {}

MAX_UNANSWERED_NUDGES = 3
MAX_ACTIONS_PER_TICK = 20


def _get(scope: str, context_id: str) -> Optional[dict]:
    entry = contexts.get((scope, context_id))
    return entry["payload"] if entry else None


# --------------------------------------------------------------------------------------
# GET /v1/healthz
# --------------------------------------------------------------------------------------

@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _cid) in contexts.keys():
        counts[scope] = counts.get(scope, 0) + 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


# --------------------------------------------------------------------------------------
# GET /v1/metadata
# --------------------------------------------------------------------------------------

@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Mazing",
        "team_members": ["Manmohan Mani Tripathi"],
        "model": "gemini-2.0-flash (primary) + deterministic grounded fallback",
        "approach": (
            "Every message is written by Gemini (temperature=0, JSON response mode), "
            "grounded strictly in facts extracted from the pushed contexts (no field the "
            "model wasn't given can appear in the output). A deterministic template fallback "
            "activates only if the Gemini call fails, times out, or no API key is configured, "
            "so the bot always returns a valid response inside the 30s budget. Stateful "
            "multi-turn handler (also Gemini-authored per-situation) covers auto-reply "
            "detection, intent-transition routing, hostility handling, and graceful exits."
        ),
        "contact_email": "team@example.com",
        "version": "1.0.0",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------------------------------------------
# POST /v1/context
# --------------------------------------------------------------------------------------

class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


@app.post("/v1/context")
async def push_context(body: CtxBody):
    if body.scope not in ("category", "merchant", "customer", "trigger"):
        return {"accepted": False, "reason": "invalid_scope", "details": f"unknown scope {body.scope}"}

    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= body.version:
        return {"accepted": False, "reason": "stale_version", "current_version": cur["version"]}

    contexts[key] = {"version": body.version, "payload": body.payload}
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": datetime.now(timezone.utc).isoformat(),
    }


# --------------------------------------------------------------------------------------
# POST /v1/tick
# --------------------------------------------------------------------------------------

class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


def _resolve_contexts_for_trigger(trigger: dict) -> tuple[Optional[dict], Optional[dict], Optional[dict]]:
    merchant_id = trigger.get("merchant_id") or trigger.get("payload", {}).get("merchant_id")
    customer_id = trigger.get("customer_id")
    merchant = _get("merchant", merchant_id) if merchant_id else None
    category = _get("category", merchant.get("category_slug")) if merchant else None
    customer = _get("customer", customer_id) if customer_id else None
    return merchant, category, customer


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions: list[dict] = []

    for trg_id in body.available_triggers:
        if len(actions) >= MAX_ACTIONS_PER_TICK:
            break

        trigger = _get("trigger", trg_id)
        if not trigger:
            continue

        merchant, category, customer = _resolve_contexts_for_trigger(trigger)
        if not merchant or not category:
            continue  # can't compose responsibly without both — skip rather than fabricate

        suppression_key = trigger.get("suppression_key", f"{trigger.get('kind')}:{merchant['merchant_id']}")
        if suppression_key in sent_suppression_keys:
            continue  # already sent this exact trigger instance — avoid spam/repeat

        merchant_id = merchant["merchant_id"]
        if unanswered_nudges.get(merchant_id, 0) >= MAX_UNANSWERED_NUDGES:
            continue  # graceful stop after repeated silence, per §12.5 of the brief

        # gather what's already been sent to this merchant so we never repeat verbatim
        history_bodies = tuple(
            h.get("body", "") for h in merchant.get("conversation_history", []) if h.get("from") == "vera"
        )

        composed = compose_message(
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            sent_before=history_bodies,
            is_first_touch=len(history_bodies) == 0,
        )

        conversation_id = f"conv_{merchant_id}_{trg_id}"
        conversations[conversation_id] = new_state(merchant_id, conversation_id)
        conversations[conversation_id]["turns"].append({"from": "vera", "body": composed["body"]})

        sent_suppression_keys.add(suppression_key)
        unanswered_nudges[merchant_id] = unanswered_nudges.get(merchant_id, 0) + 1

        action = {
            "conversation_id": conversation_id,
            "merchant_id": merchant_id,
            "customer_id": customer.get("customer_id") if customer else None,
            "send_as": composed["send_as"],
            "trigger_id": trg_id,
            "template_name": composed.get("template_name", f"vera_{trigger.get('kind')}_v1"),
            "template_params": composed.get("template_params", []),
            "body": composed["body"],
            "cta": composed["cta"],
            "suppression_key": suppression_key,
            "rationale": composed["rationale"],
        }
        actions.append(action)

    return {"actions": actions}


# --------------------------------------------------------------------------------------
# POST /v1/reply
# --------------------------------------------------------------------------------------

class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    state = conversations.get(body.conversation_id)
    if state is None:
        state = new_state(body.merchant_id or "", body.conversation_id)
        conversations[body.conversation_id] = state

    # a genuine reply resets the "unanswered nudge" counter for this merchant
    if body.merchant_id:
        unanswered_nudges[body.merchant_id] = 0

    merchant = _get("merchant", body.merchant_id) if body.merchant_id else None
    result = ch_respond(state, body.message, merchant=merchant)

    if result["action"] == "send":
        state["turns"].append({"from": "vera", "body": result["body"]})

    return result


# --------------------------------------------------------------------------------------
# POST /v1/teardown (optional, per §11 of the testing brief)
# --------------------------------------------------------------------------------------

@app.post("/v1/teardown")
async def teardown():
    contexts.clear()
    conversations.clear()
    sent_suppression_keys.clear()
    unanswered_nudges.clear()
    return {"status": "wiped"}
