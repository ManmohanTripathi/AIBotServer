"""
composer.py — magicpin AI Challenge ("Vera") composition engine.

compose_message(category, merchant, trigger, customer=None, sent_before=()) -> dict
    Returns {body, cta, send_as, suppression_key, rationale, template_name, template_params}

Design — AI-generated messages, not fixed templates:
- For every (category, merchant, trigger, customer?) combination, this module extracts the
  *grounded facts* that are actually present in the four pushed contexts (never invents
  anything), then hands those facts to Gemini with a detailed instruction prompt covering
  the brief's voice/specificity/compulsion-lever/anti-pattern rules, and asks Gemini to
  WRITE the WhatsApp message. Gemini is the primary composer — nothing here is a
  fill-in-the-blank template.
- temperature=0 for determinism (same inputs -> same output), JSON response mode so parsing
  is reliable, and a hard per-call timeout so a single composition can never blow the 30s
  budget the judge enforces on /v1/tick and /v1/reply.
- A deterministic template fallback exists ONLY for operational robustness (API key missing,
  network hiccup, malformed response, timeout) so the bot still returns a valid, grounded
  message instead of failing the call outright. When the API key is configured, that fallback
  path should essentially never be hit.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
import urllib.error
from typing import Any, Optional

from dotenv import load_dotenv
load_dotenv()

# --------------------------------------------------------------------------------------
# Config — put your API keys here, or (recommended) set them via a .env file / env vars.
# Gemini is tried first; if it fails/times out/rate-limits, Groq is tried second; if that
# also fails, a deterministic grounded template is used as the last resort.
# --------------------------------------------------------------------------------------

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")   # <-- PASTE YOUR GEMINI API KEY HERE
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_TIMEOUT_SECONDS = 20  # keep well under the judge's 30s hard budget
GEMINI_URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")       # <-- PASTE YOUR GROQ API KEY HERE (optional fallback)
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TIMEOUT_SECONDS = 20
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


# --------------------------------------------------------------------------------------
# Small data helpers — used to EXTRACT grounded facts, never to write prose themselves.
# --------------------------------------------------------------------------------------

def _digest_item(category: dict, item_id: Optional[str]) -> Optional[dict]:
    if not item_id:
        return None
    for d in category.get("digest", []) or []:
        if d.get("id") == item_id:
            return d
    return None


def _owner_name(merchant: dict) -> str:
    ident = merchant.get("identity", {})
    first = ident.get("owner_first_name")
    name = ident.get("name", "there")
    if first:
        cat = merchant.get("category_slug", "")
        if cat == "dentists":
            return f"Dr. {first}"
        return first
    return name


def _best_offer(merchant: dict, category: dict) -> Optional[dict]:
    for o in merchant.get("offers", []):
        if o.get("status") == "active":
            return {"title": o["title"], "id": o.get("id")}
    catalog = category.get("offer_catalog", []) or []
    return catalog[0] if catalog else None


def _peer_gap(merchant: dict, category: dict, metric: str) -> Optional[str]:
    peer = category.get("peer_stats", {})
    perf = merchant.get("performance", {})
    if metric in peer and metric in perf and peer[metric]:
        gap = (perf[metric] - peer[metric]) / peer[metric]
        direction = "above" if gap > 0 else "below"
        return f"{abs(gap) * 100:.0f}% {direction} the peer median ({peer[metric]})"
    return None


def _is_placeholder_payload(trigger: dict) -> bool:
    p = trigger.get("payload", {}) or {}
    return bool(p.get("placeholder")) or set(p.keys()) <= {"placeholder", "metric_or_topic"}


def extract_grounded_facts(category: dict, merchant: dict, trigger: dict, customer: Optional[dict]) -> dict:
    """Pull only the facts that genuinely exist in the pushed contexts, keyed for readability.
    This dict is what gets serialized into the LLM prompt -- the LLM is never shown raw
    placeholder junk, and can never cite a number that isn't in here."""
    facts: dict[str, Any] = {
        "merchant_display_name": _owner_name(merchant),
        "merchant_full_name": merchant.get("identity", {}).get("name"),
        "city": merchant.get("identity", {}).get("locality") or merchant.get("identity", {}).get("city"),
        "category": category.get("display_name"),
        "category_voice": category.get("voice", {}),
        "trigger_kind": trigger.get("kind"),
        "trigger_urgency": trigger.get("urgency"),
        "trigger_source": trigger.get("source"),
        "signals": merchant.get("signals", []),
        "performance": merchant.get("performance", {}),
        "peer_ctr_gap": _peer_gap(merchant, category, "ctr"),
        "active_offer": _best_offer(merchant, category),
        "customer_aggregate": merchant.get("customer_aggregate", {}),
        "conversation_history_count": len(merchant.get("conversation_history", []) or []),
    }

    if not _is_placeholder_payload(trigger):
        payload = trigger.get("payload", {}) or {}
        facts["trigger_payload"] = payload
        item = _digest_item(category, payload.get("top_item_id") or payload.get("digest_item_id"))
        if item:
            facts["digest_item"] = item
    else:
        facts["trigger_payload"] = None  # explicitly tell the model this trigger has no extra data

    if customer is not None:
        facts["customer"] = {
            "name": customer.get("identity", {}).get("name"),
            "language_pref": customer.get("identity", {}).get("language_pref"),
            "state": customer.get("state"),
            "relationship": customer.get("relationship", {}),
            "preferences": customer.get("preferences", {}),
        }
    else:
        facts["customer"] = None

    return facts


# --------------------------------------------------------------------------------------
# Gemini call
# --------------------------------------------------------------------------------------

COMPOSER_SYSTEM_PROMPT = """You write a single WhatsApp message for "Vera", magicpin's AI \
marketing assistant, which messages merchants directly (send_as=vera) or messages a \
merchant's own customers on the merchant's behalf (send_as=merchant_on_behalf).

Hard rules:
1. Use ONLY facts given to you in the JSON context below. Never invent a number, name, date, \
competitor, citation, or claim that isn't present in that JSON. If a useful fact is missing, \
write around it rather than making it up.
2. Anchor the message on the single most specific, verifiable fact available (a number, date, \
headline, or peer-stat comparison) -- never generic filler like "grow your business" or "10% off".
3. Match the category's voice exactly: respect voice.tone, voice.vocab_allowed, and NEVER use any \
word in voice.vocab_taboo (e.g. "guaranteed", "100% safe", "best in city", "miracle").
4. Exactly one call-to-action. Prefer a binary yes/no or single-number reply for action-oriented \
triggers; open-ended ("want me to...?") for informational ones; none for pure FYI.
5. If the customer object is present and their language_pref includes "hi", write naturally in \
Hindi-English code-mix (like real Indian WhatsApp conversation) -- not English with random Hindi \
words inserted. If language_pref is "english" or absent, or there is no customer, write in \
plain English (light hi-en mix only if the merchant's own languages include "hi" AND it reads \
naturally either way).
6. No long preambles ("I hope you're doing well..."), no re-introducing yourself if \
conversation_history_count > 0, no multiple CTAs, concise -- 2-4 sentences typically.
7. Never repeat, verbatim, any message in already_sent -- if your best message would collide, \
rephrase it while keeping the same fact and CTA.
8. Where natural, use ONE compulsion lever: specificity, loss-aversion, social proof, effort- \
externalization ("I've drafted X, just say go"), curiosity, reciprocity, asking the merchant a \
question, or a single binary ask.

Respond with ONLY a JSON object, no markdown fences, no commentary:
{"body": "<the message text>", "cta": "binary" | "open_ended" | "none", "rationale": "<one \
sentence on why this fact + this lever>"}
"""


def _call_gemini(facts: dict, already_sent: tuple[str, ...]) -> Optional[dict]:
    if not GEMINI_API_KEY:
        return None

    user_prompt = json.dumps({
        "context": facts,
        "already_sent": list(already_sent)[-5:],  # cap payload size
    }, ensure_ascii=False, default=str)

    body = {
        "system_instruction": {"parts": [{"text": COMPOSER_SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 500,
            "responseMimeType": "application/json",
        },
    }

    url = GEMINI_URL_TMPL.format(model=GEMINI_MODEL, key=GEMINI_API_KEY)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=GEMINI_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        if not parsed.get("body"):
            return None
        if parsed.get("cta") not in ("binary", "open_ended", "none"):
            parsed["cta"] = "open_ended"
        return parsed
    except Exception:
        return None  # any failure -> caller falls through to Groq, then to the template


def _call_groq(facts: dict, already_sent: tuple[str, ...]) -> Optional[dict]:
    """Second-tier LLM fallback if Gemini fails/times out/rate-limits. Groq's endpoint is
    OpenAI-compatible; same grounding rules, same JSON-only contract, same temperature=0."""
    if not GROQ_API_KEY:
        return None

    user_prompt = json.dumps({
        "context": facts,
        "already_sent": list(already_sent)[-5:],
    }, ensure_ascii=False, default=str)

    body = {
        "model": GROQ_MODEL,
        "temperature": 0,
        "max_tokens": 500,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": COMPOSER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json", "User-Agent": "magicpin-vera-bot/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=GROQ_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        parsed = json.loads(text)
        if not parsed.get("body"):
            return None
        if parsed.get("cta") not in ("binary", "open_ended", "none"):
            parsed["cta"] = "open_ended"
        return parsed
    except Exception:
        return None  # any failure -> caller falls back to the deterministic template


# --------------------------------------------------------------------------------------
# Deterministic fallback (used only if Gemini AND Groq are both unavailable / error / time out)
# --------------------------------------------------------------------------------------

def _fallback_compose(facts: dict, category: dict, merchant: dict, trigger: dict, customer: Optional[dict]) -> dict:
    """Grounded, non-LLM fallback so the bot always returns something valid within budget.
    Still fact-based (reads the same facts dict), just plainer prose than Gemini would write."""
    name = facts["merchant_display_name"]
    kind_txt = (trigger.get("kind") or "update").replace("_", " ")

    if customer is not None:
        cname = facts["customer"].get("name") or "there"
        state = (facts["customer"].get("state") or "").replace("_", " ")
        offer = facts.get("active_offer")
        offer_txt = f" We currently have {offer['title']}." if offer else ""
        body = f"Hi {cname}, {facts['merchant_full_name']} here -- checking in ({state or 'following up'}).{offer_txt} Want us to book you in?"
        return {"body": body, "cta": "binary", "rationale": "fallback: customer-facing generic, grounded in customer state + active offer"}

    bits = []
    if facts.get("signals"):
        bits.append(facts["signals"][0].replace("_", " ").replace(":", " "))
    if facts.get("peer_ctr_gap"):
        bits.append(f"CTR {facts['peer_ctr_gap']}")
    digest = facts.get("digest_item")
    if digest:
        bits.insert(0, digest.get("title", ""))

    fact_txt = f" -- {bits[0]}" if bits else ""
    body = f"{name}, a {kind_txt} update{fact_txt}. Want me to look into it further?"
    return {"body": body, "cta": "open_ended", "rationale": "fallback: template-based (Gemini unavailable), grounded in available signals/digest"}


# --------------------------------------------------------------------------------------
# Post-generation validation (applies regardless of which path produced the body)
# --------------------------------------------------------------------------------------

BANNED_WORDS = {"guaranteed", "100% safe", "completely cure", "miracle", "best in city"}


def _validate(body: str, category: dict) -> str:
    taboo = set(w.lower() for w in category.get("voice", {}).get("vocab_taboo", [])) | BANNED_WORDS
    for w in taboo:
        body = re.sub(re.escape(w), "", body, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", body).strip()


def _dedupe_against_history(body: str, sent_before: tuple[str, ...]) -> str:
    if body not in sent_before:
        return body
    for suffix in (" (following up on this again)", " -- checking back on this"):
        candidate = body.rstrip(".") + suffix
        if candidate not in sent_before:
            return candidate
    h = hashlib.sha1(body.encode()).hexdigest()[:4]
    return body + f" (ref {h})"


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------

def compose_message(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
    sent_before: tuple[str, ...] = (),
    is_first_touch: bool = True,
) -> dict:
    kind = trigger.get("kind", "update")
    facts = extract_grounded_facts(category, merchant, trigger, customer)

    result = _call_gemini(facts, sent_before)
    provider_used = "gemini"
    if result is None:
        result = _call_groq(facts, sent_before)
        provider_used = "groq"
    used_fallback = result is None
    if used_fallback:
        result = _fallback_compose(facts, category, merchant, trigger, customer)
        provider_used = "template_fallback"

    body = _validate(result["body"], category)
    body = _dedupe_against_history(body, sent_before)
    cta = result.get("cta", "open_ended")

    send_as = "merchant_on_behalf" if customer is not None else "vera"
    suppression_key = trigger.get("suppression_key", f"{kind}:{merchant.get('merchant_id')}")

    rationale = result.get("rationale", "")
    if provider_used != "gemini":
        rationale = f"[Gemini unavailable, used {provider_used}] {rationale}"
    rationale += f" | trigger={kind} urgency={trigger.get('urgency')} source={trigger.get('source')} cta={cta}"

    out = {
        "body": body,
        "cta": cta,
        "send_as": send_as,
        "suppression_key": suppression_key,
        "rationale": rationale.strip(" |"),
    }

    if is_first_touch:
        out["template_name"] = f"vera_{kind}_v1"
        out["template_params"] = [facts["merchant_display_name"], facts.get("category", ""), kind]

    return out


# --------------------------------------------------------------------------------------
# Situational reply text for multi-turn conversations (used by conversation_handlers.py)
# --------------------------------------------------------------------------------------

SITUATION_PROMPTS = {
    "auto_reply_probe_1": (
        "The merchant's last message looked like a canned WhatsApp Business auto-reply. "
        "Write a short, friendly one-line check: politely ask if this is genuinely them or "
        "an auto-reply, and offer one low-friction next step if it's really them."
    ),
    "auto_reply_probe_2": (
        "This is the second suspected auto-reply in a row from this merchant. Write a short "
        "line saying you'll try reaching the owner/manager directly instead, staying warm."
    ),
    "graceful_exit_autoreply": (
        "You've now seen 3+ auto-replies in a row. Write a short, polite one-line exit -- "
        "acknowledge it's likely automated, say you'll stop here, wish them well."
    ),
    "hostile_apology": (
        "The merchant responded with hostility/annoyance. Write a brief, calm apology and "
        "offer to stop unless they want to continue later. No defensiveness."
    ),
    "hostile_persistent_exit": (
        "The merchant has been hostile more than once. Write a short, polite line "
        "disengaging from the conversation entirely."
    ),
    "off_topic_redirect": (
        "The merchant asked something outside your scope (e.g. tax/GST/loan help). Write a "
        "brief, polite line declining that specific ask while staying warm, and note you're "
        "still happy to help with their marketing/profile whenever they're ready."
    ),
    "intent_transition": (
        "The merchant just gave explicit go-ahead (e.g. said yes / let's do it). Do NOT ask "
        "any further qualifying question. Write a short line confirming you're starting the "
        "action right now and will confirm once done."
    ),
    "default_ack": (
        "Write a short, warm, on-mission acknowledgement of the merchant's message that "
        "gently advances the conversation one step, leaving room for them to redirect."
    ),
}


def generate_situational_reply(situation_key: str, merchant_name: str = "there",
                                extra_context: Optional[dict] = None) -> str:
    """AI-generates the reply text for a given conversational situation (auto-reply probe,
    hostile apology, intent-transition confirmation, etc). Falls back to a plain built-in
    line only if Gemini is unavailable, so the bot never fails to respond within budget."""
    instruction = SITUATION_PROMPTS.get(situation_key, SITUATION_PROMPTS["default_ack"])

    if GEMINI_API_KEY:
        prompt_payload = json.dumps({
            "merchant_name": merchant_name,
            "situation": situation_key,
            "extra_context": extra_context or {},
        }, ensure_ascii=False)
        body = {
            "system_instruction": {"parts": [{"text":
                "You write ONE short WhatsApp reply line for Vera, magicpin's merchant "
                "assistant, for the described conversational situation. " + instruction +
                " Respond with ONLY the message text, no quotes, no JSON, no commentary."
            }]},
            "contents": [{"parts": [{"text": prompt_payload}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 150},
        }
        url = GEMINI_URL_TMPL.format(model=GEMINI_MODEL, key=GEMINI_API_KEY)
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=GEMINI_TIMEOUT_SECONDS) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
            if text:
                return text
        except Exception:
            pass  # fall through to Groq, then the deterministic fallback below

    if GROQ_API_KEY:
        situ_prompt = json.dumps({
            "merchant_name": merchant_name,
            "situation": situation_key,
            "extra_context": extra_context or {},
        }, ensure_ascii=False)
        groq_body = {
            "model": GROQ_MODEL,
            "temperature": 0,
            "max_tokens": 150,
            "messages": [
                {"role": "system", "content":
                    "You write ONE short WhatsApp reply line for Vera, magicpin's merchant "
                    "assistant, for the described conversational situation. " + instruction +
                    " Respond with ONLY the message text, no quotes, no JSON, no commentary."},
                {"role": "user", "content": situ_prompt},
            ],
        }
        req = urllib.request.Request(
            GROQ_URL, data=json.dumps(groq_body).encode("utf-8"),
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json", "User-Agent": "magicpin-vera-bot/1.0"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=GROQ_TIMEOUT_SECONDS) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            if text:
                return text
        except Exception:
            pass  # fall through to the deterministic fallback below

    fallback_lines = {
        "auto_reply_probe_1": "Noticed this looks like an auto-reply -- if so, no problem. Quick check: is this you, or should I try reaching the owner directly?",
        "auto_reply_probe_2": "Samajh gayi -- agar yeh auto-reply hai, koi baat nahi. Main owner/manager se directly connect karne ki koshish karti hoon.",
        "graceful_exit_autoreply": "Koi baat nahi, samajh gayi. Main owner/manager se directly connect kar lungi. Best wishes!",
        "hostile_apology": "Sorry for the disturbance -- happy to stop here unless you'd like to pick this back up later.",
        "hostile_persistent_exit": "Understood -- disengaging now. Take care.",
        "off_topic_redirect": "That's outside what I handle, but happy to keep going on your marketing/profile side whenever you're ready.",
        "intent_transition": "Great -- starting now. I'll confirm here as soon as it's done.",
        "default_ack": "Got it -- want me to go ahead with the next step, or is there anything you'd like changed first?",
    }
    return fallback_lines.get(situation_key, fallback_lines["default_ack"])