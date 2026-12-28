import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm_utils import chat, chat_json  # noqa: E402

CONFIDENCE_THRESHOLD = 0.6
APPROVAL_LIMIT = 50  # refunds above this need a human
ANGRY_WORDS = ("furious", "angry", "unacceptable", "terrible", "worst", "scam",
               "lawyer", "sue", "sued", "suing", "ridiculous", "disgusted", "fed up", "cancel everything")


class TicketState(TypedDict, total=False):
    ticket: str
    category: str      # billing / tech / general
    confidence: float
    reasoning: str
    sentiment: str     # angry / neutral
    route: str         # billing / tech / low_conf
    response: str
    status: str        # resolved / escalated / awaiting_customer
    handled_by: str


# ---------- mocked tools (swap for real APIs later) ----------
ORDERS = {
    "1001": {"item": "Pro plan (monthly)", "amount": 29.00, "charges": 2, "date": "2026-10-02"},
    "1002": {"item": "Annual plan", "amount": 240.00, "charges": 1, "date": "2026-09-15"},
}


def get_order(order_id: str) -> dict:
    """Look up an order. Example: get_order('1001') -> {'item': ..., 'amount': ...}"""
    return ORDERS.get(order_id, {})


def issue_refund(order_id: str, amount: float) -> dict:
    """Issue a refund (mock). Example: issue_refund('1001', 29.0)."""
    return {"order_id": order_id, "refunded": amount, "needs_manager": amount > APPROVAL_LIMIT}


KB = {
    "login": "1) Reset password via 'Forgot password'. 2) Clear browser cache/cookies. 3) Try incognito window. 4) Check the account email is verified.",
    "crash": "1) Update the app to the latest version. 2) Clear app cache. 3) Reinstall. 4) Send logs via Settings > Help > Export logs.",
    "slow": "1) Check status page. 2) Disable VPN/extensions. 3) Test on another network. 4) Clear cache.",
    "upload": "1) Check file is under 25 MB. 2) Supported formats: PDF, PNG, JPG, CSV. 3) Retry on another browser.",
}


def search_kb(query: str) -> str:
    """Keyword lookup in the knowledge base. Example: search_kb('cannot login')."""
    hits = [v for k, v in KB.items() if k in query.lower()]
    return "\n".join(hits) if hits else "No matching KB article."


# ---------- nodes ----------
CLASSIFY_PROMPT = (
    "Classify this support ticket into exactly one category: billing, tech, or general. "
    "Also return a confidence score 0-1. If confidence < 0.6, category must be 'general'. "
    'Respond as JSON: {"category": "...", "confidence": 0.0, "reasoning": "..."}.'
)


def classify_ticket(state: TicketState) -> TicketState:
    ticket = state["ticket"]
    sentiment = "angry" if any(re.search(rf"\b{re.escape(w)}\b", ticket.lower()) for w in ANGRY_WORDS) else "neutral"
    try:
        out = chat_json(CLASSIFY_PROMPT, ticket)
        category = str(out.get("category", "general")).lower().strip()
        confidence = float(out.get("confidence", 0))
        reasoning = str(out.get("reasoning", ""))
    except Exception as e:  # malformed output must never crash the router
        print(f"[classify] LLM error: {e}")
        category, confidence, reasoning = "general", 0.0, f"classifier failed: {e}"

    if category not in ("billing", "tech", "general"):
        category = "general"
    # Route is derived and validated in code so the conditional edge never KeyErrors.
    if sentiment == "angry" or category == "general" or confidence < CONFIDENCE_THRESHOLD:
        route = "low_conf"
    else:
        route = category
    print(f"[classify] category={category} conf={confidence:.2f} sentiment={sentiment} -> route={route}")
    return {"category": category, "confidence": confidence, "reasoning": reasoning,
            "sentiment": sentiment, "route": route}


def billing_agent(state: TicketState) -> TicketState:
    ticket = state["ticket"]
    m = re.search(r"(?:\border\s*(?:id|number|no\.?)?\s*#?\s*|#)(\d{4})\b", ticket, re.IGNORECASE)
    if not m:  # never guess an order
        return {"response": "Please share your order number (for example: order 1001) so we can check it.",
                "status": "awaiting_customer", "handled_by": "billing_agent"}

    order_id = m.group(1)
    order = get_order(order_id)
    if not order:  # unknown order -> a person should look
        return human_escalation(state)

    wants_refund = re.search(r"\b(refund|twice|double|duplicate)", ticket, re.IGNORECASE)
    refund = None
    if wants_refund and order.get("charges", 1) > 1:  # refund ONE extra charge
        if order["amount"] > APPROVAL_LIMIT:  # do not pay out before a human approves
            return human_escalation(state)
        refund = issue_refund(order_id, order["amount"])

    facts = {"order": order, "refund_issued": refund}
    system = (
        "You handle billing tickets: refunds, invoices, plan changes. "
        "Use ONLY the facts provided; do not invent amounts. "
        "If refund_issued is present, tell the customer that exact amount was refunded. "
        "If it is null, do not say or imply that any money was refunded. "
        "Be brief and polite."
    )
    user = f"Ticket: {ticket}\nFacts: {json.dumps(facts)}"
    return {"response": chat(system, user), "status": "resolved", "handled_by": "billing_agent"}


def tech_agent(state: TicketState) -> TicketState:
    kb = search_kb(state["ticket"])
    system = (
        "You handle technical support tickets. Walk the user through the standard "
        "troubleshooting steps for their issue type before suggesting escalation. Be concrete - "
        "no 'have you tried restarting' without specifics."
    )
    user = f"Ticket: {state['ticket']}\nKnowledge base result:\n{kb}"
    return {"response": chat(system, user), "status": "resolved", "handled_by": "tech_agent"}


def human_escalation(state: TicketState) -> TicketState:
    summary = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "ticket": state["ticket"],
        "category": state.get("category"),
        "confidence": state.get("confidence"),
        "sentiment": state.get("sentiment"),
        "classifier_reasoning": state.get("reasoning"),
    }
    out = Path(__file__).parent / "escalations.jsonl"  # stand-in for a Slack channel / queue
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    print(f"[escalate] queued for a human -> {out.name}")
    return {
        "response": "Thanks for reaching out - a member of our team will contact you shortly.",
        "status": "escalated",
        "handled_by": "human_escalation",
    }