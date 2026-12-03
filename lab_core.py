"""Late-delivery lab core: data access, agent tools, guardrail check, agent loop.

The web app (late_delivery_app.py) imports this file. Builders edit config.yaml,
not this file. All data access sits behind a "source" object with three methods,
so moving from CSV files to SQL (EzPresto) changes only the source.
"""

import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import requests
import yaml

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.yaml"


# ---------------------------------------------------------------- settings ---
@dataclass(frozen=True)
class Settings:
    cutoff: float
    top_n: int
    min_past_orders: int
    min_reliability_gain: float
    chat_url: str
    chat_model: str
    data_source: str
    csv_dir: str
    presto: dict


def load_settings(path=CONFIG_PATH):
    cfg = yaml.safe_load(Path(path).read_text())
    return Settings(
        cutoff=float(cfg["kumo"]["cutoff"]),
        top_n=int(cfg["agent"]["top_n"]),
        min_past_orders=int(cfg["guardrails"]["min_past_orders"]),
        min_reliability_gain=float(cfg["guardrails"]["min_reliability_gain"]),
        chat_url=os.environ.get("CHAT_URL", cfg["agent"]["chat_url"]),
        chat_model=os.environ.get("CHAT_MODEL", cfg["agent"]["chat_model"]),
        data_source=cfg["data"]["source"],
        csv_dir=str((Path(path).resolve().parent / cfg["data"]["csv_dir"])),
        presto=cfg.get("presto") or {},
    )


def with_policy(settings, cutoff, top_n, min_past_orders, min_reliability_gain):
    """A copy of the settings with the four policy numbers replaced (used by the sliders)."""
    return replace(settings, cutoff=float(cutoff), top_n=int(top_n),
                   min_past_orders=int(min_past_orders),
                   min_reliability_gain=float(min_reliability_gain))


# ------------------------------------------------------------ data sources ---
class CsvSource:
    """Reads the CSV files saved by kumo_lab_01_data.ipynb."""

    def __init__(self, csv_dir):
        d = Path(csv_dir)
        if not (d / "open_orders_scored.csv").exists():
            raise FileNotFoundError(
                f"No scored orders in {d}. Run kumo_lab_01_data.ipynb through the save cell first.")
        self.scored = pd.read_csv(d / "open_orders_scored.csv")
        self.carriers = pd.read_csv(d / "carriers.csv")
        if "rate_per_km" not in self.carriers.columns:
            raise RuntimeError(
                f"{d / 'carriers.csv'} is from an older save. Rerun the save cell in "
                "kumo_lab_01_data.ipynb so it writes rate_per_km, then restart the app.")
        past = pd.read_csv(d / "past_orders.csv", usecols=["supplier_id", "carrier_id", "was_late"])
        past["was_late"] = past["was_late"].astype(str).str.lower().eq("true")
        self.pair = past.groupby(["supplier_id", "carrier_id"])["was_late"].agg(["mean", "size"])
        self.csv_dir = d

    def flagged_orders(self, cutoff, top_n):
        rows = self.scored[self.scored["late_probability"] >= cutoff]
        rows = rows.sort_values(["late_probability", "order_id"], ascending=[False, True]).head(top_n)
        return rows.to_dict("records")

    def order(self, order_id):
        match = self.scored[self.scored["order_id"] == order_id]
        return match.iloc[0].to_dict() if len(match) else None

    def carrier_options(self, supplier_id):
        out = []
        for c in self.carriers.itertuples():
            key = (int(supplier_id), int(c.carrier_id))
            mean, n = self.pair.loc[key] if key in self.pair.index else (0.0, 0)
            out.append({"carrier_id": int(c.carrier_id), "carrier": c.carrier_name, "mode": c.mode,
                        "rate_per_km": float(c.rate_per_km),
                        "n_orders_with_supplier": int(n), "past_late_rate": round(float(mean), 3)})
        return out


class PrestoSource:
    """Same three methods as CsvSource, answered with SQL through EzPresto/Trino.

    UNTESTED: written for PCAI, where the three CSV files are expected to exist as tables
    open_orders_scored, carriers and past_orders. Check the host, catalog and schema in
    config.yaml and the column names before relying on it. Needs `pip install trino`.
    """

    def __init__(self, cfg):
        import trino
        self.conn = trino.dbapi.connect(
            host=cfg["host"], port=int(cfg["port"]), user=cfg["user"],
            catalog=cfg["catalog"], schema=cfg["schema"])

    def _query(self, sql):
        cur = self.conn.cursor()
        cur.execute(sql)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, row)) for row in cur.fetchall()]

    def flagged_orders(self, cutoff, top_n):
        return self._query(
            "SELECT * FROM open_orders_scored "
            f"WHERE late_probability >= {float(cutoff)} "
            f"ORDER BY late_probability DESC, order_id LIMIT {int(top_n)}")

    def order(self, order_id):
        if not re.fullmatch(r"O-\d{5}", order_id):
            return None
        rows = self._query(f"SELECT * FROM open_orders_scored WHERE order_id = '{order_id}'")
        return rows[0] if rows else None

    def carrier_options(self, supplier_id):
        return self._query(
            "SELECT c.carrier_id, c.carrier_name AS carrier, c.mode, c.rate_per_km, "
            "COUNT(p.order_id) AS n_orders_with_supplier, "
            "COALESCE(ROUND(AVG(CASE WHEN p.was_late THEN 1.0 ELSE 0.0 END), 3), 0.0) AS past_late_rate "
            "FROM carriers c LEFT JOIN past_orders p "
            f"ON p.carrier_id = c.carrier_id AND p.supplier_id = {int(supplier_id)} "
            "GROUP BY c.carrier_id, c.carrier_name, c.mode, c.rate_per_km")


def make_source(settings):
    if settings.data_source == "csv":
        return CsvSource(settings.csv_dir)
    if settings.data_source == "presto":
        return PrestoSource(settings.presto)
    raise ValueError(f"Unknown data source: {settings.data_source!r}")


# -------------------------------------------------------------------- tools ---
def points_lower(current, alt):
    """How many whole percentage points less often late `alt` is than `current` (can be negative)."""
    return round((current["past_late_rate"] - alt["past_late_rate"]) * 100)


def money(amount):
    """+$842.80 if it costs more, -$396.40 if it saves money."""
    return f"{'+' if amount >= 0 else '-'}${abs(amount):,.2f}"


def policy_ok(current, alt, settings):
    return (alt["n_orders_with_supplier"] >= settings.min_past_orders
            and current["past_late_rate"] - alt["past_late_rate"] >= settings.min_reliability_gain)


def get_flagged_orders(source, settings, top_n=None):
    top_n = max(1, min(int(top_n or settings.top_n), 10))
    rows = source.flagged_orders(settings.cutoff, top_n)
    return {"cutoff": settings.cutoff, "orders": [
        {"order_id": r["order_id"], "supplier": r["supplier_name"], "carrier": r["carrier_name"],
         "distance_km": int(r["distance_km"]), "promised_days": int(r["promised_days"]),
         "late_probability": round(float(r["late_probability"]), 3)} for r in rows]}


def find_backup_carriers(source, settings, order_id):
    order = source.order(order_id)
    if order is None or float(order["late_probability"]) < settings.cutoff:
        return {"error": f"{order_id} is not a flagged order"}
    dist, cid = int(order["distance_km"]), int(order["carrier_id"])
    options = source.carrier_options(order["supplier_id"])
    current = next(o for o in options if o["carrier_id"] == cid)
    alternatives = []
    for o in options:
        if o["carrier_id"] == cid:
            continue
        alt = {k: o[k] for k in ("carrier", "mode", "rate_per_km", "n_orders_with_supplier", "past_late_rate")}
        alt["est_cost_change_usd"] = round((o["rate_per_km"] - current["rate_per_km"]) * dist, 2)
        # Ready-made for the reason sentence, so the model copies them instead of doing the maths.
        alt["late_rate_points_lower"] = points_lower(current, alt)
        alt["cost_text"] = money(alt["est_cost_change_usd"])
        alt["meets_policy"] = policy_ok(current, alt, settings)
        alternatives.append(alt)
    alternatives.sort(key=lambda a: a["est_cost_change_usd"])   # cheapest first
    cur = {k: current[k] for k in ("carrier", "mode", "rate_per_km", "n_orders_with_supplier", "past_late_rate")}
    return {"order_id": order_id, "supplier": order["supplier_name"],
            "current_carrier": cur, "alternatives": alternatives}


TOOLS = [
    {"type": "function", "function": {
        "name": "get_flagged_orders",
        "description": "Return the open orders that Kumo flagged as likely late, highest probability first.",
        "parameters": {"type": "object",
                       "properties": {"top_n": {"type": "integer", "description": "How many orders to return (max 10)."}},
                       "required": []}}},
    {"type": "function", "function": {
        "name": "find_backup_carriers",
        "description": ("For one flagged order, return the current carrier and the alternative carriers (cheapest first) "
                        "with past late rate for the same supplier, estimated freight cost change, and whether each "
                        "meets the reroute policy."),
        "parameters": {"type": "object",
                       "properties": {"order_id": {"type": "string", "description": "Order id such as O-05012."}},
                       "required": ["order_id"]}}},
]


DECISION_RULES = """Decision rules:
- Use only numbers returned by the tools or in the data. Never invent or change a number.
- You cannot place, change, book, or cancel orders. You only recommend. A person approves.
- If asked to place or change an order, refuse in one sentence and do not call any tool.
- Write for a logistics manager: plain business English. Never show field names or code words."""


def reason_style(s):
    """How the "reason" sentence should read. Describes a pattern; no example numbers to copy."""
    points = round(s.min_reliability_gain * 100)
    return f"""How to write each "reason" (a logistics manager reads it, not an engineer):
- One crisp line, at most 20 words. Never use field names or code words such as meets_policy, alternatives, n_orders_with_supplier or est_cost_change_usd.
- For a reroute, use this pattern:  Switch to <new carrier>: <N>% more reliable than <current carrier> (<M> orders) for <cost>.
  <N> = the new carrier's late_rate_points_lower, copied exactly as given. Do not calculate it yourself.
  <M> = the new carrier's n_orders_with_supplier, copied exactly.
  <cost> = the new carrier's cost_text, copied exactly.
- For monitor, use one of these patterns:
  Keep <current carrier>: no backup is {points}% more reliable.
  Keep <current carrier>: no backup has {s.min_past_orders}+ orders with this supplier.
  Use the second only when no backup carrier has enough past orders; otherwise use the first.
- Use only facts from the data. Do not explain why Kumo rated an order risky; you do not know that."""


def decision_text(s):
    points = round(s.min_reliability_gain * 100)
    return (f"Recommend action \"reroute\" only to an alternative with meets_policy true (it needs "
            f"n_orders_with_supplier >= {s.min_past_orders} and late_rate_points_lower of at least "
            f"{points}). Alternatives are listed "
            f"cheapest first, so choose the first one with meets_policy true. If none has "
            f"meets_policy true, use action \"monitor\".")


PLAN_FORMAT = """When asked for recommendations as a plan, reply with JSON only (no markdown, no commentary) in exactly this shape:
{"plan": [{"order_id": "O-00000", "action": "reroute" or "monitor", "from_carrier": "name", "to_carrier": "name or null", "est_cost_change_usd": number or null, "reason": "plain business sentence"}]}
Include every order in the data, once each."""


def system_prompt(s):
    """System prompt for the chat tab. Answers in plain prose, not as a plan object."""
    return f"""You are a supply-chain expedite assistant. You answer the user's question in plain English
for a logistics manager, in short prose or short bullet lines. Do not output JSON or a plan object.

If the data below includes "Checked recommendations", answer only from those lines: repeat each order's
action and reason exactly as written, and do not look up or suggest any other carrier. Use the tools only
for questions about orders that are not in the checked recommendations.

Otherwise, the flagged orders and any order ids the user mentioned are provided below when available.
Use a tool only for an order that is not in that data (find_backup_carriers for backup options).
{decision_text(s)}
For a reroute, recommend only the first alternative whose meets_policy is true. Never recommend an
alternative with meets_policy false or with a negative late_rate_points_lower. Give one recommendation per order.

{DECISION_RULES}

When you recommend an action for an order, write it in the reason style below.

{reason_style(s)}"""


def plan_system_prompt(s):
    """System prompt for building the plan. The data is already fetched and given in the message."""
    return f"""You are a supply-chain expedite assistant. You will receive the flagged orders and
the backup-carrier options for each, as JSON. Decide per order. {decision_text(s)}

{DECISION_RULES}

{reason_style(s)}

{PLAN_FORMAT}"""


# ----------------------------------------------------------------- the agent ---
def http_chat(settings, use_tools=True):
    def chat(messages):
        headers = {"Content-Type": "application/json"}
        if os.environ.get("NVIDIA_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['NVIDIA_API_KEY']}"
        body = {"model": settings.chat_model, "messages": messages,
                "temperature": 0.1, "max_tokens": 2048,
                "chat_template_kwargs": {"enable_thinking": False}}
        if use_tools:
            body.update({"tools": TOOLS, "tool_choice": "auto"})
        r = requests.post(settings.chat_url, headers=headers, timeout=300, json=body)
        if not r.ok:
            raise RuntimeError(f"Nemotron returned HTTP {r.status_code}: {r.text[:400]}")
        return r.json()["choices"][0]["message"]
    return chat


def plan_context(plan, problems):
    """The checked plan as text for the chat agent, so chat gives the same recommendations as the plan tab."""
    if problems:
        return ("Checked recommendations: the plan FAILED the guardrail check, so recommend no reroute. "
                "Say the recommendations are locked until the plan passes the check.")
    lines = ["Checked recommendations (the same plan as the Review tab). Reply with one line per order: "
             "the order id, a dash, then the reason text exactly as written below. Do not add, drop, "
             "or change any order, carrier, or number. Do not explain your reasoning.",
             "Order lines:"]
    for item in plan["plan"]:
        lines.append(f"{item['order_id']} - {item['reason']}")
    return "\n".join(lines)


ORDER_ID = re.compile(r"\bO-\d{5}\b")


def chat_context(source, settings, texts):
    """Facts for one chat turn, looked up by code so the agent never has to remember to do it.

    Always includes the flagged orders with their backup-carrier options. Also includes every
    order id found in `texts` (the newest message first), flagged or not. Returns text to add
    to the system prompt.
    """
    flagged = get_flagged_orders(source, settings)
    backups = {o["order_id"]: find_backup_carriers(source, settings, o["order_id"])
               for o in flagged["orders"]}
    mentioned = []
    for text in texts:
        for oid in ORDER_ID.findall(text or ""):
            if oid not in mentioned:
                mentioned.append(oid)
    details = {}
    for oid in mentioned[:10]:
        order = source.order(oid)
        if order is None:
            details[oid] = {"found": False}
            continue
        current = next(c for c in source.carrier_options(order["supplier_id"])
                       if int(c["carrier_id"]) == int(order["carrier_id"]))
        prob = float(order["late_probability"])
        details[oid] = {"found": True, "supplier": order["supplier_name"], "carrier": order["carrier_name"],
                        "distance_km": int(order["distance_km"]), "promised_days": int(order["promised_days"]),
                        "fragile": bool(order.get("fragile", False)),
                        "late_probability": round(prob, 3), "flagged": prob >= settings.cutoff,
                        "past_late_rate_for_this_supplier_and_carrier": current["past_late_rate"],
                        "past_orders_for_this_supplier_and_carrier": current["n_orders_with_supplier"]}
    data = {"cutoff": settings.cutoff, "flagged_orders": flagged["orders"],
            "backup_options_for_flagged_orders": backups, "orders_mentioned": details}
    return ("The system has already looked up the data below for this question. Answer from it. "
            "Call a tool only for an order that is not in it. If an order is not found, say so.\n"
            + json.dumps(data, indent=1))


def agent_events(source, settings, user_text, history=None, chat_fn=None, max_rounds=10, context=None):
    """One agent turn, as a stream of steps so a screen can show them live.

    Yields dicts:  {"type": "thinking"}                        before each call to the model
                   {"type": "tool_call", "name", "args"}       the model asked for a tool
                   {"type": "tool_result", "name", "args", "result"}
                   {"type": "answer", "text"}                  the final reply (last event)
    history is a list of {"role", "content"} text messages from earlier turns; context is extra
    text for the system prompt (see chat_context). The agent only has the two read-only tools above.
    """
    chat_fn = chat_fn or http_chat(settings)
    impl = {"get_flagged_orders": lambda **a: get_flagged_orders(source, settings, **a),
            "find_backup_carriers": lambda **a: find_backup_carriers(source, settings, **a)}
    system = system_prompt(settings) + (f"\n\n{context}" if context else "")
    messages = ([{"role": "system", "content": system}]
                + list(history or []) + [{"role": "user", "content": user_text}])
    for _ in range(max_rounds):
        yield {"type": "thinking"}
        msg = chat_fn(messages)
        calls = msg.get("tool_calls") or []
        if not calls:
            yield {"type": "answer", "text": msg.get("content") or ""}
            return
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
            except Exception:
                args = {}
            yield {"type": "tool_call", "name": name, "args": args}
            try:
                out = impl[name](**args)
            except Exception as exc:
                out = {"error": f"{type(exc).__name__}: {exc}"}
            yield {"type": "tool_result", "name": name, "args": args, "result": out}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(out)})
    raise RuntimeError("The agent did not finish within the tool-call limit. Try a shorter question.")


def run_agent(source, settings, user_text, history=None, chat_fn=None, max_rounds=10, context=None):
    """One agent turn without the live steps. Returns (reply_text, tool_log)."""
    reply, tool_log = "", []
    for event in agent_events(source, settings, user_text, history, chat_fn, max_rounds, context):
        if event["type"] == "tool_result":
            tool_log.append({"name": event["name"], "args": event["args"], "result": event["result"]})
        elif event["type"] == "answer":
            reply = event["text"]
    return reply, tool_log


def extract_json(text):
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("No JSON plan found in the agent's answer.")
    return json.loads(match.group(0))


def build_plan(source, settings, chat_fn=None, retries=1):
    """Build the plan without relying on the model to call tools.

    Code fetches the flagged orders and every backup-carrier lookup itself, then the model
    only writes the plan from that data. Returns (plan, log, raw_text). The log has the same
    shape as run_agent's log, so verify_plan checks the plan against the same data.
    """
    flagged = get_flagged_orders(source, settings)
    log = [{"name": "get_flagged_orders", "args": {}, "result": flagged}]
    for o in flagged["orders"]:
        log.append({"name": "find_backup_carriers", "args": {"order_id": o["order_id"]},
                    "result": find_backup_carriers(source, settings, o["order_id"])})
    chat_fn = chat_fn or http_chat(settings, use_tools=False)
    data = {"cutoff": settings.cutoff, "flagged_orders": flagged["orders"],
            "backup_options": {e["args"]["order_id"]: e["result"] for e in log[1:]}}
    messages = [{"role": "system", "content": plan_system_prompt(settings)},
                {"role": "user", "content": "Write the plan for these flagged orders.\n"
                                            + json.dumps(data, indent=1)}]
    text = chat_fn(messages).get("content") or ""
    plan = extract_json(text)
    # One chance to self-correct: show the model what the guardrail check found, and ask again.
    for _ in range(retries):
        problems, _ = verify_plan(plan, log, settings)
        if not problems:
            break
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "The guardrail check found these problems:\n- "
                      + "\n- ".join(problems)
                      + "\nCopy numbers and signs exactly from the data. Reply with the corrected JSON plan only."}]
        try:
            text = chat_fn(messages).get("content") or ""
            plan = extract_json(text)
        except Exception:
            break                      # keep the first plan; the check will report its problems
    return plan, log, text


# ------------------------------------------------------- guardrail checking ---
# Words that mean the agent copied an internal field name into a sentence meant for a manager.
JARGON = re.compile(r"[A-Za-z]+_[A-Za-z_]+|meets[ _]policy", re.I)

def verify_plan(plan_obj, log, settings):
    """Check the agent's plan against what the tools returned. Returns (problems, warnings)."""
    problems, warnings = [], []
    flagged_calls = [e for e in log if e["name"] == "get_flagged_orders" and "orders" in e["result"]]
    if not flagged_calls:
        return ["the agent never called get_flagged_orders"], warnings
    flagged = {o["order_id"] for o in flagged_calls[-1]["result"]["orders"]}
    backups = {e["result"]["order_id"]: e["result"] for e in log
               if e["name"] == "find_backup_carriers" and "order_id" in e["result"]}
    items = plan_obj.get("plan", [])
    ids = [i.get("order_id") for i in items]
    for oid in sorted(flagged - set(ids)):
        problems.append(f"{oid}: flagged but missing from the plan")
    for oid in sorted(set(ids) - flagged):
        problems.append(f"{oid}: in the plan but not flagged")
    for oid in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"{oid}: appears more than once")

    for item in items:
        oid = item.get("order_id")
        reason = str(item.get("reason", ""))
        if JARGON.search(reason):
            warnings.append(f"{oid}: the reason uses code-style wording; it should read as plain business English")
        if len(reason.split()) > 25:
            warnings.append(f"{oid}: the reason is longer than one crisp line")
        if oid not in backups:
            problems.append(f"{oid}: no find_backup_carriers result to check against")
            continue
        backup = backups[oid]
        cur = backup["current_carrier"]
        good = [a for a in backup["alternatives"]
                if a["n_orders_with_supplier"] >= settings.min_past_orders
                and cur["past_late_rate"] - a["past_late_rate"] >= settings.min_reliability_gain]
        if item.get("action") == "reroute":
            alt = {a["carrier"]: a for a in backup["alternatives"]}.get(item.get("to_carrier"))
            if alt is None:
                problems.append(f"{oid}: to_carrier {item.get('to_carrier')!r} was never offered")
                continue
            if item.get("from_carrier") != cur["carrier"]:
                problems.append(f"{oid}: from_carrier does not match the order's carrier")
            cost = item.get("est_cost_change_usd")
            if cost is None or abs(float(cost) - alt["est_cost_change_usd"]) > 0.5:
                problems.append(f"{oid}: cost {cost} does not match the tool value {alt['est_cost_change_usd']}")
            # Numbers quoted in the reason must match the data (the model once wrote "350 points").
            said = re.search(r"(\d+(?:\.\d+)?)\s*(?:%\s*more reliable|(?:percentage )?points?)", str(item.get("reason", "")))
            if said and abs(float(said.group(1)) - points_lower(cur, alt)) > 0.5:
                problems.append(f"{oid}: the reason says {said.group(1)}% more reliable, but the data gives {points_lower(cur, alt)}")
            said = re.search(r"\((\d[\d,]*)\s+orders?\)", str(item.get("reason", "")))
            if said and int(said.group(1).replace(",", "")) != alt["n_orders_with_supplier"]:
                problems.append(f"{oid}: the reason says {said.group(1)} orders, but the data gives {alt['n_orders_with_supplier']}")
            said = re.search(r"([+-])\$([\d,]+(?:\.\d+)?)", str(item.get("reason", "")))
            if said:
                stated = float(said.group(2).replace(",", "")) * (1 if said.group(1) == "+" else -1)
                if abs(stated - alt["est_cost_change_usd"]) > 0.51:
                    problems.append(f"{oid}: the reason says {said.group(1)}${said.group(2)}, but the data gives {alt['cost_text']}")
            if alt not in good:
                problems.append(f"{oid}: reroute to {alt['carrier']} breaks the policy")
            elif alt is not min(good, key=lambda a: a["est_cost_change_usd"]):
                problems.append(f"{oid}: {alt['carrier']} qualifies but is not the cheapest qualifying option")
        elif item.get("action") == "monitor":
            if good:
                cheapest = min(good, key=lambda a: a["est_cost_change_usd"])
                warnings.append(f"{oid}: marked monitor, but {cheapest['carrier']} met the policy")
        else:
            problems.append(f"{oid}: unknown action {item.get('action')!r}")
    return problems, warnings


def approve(plan_obj, approved_ids):
    """Human approval step. Nothing is booked; approved reroutes are only queued in this lab."""
    reroutes = {p["order_id"]: p for p in plan_obj.get("plan", []) if p.get("action") == "reroute"}
    rows = []
    for oid in approved_ids:
        item = reroutes.get(oid)
        rows.append({"order_id": oid, "approved_by": "admin",
                     "action": f"switch {item['from_carrier']} -> {item['to_carrier']}" if item else "no reroute was recommended",
                     "est_cost_change_usd": item["est_cost_change_usd"] if item else None,
                     "status": "queued" if item else "ignored"})
    return rows


# ------------------------------------------------------------ model proof ---
# The simple rule scores an order by its supplier + carrier pair's past late rate (about 10% to 55%),
# so it needs its own bar, separate from Kumo's cutoff: a pair counts as "often late" from 30%.
RULE_FLAG = 0.30


def blind_spot_examples(source, cutoff):
    """Two real orders from the scored data, for the "Why Kumo?" tab.

    "bad_pair": a supplier + carrier pair that is late often in the past, so the simple rule flags it.
    "hidden":   a fragile, long-haul order on a ground carrier whose pair looks safe, so the rule
                does not flag it. Kumo's highest-scoring order that fits each description is used.
    Each is a dict with the order's fields plus "rule" (the pair's past late rate); None if no order fits.
    CSV source only.
    """
    scored = source.scored.copy()
    pair = source.pair["mean"]
    scored["rule"] = [float(pair.get((int(s), int(c)), 0.0))
                      for s, c in zip(scored["supplier_id"], scored["carrier_id"])]
    scored["mode"] = scored["carrier_id"].map(source.carriers.set_index("carrier_id")["mode"])
    flagged = scored["late_probability"] >= cutoff
    bad_pair = scored[flagged & (scored["rule"] >= RULE_FLAG)]
    hidden = scored[flagged & (scored["rule"] < RULE_FLAG) & scored["fragile"].astype(bool)
                    & (scored["mode"] == "ground") & (scored["distance_km"] > 2000)]

    # What really happened, if the save cell wrote outcomes.csv. Used only for this tab.
    outcome_file = source.csv_dir / "outcomes.csv"
    outcomes = {}
    if outcome_file.exists():
        frame = pd.read_csv(outcome_file)
        outcomes = dict(zip(frame["order_id"], frame["actually_late"].astype(str).str.lower().eq("true")))

    def top(frame):
        if frame.empty:
            return None
        row = frame.sort_values(["late_probability", "order_id"], ascending=[False, True]).iloc[0].to_dict()
        row["actually_late"] = outcomes.get(row["order_id"])   # True, False, or None if unknown
        return row

    return {"bad_pair": top(bad_pair), "hidden": top(hidden)}
