"""Late-delivery control tower: a standalone web app for the lab.

Run it in a terminal:    python late_delivery_app.py      (then open http://127.0.0.1:7870)
Or inside a notebook:    from late_delivery_app import demo; demo.launch()
First time:              pip install -r requirements.txt

It needs the CSV files saved by kumo_lab_01_data.ipynb (see config.yaml) and a reachable
Nemotron endpoint (agent.chat_url in config.yaml, or the CHAT_URL environment variable).
"""

import html
import math
import os

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

import lab_core as core

BASE = core.load_settings()
SOURCE = core.make_source(BASE)


def policy(cutoff_pct, top_n, min_orders, min_gain_points):
    """Sliders are in percent and points (78 = 78%, 15 = 15 points); the rules use fractions (0.78, 0.15)."""
    return core.with_policy(BASE, cutoff_pct / 100, top_n, min_orders, min_gain_points / 100)


def as_messages(history):
    """Gradio versions differ in how chat history looks; turn it into plain role/content text."""
    out = []
    for item in history or []:
        if isinstance(item, dict):
            content = item.get("content")
            if not isinstance(content, str):
                content = " ".join(str(part.get("text", "")) if isinstance(part, dict) else str(part)
                                   for part in (content or []))
            out.append({"role": item["role"], "content": content})
        else:                                     # older (user, assistant) pairs
            user, assistant = item
            out.append({"role": "user", "content": str(user)})
            if assistant:
                out.append({"role": "assistant", "content": str(assistant)})
    return out


# ------------------------------------------------------------------ actions ---
def flagged_table(cutoff, top_n, min_orders, min_gain):
    """Every flagged order (up to 10), so moving the cutoff visibly changes the table.
    The agent works on the first `top_n` of them."""
    s = policy(cutoff, top_n, min_orders, min_gain)
    total = len(SOURCE.flagged_orders(s.cutoff, 1000))
    rows = core.get_flagged_orders(SOURCE, s, top_n=10)["orders"]
    frame = pd.DataFrame(rows)
    note = (f"**{total} order{'s' if total != 1 else ''} flagged** at {s.cutoff:.0%} or more. "
            f"The agent works on the top {min(s.top_n, total)}.")
    if frame.empty:
        return pd.DataFrame({"message": [f"No orders at or above {s.cutoff:.0%}. Lower the cutoff."]}), note
    frame["late_probability"] = (frame["late_probability"] * 100).round(1).astype(str) + "%"
    return frame, note


def qualifying_backup(order_id, s):
    """The cheapest backup carrier that passes the current policy sliders, or 'none'."""
    info = core.find_backup_carriers(SOURCE, s, order_id)
    passing = [a for a in info.get("alternatives", []) if a["meets_policy"]]
    if not passing:
        return "none"
    best = passing[0]                      # alternatives are already sorted cheapest first
    return f"{best['carrier']} ({core.money(best['est_cost_change_usd'])})"


def tool_summary(name, result):
    """One plain line describing what a tool returned."""
    if "error" in result:
        return result["error"]
    if name == "get_flagged_orders":
        return f"{len(result['orders'])} flagged orders"
    if name == "find_backup_carriers":
        options = result["alternatives"]
        return f"{len(options)} backup carriers checked; {sum(a['meets_policy'] for a in options)} pass the policy"
    return "done"


def chat_turn(message, history, cutoff, top_n, min_orders, min_gain):
    """Chat with the agent. Streams status pills (lookup, thinking, tool calls) before the answer."""
    s = policy(cutoff, top_n, min_orders, min_gain)
    steps = []

    def pill(title, content=""):
        step = gr.ChatMessage(content=content, metadata={"title": title, "id": len(steps), "status": "pending"})
        steps.append(step)
        return step

    def finish(step, content=None):
        step.metadata["status"] = "done"
        if content is not None:
            step.content = content

    try:
        past = as_messages(history)
        # Code looks up the flagged orders and any order ids mentioned, so the agent can't skip it.
        lookup = pill("Looking up flagged orders and any order ids you mentioned")
        yield list(steps)
        context = core.chat_context(SOURCE, s, [message] + [m["content"] for m in reversed(past)])
        finish(lookup, "Flagged orders and backup options loaded.")
        yield list(steps)

        # Same checked plan as the Review tab (built once, reused while the sliders stay the same).
        checked = pill("Checking backup carriers against policy guardrails")
        yield list(steps)
        checked_plan_now = checked_plan(cutoff, top_n, min_orders, min_gain)
        context += "\n\n" + core.plan_context(checked_plan_now["plan"], checked_plan_now["problems"])
        finish(checked, f"{len(checked_plan_now['plan']['plan'])} orders checked.")
        yield list(steps)

        thinking = tool = None
        for event in core.agent_events(SOURCE, s, message, history=past, context=context):
            if event["type"] == "thinking":
                thinking = pill("Nemotron is thinking")
            elif event["type"] == "tool_call":
                finish(thinking)
                shown = ", ".join(f"{k}={v}" for k, v in event["args"].items())
                tool = pill(f"Tool call: {event['name']}({shown})")
            elif event["type"] == "tool_result":
                finish(tool, tool_summary(event["name"], event["result"]))
            elif event["type"] == "answer":
                finish(thinking)
                yield list(steps) + [gr.ChatMessage(content=event["text"] or "(no answer)")]
                return
            yield list(steps)
    except Exception as exc:
        yield list(steps) + [gr.ChatMessage(content=f"Could not reach the agent: {exc}")]


GREEN, AMBER = "#22c55e", "#f59e0b"


def cost_cell(amount):
    """Dollar change as text: green for savings (-$), amber for added cost (+$)."""
    if amount is None or amount == "":
        return ""
    text = core.money(float(amount))
    color = GREEN if text.startswith("-") else AMBER
    return f'<span style="color:{color};font-weight:600">{html.escape(text)}</span>'


def html_table(title, headers, rows, no_wrap):
    """A table that fills its box and wraps long text, so nothing is clipped and no space is left empty.
    `rows` hold ready-to-show HTML cells; the columns in `no_wrap` stay on one line."""
    line = "1px solid var(--border-color-primary,#374151)"
    head = "".join(f'<th style="padding:8px 12px;text-align:left;font-weight:600;border-bottom:{line};'
                   f'background:var(--background-fill-secondary,#1f2937)">{html.escape(h)}</th>' for h in headers)
    body = ""
    for row in rows:
        cells = "".join(
            f'<td style="padding:9px 12px;border-bottom:{line};vertical-align:top'
            f'{";white-space:nowrap" if h in no_wrap else ""}">{value}</td>' for h, value in zip(headers, row))
        body += f"<tr>{cells}</tr>"
    return (f'<div style="margin:4px 0 2px;font-size:13px;opacity:.75">{html.escape(title)}</div>'
            f'<div style="overflow-x:auto;border:{line};border-radius:8px">'
            f'<table style="width:100%;border-collapse:collapse;font-size:14px"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>")


def plan_display(plan):
    """The plan as a table. Display only: the plan itself keeps its original keys."""
    rows = [[html.escape(str(p.get("order_id"))), html.escape(str(p.get("action"))), html.escape(str(p.get("reason"))),
             html.escape(p.get("from_carrier") or ""), html.escape(p.get("to_carrier") or ""),
             cost_cell(p.get("est_cost_change_usd"))] for p in plan.get("plan", [])]
    return html_table("Agent plan", ["Order", "Action", "Reason", "From", "To", "Extra cost"], rows,
                      no_wrap={"Order", "Action", "From", "To", "Extra cost"})


# Shown before anything is approved, so the log doesn't start empty. Clearly marked as samples.
SAMPLE_LOG = [
    {"order_id": "O-04312", "approved_by": "admin", "action": "switch RailConnect -> FastFreight",
     "est_cost_change_usd": 842.80, "status": "sample entry"},
    {"order_id": "O-04377", "approved_by": "admin", "action": "switch FreightLine -> RailConnect",
     "est_cost_change_usd": -396.40, "status": "sample entry"},
]


def approval_display(rows):
    cells = [[html.escape(str(r["order_id"])), html.escape(str(r["approved_by"])), html.escape(str(r["action"])),
              cost_cell(r["est_cost_change_usd"]), html.escape(str(r["status"]))] for r in rows]
    return html_table("Approval log", ["Order", "Approved by", "Action", "Extra cost", "Status"], cells,
                      no_wrap={"Order", "Approved by", "Extra cost", "Status"})


# The one checked plan that both the Review tab and the chat tab use. It is rebuilt when the
# Build button is pressed, and reused by chat while the policy sliders stay the same.
CHECKED = {"key": None, "plan": None, "problems": [], "warnings": []}


def checked_plan(cutoff, top_n, min_orders, min_gain, rebuild=False):
    key = (cutoff, top_n, min_orders, min_gain)
    if rebuild or CHECKED["plan"] is None or CHECKED["key"] != key:
        s = policy(cutoff, top_n, min_orders, min_gain)
        plan, log, _ = core.build_plan(SOURCE, s)
        problems, warnings = core.verify_plan(plan, log, s)
        CHECKED.update(key=key, plan=plan, problems=problems, warnings=warnings)
    return CHECKED


# ---------------------------------------------------- executive visuals (Plotly) ---
RED, AMBER_HEX, NV_GREEN = "#ef4444", "#f59e0b", "#76B900"
PLOT_BG, EDGE, TEXT, MUTED = "#161616", "#2f2f2f", "#f5f5f5", "#a3a3a3"


def approved_orders(log):
    """Order ids the admin has approved in this session (the two sample rows don't count)."""
    return {r["order_id"] for r in (log or []) if str(r.get("status", "")).startswith("queued")}


def kpi_figure(total_flagged, plan):
    """Three headline numbers as cards: orders flagged, reroutes recommended, net cost impact."""
    items = plan.get("plan", [])
    reroutes = [p for p in items if p.get("action") == "reroute"]
    net = sum(float(p.get("est_cost_change_usd") or 0) for p in reroutes)
    net_color = AMBER_HEX if net > 0 else NV_GREEN if net < 0 else TEXT
    cards = [("ORDERS FLAGGED", f"{total_flagged}", RED, f"the agent reviewed the top {len(items)}"),
             ("REROUTES RECOMMENDED", f"{len(reroutes)}", NV_GREEN, f"out of {len(items)} orders reviewed"),
             ("NET COST IMPACT", core.money(net), net_color, "if every recommended reroute is approved")]
    fig = go.Figure()
    for i, (label, value, color, note) in enumerate(cards):
        fig.add_shape(type="rect", x0=i + 0.02, x1=i + 0.98, y0=0.04, y1=0.96, layer="below",
                      fillcolor=PLOT_BG, line=dict(color=EDGE, width=1))
        fig.add_annotation(x=i + 0.5, y=0.82, text=label, showarrow=False, font=dict(size=12, color=MUTED))
        fig.add_annotation(x=i + 0.5, y=0.50, text=f"<b>{value}</b>", showarrow=False, font=dict(size=40, color=color))
        fig.add_annotation(x=i + 0.5, y=0.17, text=note, showarrow=False, font=dict(size=12, color=MUTED))
    fig.update_xaxes(visible=False, range=[0, 3], fixedrange=True)
    fig.update_yaxes(visible=False, range=[0, 1], fixedrange=True)
    fig.update_layout(height=170, margin=dict(l=0, r=0, t=0, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


# The data has each supplier's region and each order's distance, but no cities or destinations, so the
# map is illustrative. Each supplier gets a US city inside its region, and that supplier's orders
# fan out over five hubs so the routes spread across the country.
SUPPLIER_CITY = {                      # supplier name -> (city, latitude, longitude)
    "Apex Castings": ("Detroit", 42.33, -83.05),
    "Corvid Fasteners": ("Kansas City", 39.10, -94.58),
    "Helio Metals": ("Birmingham", 33.52, -86.80),
    "Orion Polymers": ("Charlotte", 35.23, -80.84),
    "Northline Parts": ("Boston", 42.36, -71.06),
    "Summit Alloys": ("Salt Lake City", 40.76, -111.89),
}
REGION_XY = {"Midwest": (41.9, -89.5), "Southeast": (33.7, -84.4), "Northeast": (41.0, -74.0), "West": (37.5, -120.5)}
HUBS = {"New York": (40.71, -74.01), "Los Angeles": (34.05, -118.24), "Chicago": (41.88, -87.63),
        "Seattle": (47.61, -122.33), "Atlanta": (33.75, -84.39)}


def _km(lat0, lon0, lat1, lon1):
    """Straight-line distance between two points on the earth, in km."""
    p0, p1, dl = math.radians(lat0), math.radians(lat1), math.radians(lon1 - lon0)
    a = math.sin((p1 - p0) / 2) ** 2 + math.cos(p0) * math.cos(p1) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(a))


def _origin(order, regions):
    """(city, lat, lon) for the order's supplier: its own city, else the centre of its region."""
    if order.get("supplier_name") in SUPPLIER_CITY:
        return SUPPLIER_CITY[order["supplier_name"]]
    region = regions.get(int(order.get("supplier_id", -1)))
    return (region, *REGION_XY[region]) if region in REGION_XY else None


def _hubs_ranked(lat, lon, distance_km):
    """Hubs (not the supplier's own city) from best to worst match for the order's distance_km."""
    far = [(n, xy) for n, xy in HUBS.items() if _km(lat, lon, *xy) > 150]
    return sorted(far, key=lambda h: abs(_km(lat, lon, *h[1]) - float(distance_km or 0)))


def _supplier_regions():
    try:
        suppliers = pd.read_csv(SOURCE.csv_dir / "suppliers.csv")
        return {int(i): r for i, r in zip(suppliers["supplier_id"], suppliers["region"])}
    except Exception:                      # e.g. a SQL source: the map is simply left out
        return {}


SUPPLIER_REGION = _supplier_regions()


def _arc(lat0, lon0, lat1, lon1, bend=0.2, steps=24):
    """Points along a curved line from the supplier to the destination."""
    lift = bend * math.hypot(lat1 - lat0, lon1 - lon0)
    points = [(lat0 + (lat1 - lat0) * t + math.sin(math.pi * t) * lift, lon0 + (lon1 - lon0) * t)
              for t in (i / steps for i in range(steps + 1))]
    return [p[0] for p in points], [p[1] for p in points]


def route_map(plan, approved):
    """Supplier-to-destination routes for the reviewed orders: red = flagged, green = approved reroute."""
    fig = go.Figure()
    for name, color in (("Flagged, at risk of being late", RED), ("Reroute approved", NV_GREEN)):
        fig.add_trace(go.Scattergeo(lat=[None], lon=[None], mode="lines", name=name,
                                    line=dict(color=color, width=4)))     # legend entries
    visits, shared = {}, {}                        # orders per supplier city; orders per city-to-hub route
    for item in plan.get("plan", []):
        order = SOURCE.order(item["order_id"]) or {}
        origin = _origin(order, SUPPLIER_REGION)
        if origin is None:
            continue
        city, lat0, lon0 = origin
        # A supplier's orders fan out over the hubs (best distance match first), not all to one.
        ranked = _hubs_ranked(lat0, lon0, order.get("distance_km"))
        turn = visits.get(city, 0)
        visits[city] = turn + 1
        hub, (lat1, lon1) = ranked[turn % len(ranked)]
        slot = shared.get((city, hub), 0)
        shared[(city, hub)] = slot + 1
        is_approved = item.get("action") == "reroute" and item["order_id"] in approved
        color = NV_GREEN if is_approved else RED
        if item.get("action") == "reroute":
            what = f"Reroute {item.get('from_carrier')} to {item.get('to_carrier')} ({core.money(float(item.get('est_cost_change_usd') or 0))})"
            what += "<br><b>Approved</b>" if is_approved else "<br>Waiting for approval"
        else:
            what = f"Keep {item.get('from_carrier')} (monitor)"
        hover = (f"<b>{item['order_id']}</b>: {order.get('supplier_name')} ({city}) to {hub}<br>"
                 f"Kumo risk score {float(order.get('late_probability', 0)):.0%}<br>{what}")
        lats, lons = _arc(lat0, lon0, lat1, lon1, bend=0.16 + 0.07 * slot)
        sizes = [0] * len(lats)
        sizes[0], sizes[len(lats) // 2] = 10, 8      # hover points at the supplier end and the middle
        fig.add_trace(go.Scattergeo(lat=lats, lon=lons, mode="lines+markers", showlegend=False,
                                    line=dict(color=color, width=3), marker=dict(color=color, size=sizes),
                                    hoverinfo="text", hovertext=hover))      # order ids show on hover only
    fig.add_trace(go.Scattergeo(lat=[xy[0] for xy in HUBS.values()], lon=[xy[1] for xy in HUBS.values()],
                                mode="markers+text", showlegend=False, text=list(HUBS), textposition="top center",
                                textfont=dict(size=10, color=MUTED), marker=dict(symbol="diamond", size=12, color=TEXT),
                                hoverinfo="text", hovertext=[f"Hub: {n}" for n in HUBS]))
    fig.update_geos(scope="usa", projection_type="albers usa", showland=True, landcolor="#262626",
                    showsubunits=True, subunitcolor="#444444", coastlinecolor="#444444", showlakes=False,
                    bgcolor=PLOT_BG)
    fig.add_annotation(xref="paper", yref="paper", x=0.5, y=0.0, yanchor="top", showarrow=False,
                       text="Illustrative map: supplier cities and hubs are placeholders. Each supplier's orders fan out across the hubs.",
                       font=dict(size=11, color=MUTED))
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=8, b=28), paper_bgcolor=PLOT_BG, font=dict(color=TEXT),
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=1.0, yanchor="bottom",
                                  font=dict(color=TEXT)))
    return fig


HIDDEN = gr.update(visible=False)


def build_plan(cutoff, top_n, min_orders, min_gain, log=None):
    s = policy(cutoff, top_n, min_orders, min_gain)
    try:
        checked = checked_plan(cutoff, top_n, min_orders, min_gain, rebuild=True)
    except Exception as exc:
        return (None, HIDDEN, f"**Could not build a plan:** {exc}", HIDDEN,
                gr.update(choices=[], value=[]), HIDDEN, HIDDEN)
    plan, problems, warnings = checked["plan"], checked["problems"], checked["warnings"]
    verdict = "### Guardrail check: PASS" if not problems else "### Guardrail check: FAIL"
    verdict += "".join(f"\n- problem: {p}" for p in problems) + "".join(f"\n- note: {w}" for w in warnings)
    reroutes = [p["order_id"] for p in plan["plan"] if p.get("action") == "reroute"]
    table = gr.update(value=plan_display(plan), visible=True)
    if problems:                            # a failed plan: no approval, headline numbers or map
        verdict += "\n\nApproval is locked until the plan passes the check."
        return plan, table, verdict, HIDDEN, gr.update(choices=[], value=[]), HIDDEN, HIDDEN
    if not reroutes:
        verdict += "\n\nThe plan has no reroutes to approve."
    # The approval controls appear only now that there is a plan to approve.
    panel = gr.update(visible=bool(reroutes))
    approve_box = gr.update(choices=reroutes, value=[])
    total_flagged = len(SOURCE.flagged_orders(s.cutoff, 1000))
    kpi = gr.update(value=kpi_figure(total_flagged, plan), visible=True)
    try:
        routes = gr.update(value=route_map(plan, approved_orders(log)), visible=True)
    except Exception:                       # e.g. a source without supplier names: leave the map out
        routes = HIDDEN
    return plan, table, verdict, panel, approve_box, kpi, routes


def approve_selected(plan, selected, log):
    """Add the approved reroutes to the session's log (newest first) and turn their routes green."""
    log = list(log) if log else list(SAMPLE_LOG)
    if not plan or not selected:
        gr.Info("Select at least one order to approve.")
        return approval_display(log), log, gr.update()
    already = {r["order_id"] for r in log}
    new = [r for r in core.approve(plan, selected) if r["order_id"] not in already]
    if not new:
        gr.Info("Those orders are already in the approval log.")
    log = new + log
    try:
        routes = gr.update(value=route_map(plan, approved_orders(log)))
    except Exception:
        routes = gr.update()
    return approval_display(log), log, routes


# ------------------------------------------------------------- "Why Kumo?" tab ---
# Measured in kumo_lab_01_data.ipynb on 500 new simulated orders: ranking score of the simple
# supplier + carrier rule, and Kumo's average over five runs (1,200 labeled examples, 25 recent
# deliveries per bucket). The five runs scored 0.693, 0.785, 0.772, 0.771 and 0.786.
RULE_SCORE, KUMO_SCORE = 0.727, 0.761

CARD = ("flex:1;min-width:150px;padding:14px 16px;border-radius:12px;"
        "background:var(--block-background-fill,#1f2937);border:1px solid var(--border-color-primary,#374151)")
BIG = "font-size:34px;font-weight:700;line-height:1.1"
SMALL = "font-size:13px;opacity:.75;margin-top:4px"


def proof_html():
    def bar(label, value, color):
        return (f'<div style="display:flex;align-items:center;margin:10px 0">'
                f'<div style="width:120px;font-weight:600">{label}</div>'
                f'<div style="flex:1;position:relative;height:30px;border-radius:6px;background:rgba(128,128,128,.18)">'
                f'<div style="width:{value * 100:.1f}%;height:100%;border-radius:6px;background:{color}"></div>'
                f'<div style="position:absolute;left:50%;top:-4px;bottom:-4px;border-left:2px dashed #ef4444"></div>'
                f'</div><div style="width:60px;text-align:right;font-weight:700">{value:.3f}</div></div>')
    return f"""
<div style="font-family:inherit">
  <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px">
    <div style="{CARD}"><div style="{BIG}">{RULE_SCORE:.3f}</div><div style="{SMALL}">Simple rule<br>sees supplier + carrier pairs only</div></div>
    <div style="{CARD};border-color:#3b82f6"><div style="{BIG};color:#3b82f6">{KUMO_SCORE:.3f}</div><div style="{SMALL}">Kumo Relational NIM<br>also sees distance, promised days, fragile</div></div>
    <div style="{CARD}"><div style="{BIG};color:#22c55e">+{KUMO_SCORE - RULE_SCORE:.3f}</div><div style="{SMALL}">Kumo's gain<br>in ranking score</div></div>
  </div>
  {bar("Simple rule", RULE_SCORE, "#9ca3af")}
  {bar("Kumo", KUMO_SCORE, "#3b82f6")}
  <div style="margin-left:120px;font-size:12px;opacity:.7"><span style="color:#ef4444">- - -</span> 0.5 = coin flip &nbsp;|&nbsp; 1.0 = perfect &nbsp;|&nbsp; higher is better</div>
  <div style="margin-top:10px;font-size:12px;opacity:.6">500 simulated orders. Kumo is the average of 5 runs (0.69 to 0.79). The rule sees all 5,000 past orders; Kumo sees 1,200 examples plus sampled history.</div>
</div>"""


try:
    EXAMPLES = core.blind_spot_examples(SOURCE, BASE.cutoff)
except Exception:                      # e.g. a SQL source: the tester is simply left out
    EXAMPLES = {}
SCENARIOS = {name: EXAMPLES[key] for name, key in
             (("A. A pair that is often late", "bad_pair"),
              ("B. Long-haul fragile order on a ground carrier", "hidden")) if EXAMPLES.get(key)}


def scenario_html(choice):
    o = SCENARIOS.get(choice)
    if o is None:
        return ""
    cut = BASE.cutoff

    late = o.get("actually_late")          # True, False, or None when outcomes.csv is missing

    def card(title, risk, bar):
        hit = risk >= bar
        if late is None:
            pill, color = ("FLAGGED", "#22c55e") if hit else ("NOT FLAGGED", "#ef4444")
        elif hit and late:
            pill, color = "CAUGHT", "#22c55e"
        elif late:
            pill, color = "MISSED", "#ef4444"
        elif hit:
            pill, color = "FALSE ALARM", "#f59e0b"
        else:
            pill, color = "CORRECTLY LEFT ALONE", "#22c55e"
        return (f'<div style="{CARD}"><div style="{SMALL};margin:0 0 6px">{title}</div>'
                f'<div style="{BIG}">{risk:.0%}</div><div style="margin-top:8px;font-weight:700;color:{color}">{pill}</div></div>')
    outcome = "" if late is None else (' &middot; <b style="color:#ef4444">arrived late</b>' if late
                                       else ' &middot; <b style="color:#22c55e">arrived on time</b>')
    detail = (f'{html.escape(str(o["order_id"]))} &middot; {html.escape(str(o["supplier_name"]))} + '
              f'{html.escape(str(o["carrier_name"]))} ({html.escape(str(o["mode"]))}) &middot; '
              f'{int(o["distance_km"]):,} km' + (" &middot; fragile" if bool(o["fragile"]) else "") + outcome)
    return (f'<div><div style="margin:6px 0 10px;font-weight:600">{detail}</div>'
            f'<div style="display:flex;gap:12px;flex-wrap:wrap">'
            f'{card("Simple rule: past late rate of this pair", float(o["rule"]), core.RULE_FLAG)}'
            f'{card("Kumo", float(o["late_probability"]), cut)}</div>'
            f'<div style="margin-top:8px;font-size:12px;opacity:.6">A real order from the scored data. '
            f'Kumo flags at {cut:.0%} or more; the rule flags a pair that is late {core.RULE_FLAG:.0%} or more of the time. '
            f'An example, not a guarantee.</div></div>')


# ----------------------------------------------------------------------- UI ---
# NVIDIA green (#76B900) as the accent colour for sliders, buttons, tabs and checkboxes.
# The dark background and the other theme settings stay as they were.
NVIDIA_GREEN = gr.themes.Color(
    c50="#F4F9EB", c100="#E6F2D1", c200="#D0E7A8", c300="#B8DB7A", c400="#94C838", c500="#76B900",
    c600="#68A300", c700="#538200", c800="#416600", c900="#2F4A00", c950="#1E2E00", name="nvidia_green")
THEME = gr.themes.Default(primary_hue=NVIDIA_GREEN)
# Headings in NVIDIA green. Passed to launch(css=CSS) so they line up with the text like other Markdown.
CSS = """
.ct-title h1, .ct-policy h3 { color: #76B900 !important; }
.ct-title h1 { margin-top: 0; }
"""

with gr.Blocks(title="Supply Chain Risk & Expedite Control Tower") as demo:
    gr.Markdown("# Supply Chain Risk & Expedite Control Tower", elem_classes="ct-title")
    gr.Markdown("NVIDIA model Kumo predicts which orders are at risk of arriving late. "
                "The Nemotron agent recommends backup carriers. "
                "Human approval is required before any changes are executed.")
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Policy & Guardrails", elem_classes="ct-policy")
            cutoff = gr.Slider(50, 85, value=round(BASE.cutoff * 100), step=1,
                               label="Kumo risk score (%)",
                               info="Flag orders where Kumo's combined risk score is at least this high.")
            top_n = gr.Slider(1, 10, value=BASE.top_n, step=1, label="Orders the agent works on",
                              info="Max top-risk orders sent to the agent for review.")
            min_orders = gr.Slider(0, 200, value=BASE.min_past_orders, step=5, label="Backup carrier history",
                                   info="Minimum completed deliveries required to trust a backup carrier.")
            min_gain = gr.Slider(0, 20, value=round(BASE.min_reliability_gain * 100), step=1,
                                 label="Reliability improvement (%)",
                                 info="Minimum reliability gain needed to justify a switch.")
        with gr.Column(scale=3):
            controls = [cutoff, top_n, min_orders, min_gain]
            with gr.Tabs():
                with gr.Tab("Ask the agent") as tab_ask:
                    gr.ChatInterface(fn=chat_turn, additional_inputs=controls)
                with gr.Tab("Review and approve") as tab_review:
                    plan_state = gr.State(None)
                    build_btn = gr.Button("Build recommendations", variant="primary")
                    # The headline numbers, table and map stay hidden until Build is clicked,
                    # so nobody sees an empty box when the app first opens.
                    kpi_plot = gr.Plot(visible=False, show_label=False)
                    verdict = gr.Markdown()
                    plan_table = gr.HTML(visible=False)
                    with gr.Column(visible=False) as approve_panel:      # shown once there is a plan to approve
                        approved_ids = gr.CheckboxGroup(label="Approve these reroutes", choices=[])
                        approve_btn = gr.Button("Approve selected")
                    route_plot = gr.Plot(visible=False, show_label=False)
                    log_state = gr.State(list(SAMPLE_LOG))
                    approval_log = gr.HTML(approval_display(SAMPLE_LOG))
                    build_btn.click(build_plan, controls + [log_state],
                                    [plan_state, plan_table, verdict, approve_panel, approved_ids, kpi_plot,
                                     route_plot])
                    approve_btn.click(approve_selected, [plan_state, approved_ids, log_state],
                                      [approval_log, log_state, route_plot])
                with gr.Tab("Why Kumo?") as tab_why:
                    gr.HTML(proof_html())
                    if SCENARIOS:
                        scenario = gr.Radio(list(SCENARIOS), value=next(iter(SCENARIOS)), label="Try an order")
                        scenario_out = gr.HTML()
                        scenario.change(scenario_html, scenario, scenario_out)

    # Full-width section below the controls and tabs, so the table has the whole page.
    # It belongs to the home tab, so it is shown only while "Ask the agent" is selected.
    with gr.Column(visible=True) as flagged_section:
        gr.Markdown("### Flagged orders")
        flagged_note = gr.Markdown()
        flagged = gr.Dataframe(interactive=False, wrap=True, max_height=520)
    tab_ask.select(lambda: gr.update(visible=True), None, flagged_section)
    tab_review.select(lambda: gr.update(visible=False), None, flagged_section)
    tab_why.select(lambda: gr.update(visible=False), None, flagged_section)

    for c in controls:
        c.change(flagged_table, controls, [flagged, flagged_note])
    demo.load(flagged_table, controls, [flagged, flagged_note])
    if SCENARIOS:
        demo.load(scenario_html, scenario, scenario_out)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")), theme=THEME, css=CSS)
