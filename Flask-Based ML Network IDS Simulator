"""
Network IDS Simulation (Flask, single file).

Detection = signature rules + a Scikit-learn RandomForest anomaly score.
Traffic is synthetic and generated in code, so scores show that the pipeline
works, not how it would perform on real network traffic.

Run:  pip install flask scikit-learn matplotlib pandas numpy
      python ids_dashboard.py     then open http://127.0.0.1:5000
"""
import base64
import io
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template_string, request
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split

plt.rcParams.update({
    "text.color": "#e6f1ec", "axes.labelcolor": "#e6f1ec", "xtick.color": "#8aa39a",
    "ytick.color": "#8aa39a", "axes.edgecolor": "#26332d", "axes.facecolor": "none",
    "figure.facecolor": "none", "font.size": 9,
})

app = Flask(__name__)
rng = np.random.default_rng()

FEATURES = ["request_rate", "payload_size", "failed_logins", "unique_ports", "syn_ratio"]
SEVERITIES = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]
SEV_COLORS = ["#ff2e4d", "#ff7a45", "#a259ff", "#00e5a0", "#3d4f49"]
STATUSES = ["Open", "Investigating", "Resolved"]
RULE_NAMES = ["Excessive Connection Rate", "Repeated Failed Connections",
              "SYN-Heavy Connection Behavior", "ANOMALY_DETECTION"]

# rate(mean,std), payload(mean,std), failed_logins(mean), ports(mean), syn_ratio(low,high)
PROFILES = {
    "Normal":        ((40, 20),   (500, 250),  0.3, 2,  (0.0, 0.4)),
    "DDoS":          ((350, 150), (200, 120),  0.2, 2,  (0.5, 0.95)),
    "SQL Injection": ((70, 30),   (1700, 600), 1.5, 1,  (0.05, 0.45)),
    "Port Scan":     ((110, 45),  (70, 40),    0.1, 45, (0.4, 0.9)),
    "Malware":       ((80, 35),   (1200, 650), 0.8, 4,  (0.15, 0.6)),
}
MIX = [0.62, 0.10, 0.10, 0.10, 0.08]  # share of each traffic type in live flows


def sample(kind, g):
    rate, payload, failed, ports, syn = PROFILES[kind]
    return {"request_rate": max(1.0, g.normal(*rate)), "payload_size": max(20.0, g.normal(*payload)),
            "failed_logins": int(g.poisson(failed)), "unique_ports": int(g.poisson(ports)) + 1,
            "syn_ratio": g.uniform(*syn), "attack_type": kind}


# ---------------- ML model ----------------
MODEL = {}


def train_model():
    seed = random.randint(0, 10_000)
    g = np.random.default_rng(seed)
    counts = {"Normal": 2400, "DDoS": 200, "SQL Injection": 200, "Port Scan": 200, "Malware": 200}
    data = pd.DataFrame([sample(k, g) for k, n in counts.items() for _ in range(n)])
    data["is_attack"] = (data["attack_type"] != "Normal").astype(int)
    tr, te = train_test_split(data, test_size=0.25, random_state=seed, stratify=data["is_attack"])
    clf = RandomForestClassifier(n_estimators=100, random_state=seed, class_weight="balanced")
    clf.fit(tr[FEATURES], tr["is_attack"])
    pred = clf.predict(te[FEATURES])
    y = te["is_attack"]
    MODEL.update(
        clf=clf, n_train=len(tr), n_test=len(te),
        metrics={"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
                 "Recall": recall_score(y, pred), "F1 score": f1_score(y, pred)},
        cm=confusion_matrix(y, pred).tolist(),
        report=classification_report(y, pred, target_names=["Normal", "Attack"]),
        importance=dict(zip(FEATURES, clf.feature_importances_)),
    )


def sev_of(risk):
    return ("CRITICAL" if risk >= 80 else "HIGH" if risk >= 60 else
            "MEDIUM" if risk >= 40 else "LOW" if risk >= 20 else "INFO")


def score(df):
    """Hybrid risk = model probability + signature rule hits."""
    df = df.copy()
    prob = MODEL["clf"].predict_proba(df[FEATURES])[:, 1]
    r1 = (df["request_rate"] > 250).to_numpy()
    r2 = (df["failed_logins"] >= 3).to_numpy()
    r3 = (df["syn_ratio"] > 0.7).to_numpy()
    hits = r1.astype(int) + r2.astype(int) + r3.astype(int)
    df["alert"] = (hits > 0) | (prob > 0.5)
    df["alert_type"] = np.select([r1, r2, r3, prob > 0.5], RULE_NAMES, default="-")
    df["risk"] = np.minimum(100, 45 * prob + 18 * hits).round(2)
    df["severity"] = df["risk"].map(sev_of)
    return df


def new_flows(n):
    kinds = rng.choice(list(PROFILES), size=n, p=MIX)
    df = pd.DataFrame([sample(k, rng) for k in kinds])
    df["time"] = time.strftime("%H:%M:%S")
    df["src_ip"] = [f"192.168.1.{random.randint(2, 255)}" for _ in range(n)]
    df["status"] = rng.choice(STATUSES, size=n)
    return score(df)


train_model()
FLOWS = new_flows(30)


# ---------------- charts ----------------
def b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", transparent=True, dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def severity_chart(alerts):
    counts = [int((alerts["severity"] == s).sum()) for s in SEVERITIES]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(SEVERITIES, counts, color=SEV_COLORS)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Count")
    ax.spines[["top", "right"]].set_visible(False)
    return b64(fig)


def type_chart(alerts):
    counts = alerts["alert_type"].value_counts()
    if counts.empty:
        return None
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.pie(counts.values, autopct="%1.0f%%", startangle=90, textprops={"color": "#07090c"},
           colors=["#ff2e4d", "#a259ff", "#00e5a0", "#ff7a45", "#6c5ce7"][:len(counts)])
    ax.legend(counts.index, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
    return b64(fig)


def ip_chart(alerts):
    top = alerts.groupby("src_ip")["risk"].max().sort_values().tail(8)
    if top.empty:
        return None
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.barh(top.index, top.values, color="#ff2e4d")
    ax.set_xlabel("Highest risk score")
    ax.spines[["top", "right"]].set_visible(False)
    return b64(fig)


def importance_chart():
    items = sorted(MODEL["importance"].items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#00e5a0")
    ax.set_xlabel("Feature importance")
    ax.spines[["top", "right"]].set_visible(False)
    return b64(fig)


# ---------------- routes ----------------
def flow_json(r):
    """One flow as plain JSON for the live feed: danger = raised an alert."""
    danger = bool(r["alert"])
    return {"time": r["time"], "src_ip": r["src_ip"], "danger": danger,
            "type": r["alert_type"] if danger else "Normal traffic",
            "severity": r["severity"] if danger else "SAFE",
            "risk": float(r["risk"]), "rate": int(round(r["request_rate"]))}


@app.route("/")
def dashboard():
    f_status = request.args.get("status", "ALL")
    f_sev = request.args.get("severity", "ALL")
    alerts = FLOWS[FLOWS["alert"]]
    shown = alerts
    if f_status != "ALL":
        shown = shown[shown["status"] == f_status]
    if f_sev != "ALL":
        shown = shown[shown["severity"] == f_sev]
    kpi = {
        "Total network flows": (len(FLOWS), "Live telemetry"),
        "Suspicious traffic": (len(alerts), "Behavioral anomalies"),
        "Open alerts": (int((alerts["status"] == "Open").sum()), "Needs triage"),
        "Critical alerts": (int((alerts["severity"] == "CRITICAL").sum()), "Immediate review"),
        "Average risk score": (round(float(FLOWS["risk"].mean()), 2), "Hybrid risk model"),
    }
    table = shown.sort_values("risk", ascending=False).head(50).to_dict("records")
    return render_template_string(
        PAGE, kpi=kpi, alerts=table, shown_count=len(shown), statuses=["ALL"] + STATUSES,
        recent=[flow_json(r) for _, r in FLOWS.tail(8).iterrows()],
        severities=["ALL"] + SEVERITIES, f_status=f_status, f_sev=f_sev,
        sev_chart=severity_chart(shown), type_chart=type_chart(shown), ip_chart=ip_chart(shown),
        imp_chart=importance_chart(), metrics=MODEL["metrics"], cm=MODEL["cm"],
        report=MODEL["report"], n_train=MODEL["n_train"], n_test=MODEL["n_test"])


@app.post("/api/next")
def api_next():
    """Live feed calls this: generate one new flow, score it, keep it in FLOWS."""
    global FLOWS
    f = new_flows(1)
    FLOWS = pd.concat([FLOWS, f], ignore_index=True).tail(300).reset_index(drop=True)
    return jsonify(flow_json(f.iloc[0]))


@app.post("/generate")
def generate():
    global FLOWS
    FLOWS = new_flows(30)
    return redirect("/")


@app.post("/train")
def train():
    global FLOWS
    train_model()
    FLOWS = score(FLOWS)
    return redirect("/")


@app.post("/simulate")
def simulate():
    global FLOWS
    FLOWS = pd.concat([FLOWS, new_flows(10)], ignore_index=True)
    return redirect("/")


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Network IDS Dashboard</title>
<style>
  :root { --bg:#07090c; --side:#0b0f13; --card:#0d1217; --line:#1c2a25; --ink:#e6f1ec; --muted:#8aa39a;
          --red:#ff2e4d; --green:#00e5a0; --purple:#a259ff; --orange:#ff7a45; }
  * { box-sizing: border-box; }
  body { margin:0; color:var(--ink); font-family:"Segoe UI",system-ui,sans-serif; line-height:1.5;
         background: radial-gradient(900px 420px at 95% -10%, rgba(162,89,255,.14), transparent 60%),
                     radial-gradient(800px 420px at -10% 0%, rgba(255,46,77,.10), transparent 55%), var(--bg); }
  .layout { display:flex; min-height:100vh; }
  aside { width:270px; flex:none; background:var(--side); padding:28px 20px; border-right:1px solid var(--line); }
  aside h2 { margin:0 0 6px; font-size:1.25rem; color:var(--green); }
  aside p { color:var(--muted); font-size:.9rem; margin:0 0 18px; }
  label { display:block; font-size:.85rem; color:var(--muted); margin:14px 0 4px; }
  select, .btn { width:100%; padding:9px 10px; border-radius:6px; border:1px solid var(--line);
                 background:var(--bg); color:var(--ink); font:inherit; }
  select:focus-visible, .btn:focus-visible { outline:2px solid var(--purple); outline-offset:2px; }
  .btn { margin-top:10px; cursor:pointer; background:var(--card); text-align:left; }
  .btn:hover { border-color:var(--green); color:var(--green); }
  .facts { margin-top:26px; font-size:.85rem; color:var(--muted); border-top:1px solid var(--line); padding-top:16px; }
  .facts div { margin-bottom:8px; }
  main { flex:1; min-width:0; padding:32px 36px 56px; }
  h1 { font-size:2.1rem; margin:0 0 22px; padding-left:14px; border-left:4px solid var(--red); }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; }
  .kpi { background:var(--card); border:1px solid var(--line); border-top:3px solid var(--green); border-radius:8px; padding:14px 16px; }
  .kpi:nth-child(2) { border-top-color:var(--purple); }
  .kpi:nth-child(3) { border-top-color:var(--orange); }
  .kpi:nth-child(4) { border-top-color:var(--red); }
  .kpi small { color:var(--muted); font-size:.78rem; }
  .kpi b { display:block; font-family:Consolas,"Cascadia Code",monospace; font-size:1.9rem; line-height:1.25; }
  .kpi span { color:var(--green); font-size:.78rem; }
  .tabs { display:flex; gap:22px; margin:26px 0 18px; border-bottom:1px solid var(--line); flex-wrap:wrap; }
  .tab { background:none; border:0; color:var(--muted); font:inherit; padding:8px 0; cursor:pointer; border-bottom:2px solid transparent; }
  .tab:hover { color:var(--ink); }
  .tab.on { color:var(--green); border-bottom-color:var(--green); }
  .tab:focus-visible { outline:2px solid var(--purple); outline-offset:2px; }
  .pane { display:none; } .pane.on { display:block; }
  h3 { margin:6px 0 12px; font-size:1.15rem; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; }
  .box { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px; }
  .box img { width:100%; height:auto; display:block; }
  .box h4 { margin:0 0 8px; font-size:.95rem; color:var(--muted); font-weight:600; }
  .empty { color:var(--muted); padding:30px 0; text-align:center; }
  .scroll { overflow-x:auto; }
  table { width:100%; border-collapse:collapse; font-family:Consolas,"Cascadia Code",monospace; }
  th, td { text-align:left; padding:9px 12px; border-bottom:1px solid var(--line); font-size:.88rem; white-space:nowrap; }
  th { color:var(--muted); font-weight:600; }
  tr:hover td { background:rgba(162,89,255,.07); }
  .sev { padding:2px 9px; border-radius:4px; font-size:.78rem; font-weight:700; color:#07090c; }
  .CRITICAL{background:#ff2e4d}.HIGH{background:#ff7a45}.MEDIUM{background:#a259ff;color:#fff}.LOW{background:#00e5a0}
  .INFO{background:#26332d;color:var(--ink)}
  .cm { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:14px 0; }
  .cell { border-radius:8px; padding:12px 14px; } .cell b { display:block; font-size:1.6rem; font-family:Consolas,monospace; }
  .ok { background:rgba(0,229,160,.10); border:1px solid rgba(0,229,160,.5); color:var(--green); }
  .no { background:rgba(255,46,77,.10); border:1px solid rgba(255,46,77,.5); color:var(--red); }
  pre { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:14px; overflow-x:auto; margin:0; color:#b8f5dc; }
  .note { color:var(--muted); font-size:.85rem; margin-top:26px; }
  .feedbar { display:flex; flex-wrap:wrap; gap:22px; align-items:center; margin-bottom:12px; }
  .feedbar b { font-family:Consolas,"Cascadia Code",monospace; font-size:1.3rem; margin-left:4px; }
  .safe-c { color:var(--green); } .danger-c { color:var(--red); }
  .mini { width:auto; margin:0 0 0 auto; padding:6px 14px; }
  #feed { display:flex; flex-direction:column; gap:6px; font-family:Consolas,"Cascadia Code",monospace; font-size:.88rem; }
  .logrow { display:flex; flex-wrap:wrap; align-items:center; gap:6px 16px; padding:9px 12px; border-radius:6px; border-left:4px solid; }
  .logrow.safe { border-left-color:var(--green); background:rgba(0,229,160,.06); }
  .logrow.danger { border-left-color:var(--red); background:rgba(255,46,77,.14); }
  .chip { min-width:78px; text-align:center; padding:2px 8px; border-radius:4px; font-weight:700; font-size:.78rem; }
  .safe .chip { background:rgba(0,229,160,.18); color:var(--green); }
  .danger .chip { background:var(--red); color:#fff; }
  .safe .what { color:var(--muted); }
  .danger .what { color:#ffb3bf; font-weight:700; }
  .meta { color:var(--muted); margin-left:auto; }
  .logrow.new.danger { animation:alarm 1.4s ease-out; }
  @keyframes alarm { 0% { background:rgba(255,46,77,.5); box-shadow:0 0 22px rgba(255,46,77,.8); } 100% { box-shadow:none; } }
  @media (prefers-reduced-motion:reduce) { .logrow.new.danger { animation:none; } }
  .banner { display:flex; flex-wrap:wrap; align-items:center; gap:12px 24px; padding:14px 18px; margin:0 0 20px;
            border-radius:8px; border:1px solid; font-family:Consolas,"Cascadia Code",monospace; }
  .banner b { display:block; font-size:1.35rem; }
  .banner .sub { font-size:.85rem; color:var(--muted); }
  .banner.ok { border-color:rgba(0,229,160,.5); background:rgba(0,229,160,.08); color:var(--green); }
  .banner.warn { border-color:rgba(162,89,255,.65); background:rgba(162,89,255,.13); color:#c9a3ff; }
  .banner.attack { border-color:var(--red); background:rgba(255,46,77,.2); color:#ff6b84; animation:throb 1s ease-in-out infinite; }
  .meter { flex:1; min-width:160px; height:10px; background:#141c19; border-radius:5px; overflow:hidden; }
  .meter i { display:block; height:100%; width:0; background:linear-gradient(90deg,#00e5a0,#a259ff,#ff2e4d); transition:width .5s; }
  #clock { color:var(--muted); }
  .logrow.crit { box-shadow:inset 0 0 0 1px rgba(255,46,77,.65); }
  body::before { content:""; position:fixed; inset:0; pointer-events:none; z-index:60; transition:box-shadow .6s; }
  body.attack::before { box-shadow:inset 0 0 150px rgba(255,46,77,.5); animation:vignette 1.1s ease-in-out infinite alternate; }
  body::after { content:""; position:fixed; inset:0; pointer-events:none; z-index:59;
                background:repeating-linear-gradient(0deg, rgba(255,255,255,.025) 0 1px, transparent 1px 3px); }
  @keyframes throb { 50% { box-shadow:0 0 28px rgba(255,46,77,.75); } }
  @keyframes vignette { to { box-shadow:inset 0 0 90px rgba(255,46,77,.25); } }
  @media (prefers-reduced-motion:reduce) { .banner.attack, body.attack::before { animation:none; } }
  @media (max-width:800px){ .layout{flex-direction:column} aside{width:100%} main{padding:24px 16px} }
</style>
</head>
<body>
<div class="layout">
  <aside>
    <h2>Simulation Controls</h2>
    <p>Create synthetic network activity and refresh the analytics view.</p>
    <form method="get" action="/">
      <label for="status">Alert status filter</label>
      <select id="status" name="status" onchange="this.form.submit()">
        {% for s in statuses %}<option {{ 'selected' if s == f_status }}>{{ s }}</option>{% endfor %}
      </select>
      <label for="severity">Alert severity filter</label>
      <select id="severity" name="severity" onchange="this.form.submit()">
        {% for s in severities %}<option {{ 'selected' if s == f_sev }}>{{ s }}</option>{% endfor %}
      </select>
    </form>
    <form method="post" action="/generate"><button class="btn" type="submit">Generate sample dataset</button></form>
    <form method="post" action="/train"><button class="btn" type="submit">Train ML model</button></form>
    <form method="post" action="/simulate"><button class="btn" type="submit">Run live simulator</button></form>
    <div class="facts">
      <div>Data source: synthetic flow generation</div>
      <div>Detection model: signature rules + Random Forest anomaly score</div>
    </div>
  </aside>

  <main>
    <h1>Network Intrusion Detection System (IDS) Simulation</h1>
    <div id="banner" class="banner ok" role="status">
      <div><b id="bannerState">ALL SYSTEMS NOMINAL</b><span class="sub" id="bannerSub">Traffic within normal behavior</span></div>
      <div class="meter" title="Share of dangerous flows in the last 10"><i id="meterFill"></i></div>
      <span id="clock"></span>
      <button class="btn mini" id="sound" type="button">Sound: off</button>
    </div>
    <div class="kpis">
      {% for name, v in kpi.items() %}
      <div class="kpi"><small>{{ name }}</small><b>{{ v[0] }}</b><span>{{ v[1] }}</span></div>
      {% endfor %}
    </div>

    <div class="tabs" role="tablist">
      <button class="tab" data-tab="overview">Overview</button>
      <button class="tab" data-tab="alerts">Alert Investigation</button>
      <button class="tab" data-tab="analytics">Threat Analytics</button>
      <button class="tab" data-tab="reports">Reports</button>
    </div>

    <section class="pane" id="overview">
      <h3>Live Traffic Feed</h3>
      <div class="box">
        <div class="feedbar">
          <span class="safe-c">Safe <b id="nSafe">0</b></span>
          <span class="danger-c">Danger <b id="nDanger">0</b></span>
          <button class="btn mini" id="toggle" type="button">Pause feed</button>
        </div>
        <div id="feed"></div>
      </div>

      <h3 style="margin-top:26px">Threat Overview</h3>
      <div class="grid">
        <div class="box"><h4>Severity Distribution</h4><img alt="Severity distribution bar chart" src="data:image/png;base64,{{ sev_chart }}"></div>
        <div class="box"><h4>Top Alert Types</h4>
          {% if type_chart %}<img alt="Alert types pie chart" src="data:image/png;base64,{{ type_chart }}">
          {% else %}<div class="empty">No alerts match the current filters.</div>{% endif %}</div>
      </div>
    </section>

    <section class="pane" id="alerts">
      <h3>Alert Investigation ({{ shown_count }} alerts)</h3>
      <div class="box scroll">
        {% if alerts %}
        <table>
          <tr><th>Time</th><th>Source IP</th><th>Alert type</th><th>Severity</th><th>Risk</th><th>Status</th><th>Req/s</th><th>Failed logins</th><th>Ports</th></tr>
          {% for a in alerts %}
          <tr><td>{{ a.time }}</td><td>{{ a.src_ip }}</td><td>{{ a.alert_type }}</td>
              <td><span class="sev {{ a.severity }}">{{ a.severity }}</span></td><td>{{ a.risk }}</td>
              <td>{{ a.status }}</td><td>{{ a.request_rate | round | int }}</td>
              <td>{{ a.failed_logins }}</td><td>{{ a.unique_ports }}</td></tr>
          {% endfor %}
        </table>
        {% else %}<div class="empty">No alerts match the current filters.</div>{% endif %}
      </div>
    </section>

    <section class="pane" id="analytics">
      <h3>Threat Analytics</h3>
      <div class="grid">
        <div class="box"><h4>Riskiest source IPs</h4>
          {% if ip_chart %}<img alt="Riskiest source IPs bar chart" src="data:image/png;base64,{{ ip_chart }}">
          {% else %}<div class="empty">No alerts match the current filters.</div>{% endif %}</div>
        <div class="box"><h4>What the model relies on</h4><img alt="Feature importance bar chart" src="data:image/png;base64,{{ imp_chart }}"></div>
      </div>
    </section>

    <section class="pane" id="reports">
      <h3>Model Report</h3>
      <div class="kpis">
        {% for name, v in metrics.items() %}<div class="kpi"><small>{{ name }}</small><b>{{ (v * 100) | round(1) }}%</b></div>{% endfor %}
      </div>
      <div class="cm">
        <div class="cell ok"><b>{{ cm[0][0] }}</b>Normal traffic passed correctly</div>
        <div class="cell no"><b>{{ cm[0][1] }}</b>False alarms</div>
        <div class="cell no"><b>{{ cm[1][0] }}</b>Missed attacks</div>
        <div class="cell ok"><b>{{ cm[1][1] }}</b>Attacks caught</div>
      </div>
      <pre>{{ report }}</pre>
      <p class="note">Trained on {{ n_train }} synthetic flows, evaluated on {{ n_test }} held-out flows. Synthetic data, so these scores do not predict real-world performance.</p>
    </section>
  </main>
</div>
<script>
  const tabs = document.querySelectorAll(".tab"), panes = document.querySelectorAll(".pane");
  function show(name) {
    tabs.forEach(t => t.classList.toggle("on", t.dataset.tab === name));
    panes.forEach(p => p.classList.toggle("on", p.id === name));
    try { sessionStorage.setItem("tab", name); } catch (e) {}
  }
  tabs.forEach(t => t.addEventListener("click", () => show(t.dataset.tab)));
  let saved = "overview";
  try { saved = sessionStorage.getItem("tab") || "overview"; } catch (e) {}
  show(saved);

  // ---- live traffic feed ----
  const feed = document.getElementById("feed"), nSafe = document.getElementById("nSafe"),
        nDanger = document.getElementById("nDanger"), toggle = document.getElementById("toggle");
  let safeCount = 0, dangerCount = 0, timer = null;
  const win = [], banner = document.getElementById("banner"), bState = document.getElementById("bannerState"),
        bSub = document.getElementById("bannerSub"), meter = document.getElementById("meterFill");
  const LEVELS = {
    ok:     ["ALL SYSTEMS NOMINAL", "Traffic within normal behavior"],
    warn:   ["ELEVATED THREAT LEVEL", "Suspicious activity detected, analysts on watch"],
    attack: ["UNDER ATTACK", "Multiple high-severity intrusions in progress"],
  };
  function updateThreat() {
    const dangers = win.filter(w => w.d).length, hot = win.filter(w => w.d && (w.s === "CRITICAL" || w.s === "HIGH")).length;
    const level = (hot >= 3 || dangers >= 6) ? "attack" : (dangers >= 3 || hot >= 1) ? "warn" : "ok";
    banner.className = "banner " + level;
    bState.textContent = LEVELS[level][0]; bSub.textContent = LEVELS[level][1];
    meter.style.width = Math.min(100, dangers * 10) + "%";
    document.body.classList.toggle("attack", level === "attack");
    document.title = level === "attack" ? "UNDER ATTACK - Network IDS" : "Network IDS Dashboard";
  }
  function track(f) { win.push({d: f.danger, s: f.severity}); if (win.length > 10) win.shift(); updateThreat(); }

  let audio = null, soundOn = false;
  function beep() {
    if (!audio) return;
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "square"; o.frequency.value = 880; g.gain.value = 0.04;
    o.connect(g); g.connect(audio.destination);
    o.frequency.setValueAtTime(660, audio.currentTime + 0.12);
    o.start(); o.stop(audio.currentTime + 0.24);
  }
  document.getElementById("sound").addEventListener("click", e => {
    soundOn = !soundOn;
    if (soundOn && !audio) audio = new (window.AudioContext || window.webkitAudioContext)();
    e.target.textContent = "Sound: " + (soundOn ? "on" : "off");
    if (soundOn) beep();
  });
  const clock = document.getElementById("clock");
  function tickClock() { clock.textContent = "SOC time " + new Date().toLocaleTimeString(); }
  tickClock(); setInterval(tickClock, 1000);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
  function addRow(f, fresh) {
    const row = document.createElement("div");
    row.className = "logrow " + (f.danger ? "danger" : "safe") + (fresh ? " new" : "") + (f.severity === "CRITICAL" ? " crit" : "");
    row.innerHTML = '<span class="chip">' + (f.danger ? "DANGER" : "SAFE") + '</span>' +
      '<span>' + esc(f.time) + '</span><span>' + esc(f.src_ip) + '</span>' +
      '<span class="what">' + esc(f.type) + '</span>' +
      (f.danger ? '<span class="sev ' + esc(f.severity) + '">' + esc(f.severity) + '</span>' : '') +
      '<span class="meta">risk ' + f.risk + ', ' + f.rate + ' req/s</span>';
    feed.prepend(row);
    while (feed.children.length > 12) feed.removeChild(feed.lastChild);
    if (f.danger) { dangerCount++; nDanger.textContent = dangerCount; }
    else { safeCount++; nSafe.textContent = safeCount; }
    track(f);
    if (fresh && f.danger && soundOn && (f.severity === "CRITICAL" || f.severity === "HIGH")) beep();
  }
  async function tick() {
    try { const r = await fetch("/api/next", {method: "POST"}); if (r.ok) addRow(await r.json(), true); } catch (e) {}
  }
  const initial = {{ recent | tojson }};
  initial.forEach(f => addRow(f, false));
  timer = setInterval(tick, 1500);
  toggle.addEventListener("click", () => {
    if (timer) { clearInterval(timer); timer = null; toggle.textContent = "Resume feed"; }
    else { timer = setInterval(tick, 1500); toggle.textContent = "Pause feed"; }
  });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=True)