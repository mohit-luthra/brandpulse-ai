from __future__ import annotations

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(
    page_title="BrandPulse AI",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,700;0,900;1,700&family=JetBrains+Mono:wght@400;500;700&family=Libre+Franklin:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

:root {
    --bg:       #05050e;
    --s1:       #0c0c1a;
    --s2:       #101020;
    --border:   #1a1a32;
    --border2:  #252550;
    --accent:   #c8ff00;
    --red:      #ff3d57;
    --green:    #00e87a;
    --orange:   #ff8c42;
    --yellow:   #f7c948;
    --text:     #ffffff;
    --text2:    #e0e0f0;
    --muted:    #9090b8;
    --muted2:   #505078;
    --mono:     'JetBrains Mono', monospace;
    --serif:    'Playfair Display', serif;
    --sans:     'Libre Franklin', sans-serif;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
}
[data-testid="stHeader"], .stDeployButton, #MainMenu, footer { display: none !important; }
section[data-testid="stSidebar"] { display: none !important; }
[data-testid="stAppViewContainer"] > div:first-child { padding-top: 0 !important; }
.block-container { padding: 2rem 3rem !important; max-width: 1400px !important; }

::-webkit-scrollbar { width: 3px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border2); }

/* Scan line */
@keyframes scan { 0% { left: -20%; } 100% { left: 110%; } }
.scan-line {
    position: fixed; top: 0; height: 2px; width: 20%;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    animation: scan 2.5s ease-in-out;
    animation-fill-mode: forwards;
    z-index: 9999;
    box-shadow: 0 0 20px var(--accent);
}

/* ── NAV ─────────────────────────────────────── */
.nav {
    display: flex; align-items: center; justify-content: space-between;
    padding: 1.2rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0;
}
.nav-logo {
    display: flex; align-items: baseline; gap: 0.6rem;
}
.nav-logo-mark {
    font-family: var(--mono);
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: -0.02em;
    text-shadow: 0 0 20px rgba(200,255,0,0.4);
}
.nav-logo-name {
    font-family: var(--mono);
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
.nav-logo-sub {
    font-family: var(--mono);
    font-size: 0.68rem;
    color: var(--muted);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 4px;
}
.nav-right {
    display: flex; align-items: center; gap: 1.5rem;
}
.nav-live {
    display: flex; align-items: center; gap: 6px;
    font-family: var(--mono);
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.2} }
.live-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: var(--green);
    animation: blink 2s infinite;
    box-shadow: 0 0 6px var(--green);
}
.nav-sources {
    font-family: var(--mono);
    font-size: 0.6rem;
    color: var(--muted2);
    letter-spacing: 0.08em;
}

/* ── HERO ────────────────────────────────────── */
.hero { padding: 3rem 0 2rem; }
.hero-eyebrow {
    font-family: var(--mono);
    font-size: 0.65rem;
    color: var(--accent);
    letter-spacing: 0.25em;
    text-transform: uppercase;
    margin-bottom: 1rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.hero-eyebrow::before {
    content: '';
    display: inline-block;
    width: 24px; height: 1px;
    background: var(--accent);
}
.hero-h1 {
    font-family: var(--serif);
    font-size: clamp(2.8rem, 5.5vw, 5rem);
    font-weight: 900;
    color: var(--text);
    line-height: 1.0;
    letter-spacing: -0.03em;
    margin-bottom: 1rem;
}
.hero-h1 em {
    font-style: italic;
    color: var(--accent);
}
.hero-body {
    font-family: var(--sans);
    font-size: 1.05rem;
    color: var(--muted);
    font-weight: 300;
    margin-bottom: 1.5rem;
    max-width: 540px;
    line-height: 1.6;
}
.pipeline-row {
    display: flex; gap: 0.4rem; flex-wrap: wrap; margin-bottom: 0;
}
.ptag {
    font-family: var(--mono);
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    border: 1px solid rgba(200,255,0,0.25);
    background: rgba(200,255,0,0.04);
    padding: 4px 12px;
    border-radius: 2px;
}

/* ── INPUT ───────────────────────────────────── */
.input-row { margin-top: 1rem; }

.stTextInput > div > div > input {
    background: var(--s1) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 4px !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
    font-size: 1.1rem !important;
    font-weight: 500 !important;
    padding: 0.85rem 1.2rem !important;
    transition: border-color 0.2s !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(200,255,0,0.08) !important;
}
.stTextInput > div > div > input::placeholder { color: var(--muted2) !important; }
.stTextInput label { display: none !important; }
.stTextInput > div > div { border: none !important; background: transparent !important; box-shadow: none !important; }

.stButton > button {
    background: var(--accent) !important;
    color: #000000 !important;
    border: none !important;
    border-radius: 4px !important;
    font-family: var(--mono) !important;
    font-size: 0.85rem !important;
    font-weight: 800 !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    width: 100% !important;
    height: 52px !important;
    margin-top: 0 !important;
    padding: 0 !important;
    transition: all 0.15s ease !important;
    line-height: 52px !important;
}
.stButton > button:hover {
    background: #e0ff40 !important;
    box-shadow: 0 0 30px rgba(200,255,0,0.35) !important;
    transform: translateY(-1px) !important;
}
.stButton > button p {
    color: #000000 !important;
    font-weight: 800 !important;
}

/* Force input same height */
.stTextInput > div > div > input {
    background: var(--s1) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 4px !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
    font-size: 1.05rem !important;
    font-weight: 500 !important;
    padding: 0.9rem 1.2rem !important;
    height: 52px !important;
    transition: border-color 0.2s !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(200,255,0,0.08) !important;
}
.stTextInput > div > div > input::placeholder { color: var(--muted2) !important; }
.stTextInput label { display: none !important; }
.stTextInput > div > div { border: none !important; background: transparent !important; box-shadow: none !important; }

/* Kill Streamlit's label gap so button aligns with input */
[data-testid="stTextInput"] { margin-bottom: 0 !important; }
[data-testid="stTextInput"] > label { display: none !important; height: 0 !important; margin: 0 !important; padding: 0 !important; }
[data-testid="stTextInput"] > div { margin-top: 0 !important; }
div[data-testid="column"]:last-child .stButton { margin-top: 0 !important; }
div[data-testid="column"]:last-child .stButton > button { margin-top: 0 !important; }

/* ALL text white by default */
p, div, span, li, a { color: var(--text2) !important; }
h1, h2, h3, h4, h5, h6 { color: var(--text) !important; }
.summary { color: var(--text) !important; font-size: 1.05rem !important; }
.hero-body { color: var(--muted) !important; font-size: 1.1rem !important; }
.issue-detail, .rec-why, .bright-item, .comp-box { color: var(--text2) !important; }
.sc-sub, .rec-time, .diff-label, .sec-head { color: var(--muted) !important; }
.nav-logo-sub, .nav-sources, .hint, .footer-l, .footer-r { color: var(--muted) !important; }

.hint {
    font-family: var(--mono);
    font-size: 0.65rem;
    color: var(--muted);
    letter-spacing: 0.08em;
    margin-top: 0.6rem;
}

/* Differentiator strip on empty state */
.diff-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    border-radius: 4px;
    overflow: hidden;
    margin-top: 2rem;
    max-width: 900px;
}
.diff-cell {
    background: var(--s1);
    padding: 1.1rem 1.4rem;
}
.diff-label {
    font-family: var(--mono);
    font-size: 0.58rem;
    color: var(--muted2);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}
.diff-val {
    font-family: var(--sans);
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1.4;
}
.diff-val.ac { color: var(--accent); }

/* ── DIVIDER ─────────────────────────────────── */
.div { border: none; border-top: 1px solid var(--border); margin: 1.5rem 0; }

/* ── BRAND HEADLINE ──────────────────────────── */
.brand-headline {
    display: flex; align-items: baseline;
    gap: 1.5rem;
    margin-bottom: 1.5rem;
    padding-bottom: 1.2rem;
    border-bottom: 1px solid var(--border);
}
.brand-name {
    font-family: var(--serif);
    font-size: clamp(2.5rem, 4vw, 3.8rem);
    font-weight: 900;
    color: var(--text);
    letter-spacing: -0.02em;
    line-height: 1;
}
.brand-status-chip {
    font-family: var(--mono);
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 5px 14px;
    border-radius: 3px;
}
.chip-thriving { background: rgba(0,232,122,0.12); color: var(--green); border: 1px solid rgba(0,232,122,0.2); }
.chip-stable { background: rgba(247,201,72,0.12); color: var(--yellow); border: 1px solid rgba(247,201,72,0.2); }
.chip-pressure { background: rgba(255,140,66,0.12); color: var(--orange); border: 1px solid rgba(255,140,66,0.2); }
.chip-crisis { background: rgba(255,61,87,0.12); color: var(--red); border: 1px solid rgba(255,61,87,0.2); }

/* ── SCORE GRID ──────────────────────────────── */
.score-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr 1fr;
    gap: 1px;
    background: var(--border);
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    margin-bottom: 1.5rem;
}
.score-cell {
    background: var(--s1);
    padding: 1.4rem 1.6rem;
    position: relative;
}
.score-cell.accent-left::before {
    content: '';
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 3px;
    background: var(--accent);
}
.sc-label {
    font-family: var(--mono);
    font-size: 0.6rem;
    color: var(--muted);
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}
.sc-value {
    font-family: var(--mono);
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1;
}
.sc-value.green { color: var(--green); }
.sc-value.yellow { color: var(--yellow); }
.sc-value.orange { color: var(--orange); }
.sc-value.red { color: var(--red); }
.sc-sub {
    font-family: var(--mono);
    font-size: 0.6rem;
    color: var(--muted2);
    margin-top: 0.3rem;
}

/* ── VERDICT ─────────────────────────────────── */
.verdict {
    font-family: var(--serif);
    font-size: 1.3rem;
    font-weight: 700;
    font-style: italic;
    color: var(--text);
    line-height: 1.5;
    padding: 1.1rem 1.5rem;
    border-left: 3px solid var(--accent);
    background: var(--s1);
    border-radius: 0 4px 4px 0;
    margin-bottom: 1rem;
}
.summary {
    font-family: var(--sans);
    font-size: 1rem;
    color: var(--text2);
    line-height: 1.8;
    font-weight: 300;
    margin-bottom: 1.5rem;
}

/* ── NEWS BRIEFING ───────────────────────────── */
.briefing-box {
    background: var(--s2);
    border: 1px solid var(--border2);
    border-radius: 6px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.briefing-box::after {
    content: '';
    position: absolute;
    top: 0; right: 0;
    width: 200px; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(200,255,0,0.02));
    pointer-events: none;
}
.briefing-label {
    font-family: var(--mono);
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 1rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.briefing-label::before {
    content: '';
    display: inline-block;
    width: 16px; height: 1px;
    background: var(--accent);
}
.briefing-text {
    font-family: var(--sans);
    font-size: 0.95rem;
    color: var(--text2);
    line-height: 1.8;
    font-weight: 300;
}
.briefing-loading {
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--muted);
    letter-spacing: 0.08em;
}

/* ── SECTION HEAD ────────────────────────────── */
.sec-head {
    font-family: var(--mono);
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.8rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
}

/* ── ISSUE CARDS ─────────────────────────────── */
.issue {
    background: var(--s1);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.2s, transform 0.1s;
    cursor: default;
}
.issue:hover { border-color: var(--border2); transform: translateX(2px); }
.issue-badge {
    font-family: var(--mono);
    font-size: 0.58rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 2px;
    display: inline-block;
    margin-bottom: 0.5rem;
}
.bh { background: rgba(255,61,87,0.1); color: var(--red); }
.bm { background: rgba(255,140,66,0.1); color: var(--orange); }
.bl { background: rgba(0,232,122,0.1); color: var(--green); }
.issue-title {
    font-family: var(--sans);
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text);
    margin-bottom: 0.3rem;
}
.issue-detail {
    font-family: var(--sans);
    font-size: 0.85rem;
    color: var(--muted);
    line-height: 1.6;
    font-weight: 300;
}

/* ── REC CARDS ───────────────────────────────── */
.rec {
    background: rgba(200,255,0,0.02);
    border: 1px solid rgba(200,255,0,0.08);
    border-radius: 4px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.2s, background 0.2s;
}
.rec:hover { border-color: rgba(200,255,0,0.2); background: rgba(200,255,0,0.04); }
.rec-action {
    font-family: var(--sans);
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--accent);
    margin-bottom: 0.3rem;
}
.rec-why {
    font-family: var(--sans);
    font-size: 0.85rem;
    color: var(--muted);
    line-height: 1.6;
    font-weight: 300;
}
.rec-time {
    font-family: var(--mono);
    font-size: 0.58rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted2);
    margin-top: 0.4rem;
}

/* ── BRIGHT / COMPETITOR ─────────────────────── */
.bright-item {
    font-family: var(--sans);
    font-size: 0.9rem;
    color: var(--muted);
    line-height: 1.7;
    font-weight: 300;
    padding: 0.6rem 0;
    border-bottom: 1px solid var(--border);
}
.bright-item:last-child { border: none; }
.bright-item b { color: var(--green); font-weight: 600; }
.comp-box {
    background: var(--s1);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1rem 1.2rem;
    font-family: var(--sans);
    font-size: 0.9rem;
    color: var(--muted);
    line-height: 1.7;
    font-weight: 300;
}

/* ── PROGRESS ────────────────────────────────── */
.stProgress > div > div { background: var(--border) !important; border-radius: 2px !important; }
.stProgress > div > div > div { background: var(--accent) !important; border-radius: 2px !important; }

/* ── EXPANDER ────────────────────────────────── */
[data-testid="stExpander"] {
    background: var(--s1) !important;
    border: 1px solid var(--border) !important;
    border-radius: 4px !important;
}
details summary p {
    font-family: var(--mono) !important;
    font-size: 0.65rem !important;
    color: var(--muted) !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
}

/* ── EMPTY STATE ─────────────────────────────── */
.empty {
    text-align: center;
    padding: 6rem 2rem;
}
.empty-mark {
    font-family: var(--mono);
    font-size: 4rem;
    color: var(--border2);
    display: block;
    margin-bottom: 1rem;
    line-height: 1;
}
.empty-text {
    font-family: var(--mono);
    font-size: 0.75rem;
    color: var(--muted2);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

/* ── FOOTER ──────────────────────────────────── */
.footer {
    border-top: 1px solid var(--border);
    padding: 1.5rem 0;
    margin-top: 3rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.footer-l, .footer-r {
    font-family: var(--mono);
    font-size: 0.62rem;
    color: var(--muted2);
    letter-spacing: 0.08em;
}

/* ── ANIMATIONS ──────────────────────────────── */
@keyframes fadeUp {
    from { opacity:0; transform:translateY(16px); }
    to   { opacity:1; transform:translateY(0); }
}
.a1 { animation: fadeUp 0.45s ease forwards; }
.a2 { animation: fadeUp 0.45s ease 0.08s forwards; opacity:0; }
.a3 { animation: fadeUp 0.45s ease 0.16s forwards; opacity:0; }
.a4 { animation: fadeUp 0.45s ease 0.24s forwards; opacity:0; }
.a5 { animation: fadeUp 0.45s ease 0.32s forwards; opacity:0; }

/* Counter animation */
@keyframes countUp {
    from { opacity:0.3; }
    to   { opacity:1; }
}
.counter { animation: countUp 0.6s ease forwards; }
</style>
<div class="scan-line"></div>
""", unsafe_allow_html=True)


def _chip_class(label: str) -> str:
    return {"Thriving":"chip-thriving","Stable":"chip-stable","Under Pressure":"chip-pressure","Crisis":"chip-crisis"}.get(label,"chip-stable")

def _score_color(label: str) -> str:
    return {"Thriving":"green","Stable":"yellow","Under Pressure":"orange","Crisis":"red"}.get(label,"yellow")

def _badge_class(urgency: str) -> str:
    return {"High":"bh","Medium":"bm","Low":"bl"}.get(urgency,"bm")


def _sentiment_ring(pos: float, neg: float, neu: float) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=["Positive","Negative","Neutral"],
        values=[pos, neg, neu],
        hole=0.70,
        marker=dict(colors=["#00e87a","#ff3d57","#1e1e40"], line=dict(color="#05050e", width=4)),
        textinfo="none",
        hovertemplate="%{label}: %{value}%<extra></extra>",
        direction="clockwise",
        sort=False,
    ))
    dominant_color = "#00e87a" if pos >= neg else "#ff3d57"
    dominant_val = pos if pos >= neg else neg
    dominant_lbl = "positive" if pos >= neg else "negative"
    fig.update_layout(
        showlegend=True,
        legend=dict(font=dict(color="#6868a0", size=10, family="JetBrains Mono"), orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
        margin=dict(t=10, b=45, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=240,
        annotations=[dict(
            text=f"<b style='font-size:18px'>{dominant_val}%</b><br><span style='font-size:10px; color:#6868a0'>{dominant_lbl}</span>",
            x=0.5, y=0.5,
            font=dict(color=dominant_color, size=15, family="JetBrains Mono"),
            showarrow=False,
        )]
    )
    return fig


def _topic_chart(topics: list) -> go.Figure | None:
    if not topics:
        return None
    items = topics[:8]
    labels = [t["label"][:30] + ("…" if len(t["label"]) > 30 else "") for t in items]
    values = [t["count"] for t in items]

    fig = go.Figure(go.Bar(
        x=values, y=labels,
        orientation="h",
        marker=dict(
            color=["rgba(200,255,0,0.9)" if i == 0 else f"rgba(36,36,72,{0.9 - i*0.08})" for i in range(len(items))],
            line=dict(color="#05050e", width=1),
        ),
        text=[str(v) for v in values],
        textposition="inside",
        textfont=dict(
            color=["#05050e" if i == 0 else "#6868a0" for i in range(len(items))],
            size=11, family="JetBrains Mono"
        ),
        hovertemplate="<b>%{y}</b><br>%{x} mentions<extra></extra>",
    ))
    fig.update_layout(
        margin=dict(t=5, b=5, l=5, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(color="#9090c0", tickfont=dict(size=11, family="JetBrains Mono"), autorange="reversed", tickcolor="#181830"),
        height=min(60 + len(items)*44, 380),
        bargap=0.28,
    )
    return fig


def _trends_chart(brand: str) -> go.Figure | None:
    try:
        from brandpulse.pipeline.scraper import get_trends_series
        df = get_trends_series(brand)
        if df.empty:
            return None
        avg = df["interest"].mean()
        fig = go.Figure()
        fig.add_hline(y=avg, line=dict(color="rgba(200,255,0,0.15)", width=1, dash="dot"), annotation_text=f"avg {avg:.0f}", annotation_font=dict(color="rgba(200,255,0,0.4)", size=9, family="JetBrains Mono"), annotation_position="top right")
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["interest"],
            mode="lines",
            line=dict(color="#c8ff00", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(200,255,0,0.06)",
            hovertemplate="%{x|%b %d}: <b>%{y}</b><extra></extra>",
        ))
        fig.update_layout(
            margin=dict(t=20, b=10, l=0, r=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, color="#6868a0", tickfont=dict(size=9, family="JetBrains Mono"), tickformat="%b %d"),
            yaxis=dict(showgrid=True, gridcolor="#181830", color="#6868a0", tickfont=dict(size=9, family="JetBrains Mono"), range=[0,105]),
            showlegend=False,
            height=200,
        )
        return fig
    except Exception:
        return None


def _generate_news_briefing(brand: str, df: pd.DataFrame, groq_key: str) -> str:
    try:
        from groq import Groq
        news_rows = df[df["source"].str.startswith("news_")].head(15)
        if news_rows.empty:
            news_rows = df.head(15)
        headlines = "\n".join([f"- {row['text'][:200]}" for _, row in news_rows.iterrows()])
        client = Groq(api_key=groq_key)
        resp = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a sharp news analyst. Write a concise 6-8 line briefing in paragraph form. No bullet points. No headers. Just flowing analysis like a quality newsletter."},
                {"role": "user", "content": f"Based on these recent news items and mentions about {brand}, write a 6-8 line intelligence briefing about what is currently happening with this brand. Focus on themes, trends, and what it means for the brand's reputation.\n\nMentions:\n{headlines}"}
            ],
            max_tokens=350,
            temperature=0.4,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        return f"Briefing unavailable: {exc}"


def _run_pipeline(brand: str) -> dict:
    from brandpulse.pipeline import run, PipelineError
    from brandpulse.api.server import _serialize
    try:
        report = run(brand)
        return {"ok": True, "data": _serialize(report)}
    except PipelineError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:
        return {"ok": False, "error": f"Unexpected error: {exc}"}


def main():
    # Nav
    st.markdown("""
    <div class="nav">
        <div>
            <div class="nav-logo">
                <span class="nav-logo-mark">◎</span>
                <span class="nav-logo-name">BrandPulse</span>
            </div>
            <div class="nav-logo-sub">Brand Intelligence Engine · v1.0</div>
        </div>
        <div class="nav-right">
            <div class="nav-live"><span class="live-dot"></span>Live</div>
            <div class="nav-sources">NewsAPI · HackerNews · Google Trends · Groq LLM</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Hero
    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">Real-time brand intelligence</div>
        <div class="hero-h1">What does the internet<br>really think about<br><em>any brand?</em></div>
        <div class="hero-body">4-layer ML pipeline — unsupervised topic discovery, transformer sentiment analysis, Google Trends tracking, and LLM narrative generation.</div>
        <div class="pipeline-row">
            <span class="ptag">01 · Data Pipeline</span>
            <span class="ptag">02 · BERTopic</span>
            <span class="ptag">03 · DistilBERT</span>
            <span class="ptag">04 · LLM Narrative</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Search row — 6:1 ratio, no spacer needed
    col_in, col_btn = st.columns([6, 1])
    with col_in:
        brand = st.text_input("b", placeholder="Enter brand — Zomato, CoinDCX, boAt, Zepto, Swiggy, Myntra...", label_visibility="collapsed")
    with col_btn:
        run_btn = st.button("ANALYSE")
    st.markdown('<div class="hint">Try: Zomato · Swiggy · boAt · CoinDCX · Zepto · Meesho · HDFC Bank · Myntra · Ola · PhonePe</div>', unsafe_allow_html=True)

    if not (run_btn and brand.strip()):
        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown("""
        <div style="padding: 2rem 0 1rem;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.62rem; color:#383860; letter-spacing:0.2em; text-transform:uppercase; margin-bottom:1.5rem;">
                What makes this different
            </div>
            <div class="diff-strip">
                <div class="diff-cell">
                    <div class="diff-label">vs ChatGPT</div>
                    <div class="diff-val ac">Real-time data</div>
                </div>
                <div class="diff-cell">
                    <div class="diff-label">vs Brandwatch</div>
                    <div class="diff-val ac">Free to use</div>
                </div>
                <div class="diff-cell">
                    <div class="diff-label">vs Google Alerts</div>
                    <div class="diff-val ac">ML synthesis</div>
                </div>
                <div class="diff-cell">
                    <div class="diff-label">vs Manual research</div>
                    <div class="diff-val ac">3 minutes flat</div>
                </div>
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.6rem; color:#242448; letter-spacing:0.1em; margin-top:1rem;">
                4 data sources · BERTopic unsupervised clustering · DistilBERT sentiment · Llama 3.1 narrative
            </div>
        </div>
        <div class="empty" style="padding: 3rem 2rem;">
            <span class="empty-mark">◎</span>
            <div class="empty-text">Enter a brand name above to begin</div>
        </div>
        """, unsafe_allow_html=True)
        _footer()
        return

    st.markdown('<hr class="div">', unsafe_allow_html=True)

    prog = st.progress(0)
    status = st.empty()
    stages = [
        (18, "01 · Scraping NewsAPI and HackerNews..."),
        (42, "02 · Generating embeddings, fitting BERTopic clusters..."),
        (68, "03 · Running DistilBERT sentiment classification..."),
        (88, "04 · Generating Groq LLM narrative..."),
    ]

    import threading, time
    box = {}

    def _run():
        box["r"] = _run_pipeline(brand.strip())

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    idx = 0
    while t.is_alive():
        if idx < len(stages):
            prog.progress(stages[idx][0])
            status.markdown(f'<div style="font-family:var(--mono);font-size:0.68rem;color:var(--muted);letter-spacing:0.08em;padding:0.3rem 0;">{stages[idx][1]}</div>', unsafe_allow_html=True)
            idx = min(idx + 1, len(stages) - 1)
        time.sleep(3)
    t.join()
    prog.empty()
    status.empty()

    result = box.get("r", {"ok": False, "error": "No result"})
    if not result["ok"]:
        st.error(result["error"])
        return

    data = result["data"]
    s = data["sentiment"]
    topics = data["topics"]
    clr = _score_color(data["health_label"])
    chip = _chip_class(data["health_label"])

    # Brand headline
    st.markdown(f"""
    <div class="brand-headline a1">
        <div class="brand-name">{data['brand']}</div>
        <span class="brand-status-chip {chip}">{data['health_label']}</span>
    </div>
    """, unsafe_allow_html=True)

    # Score grid — full width, 4 columns
    st.markdown(f"""
    <div class="score-grid a2">
        <div class="score-cell accent-left">
            <div class="sc-label">Health Score</div>
            <div class="sc-value {clr} counter">{data['health_score']}<span style="font-size:1rem;color:var(--muted2)">/100</span></div>
            <div class="sc-sub">Brand pulse index</div>
        </div>
        <div class="score-cell">
            <div class="sc-label">Positive Sentiment</div>
            <div class="sc-value green counter">{s['positive_pct']}%</div>
            <div class="sc-sub">of all mentions</div>
        </div>
        <div class="score-cell">
            <div class="sc-label">Negative Sentiment</div>
            <div class="sc-value red counter">{s['negative_pct']}%</div>
            <div class="sc-sub">of all mentions</div>
        </div>
        <div class="score-cell">
            <div class="sc-label">Mentions Analysed</div>
            <div class="sc-value counter">{data['total_mentions']}</div>
            <div class="sc-sub">Last 30 days</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Verdict
    st.markdown(f'<div class="verdict a3">{data["week_verdict"]}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="summary a3">{data["executive_summary"]}</div>', unsafe_allow_html=True)

    # News briefing
    groq_key = os.environ.get("GROQ_API_KEY", "")
    if groq_key:
        cached_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", f"{brand.strip().lower().replace(' ','_')}.csv")
        briefing_text = ""
        if os.path.exists(cached_path):
            with st.spinner(""):
                df_raw = pd.read_csv(cached_path)
                briefing_text = _generate_news_briefing(brand.strip(), df_raw, groq_key)
        if briefing_text:
            st.markdown(f"""
            <div class="briefing-box a4">
                <div class="briefing-label">What's happening right now</div>
                <div class="briefing-text">{briefing_text}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<hr class="div">', unsafe_allow_html=True)

    # Charts row
    col_ring, col_topics = st.columns([1, 2])
    with col_ring:
        st.markdown('<div class="sec-head">Sentiment Breakdown</div>', unsafe_allow_html=True)
        st.plotly_chart(_sentiment_ring(s["positive_pct"], s["negative_pct"], s["neutral_pct"]), use_container_width=True, config={"displayModeBar": False})

    with col_topics:
        st.markdown('<div class="sec-head">Discussion Topics — Auto-Discovered via BERTopic <span style="color:var(--muted2);font-weight:400">no labels used</span></div>', unsafe_allow_html=True)
        fig_t = _topic_chart(topics)
        if fig_t:
            st.plotly_chart(fig_t, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown('<div style="color:var(--muted2);font-family:var(--mono);font-size:0.75rem;padding:2rem 0">Insufficient data for topic clustering</div>', unsafe_allow_html=True)

    # Trends chart
    fig_trends = _trends_chart(brand.strip())
    if fig_trends:
        st.markdown('<hr class="div">', unsafe_allow_html=True)
        st.markdown('<div class="sec-head">Google Search Interest — India, last 90 days <span style="color:var(--muted2);font-weight:400">index 0–100</span></div>', unsafe_allow_html=True)
        st.plotly_chart(fig_trends, use_container_width=True, config={"displayModeBar": False})

    # Word cloud
    try:
        from brandpulse.pipeline.bp_wordcloud import generate_wordcloud_svg
        wc_svg = generate_wordcloud_svg(
            topics=topics,
            brand=brand.strip(),
            sentiment_hint=s["dominant"],
        )
        if wc_svg:
            st.markdown('<hr class="div">', unsafe_allow_html=True)
            st.markdown('<div class="sec-head">Conversation Word Map <span style="color:var(--muted2);font-weight:400">sized by volume · coloured by sentiment signal</span></div>', unsafe_allow_html=True)
            st.markdown(wc_svg, unsafe_allow_html=True)
            st.markdown(
                '<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.58rem;'
                'color:#505078;margin-top:0.5rem;letter-spacing:0.08em;">'
                '<span style="color:#ff3d57">■</span> Negative signal &nbsp;&nbsp;'
                '<span style="color:#00e87a">■</span> Positive signal &nbsp;&nbsp;'
                '<span style="color:#c8ff00">■</span> High volume neutral'
                '</div>',
                unsafe_allow_html=True,
            )
    except Exception:
        pass

    st.markdown('<hr class="div">', unsafe_allow_html=True)

    # Issues + Recs
    col_i, col_r = st.columns(2)
    with col_i:
        st.markdown('<div class="sec-head">Key Issues</div>', unsafe_allow_html=True)
        for issue in data.get("key_issues", []):
            u = issue.get("urgency", "Medium")
            st.markdown(f"""
            <div class="issue">
                <span class="issue-badge {_badge_class(u)}">{u.upper()}</span>
                <div class="issue-title">{issue.get('issue','')}</div>
                <div class="issue-detail">{issue.get('detail','')}</div>
            </div>""", unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="sec-head">Recommendations</div>', unsafe_allow_html=True)
        for rec in data.get("recommendations", []):
            st.markdown(f"""
            <div class="rec">
                <div class="rec-action">{rec.get('action','')}</div>
                <div class="rec-why">{rec.get('rationale','')}</div>
                <div class="rec-time">{rec.get('timeline','').upper()}</div>
            </div>""", unsafe_allow_html=True)

    # Bright + Competitor
    bright = data.get("bright_spots", [])
    comp = data.get("competitor_watch", "")
    if bright or (comp and "no competitor" not in comp.lower()):
        st.markdown('<hr class="div">', unsafe_allow_html=True)
        col_b, col_c = st.columns(2)
        with col_b:
            if bright:
                st.markdown('<div class="sec-head">Bright Spots</div>', unsafe_allow_html=True)
                for spot in bright:
                    st.markdown(f'<div class="bright-item"><b>{spot.get("point","")}</b> — {spot.get("detail","")}</div>', unsafe_allow_html=True)
        with col_c:
            if comp and "no competitor" not in comp.lower():
                st.markdown('<div class="sec-head">Competitor Watch</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="comp-box">{comp}</div>', unsafe_allow_html=True)

    # Raw data
    st.markdown('<hr class="div">', unsafe_allow_html=True)
    with st.expander("Raw mentions data"):
        cached_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", f"{brand.strip().lower().replace(' ','_')}.csv")
        if os.path.exists(cached_path):
            df_raw = pd.read_csv(cached_path)
            cols = [c for c in ["date","source","sentiment","text"] if c in df_raw.columns]
            st.dataframe(df_raw[cols].head(50), use_container_width=True)
        else:
            st.markdown('<div style="color:var(--muted2);font-family:var(--mono);font-size:0.7rem;">No cached data found.</div>', unsafe_allow_html=True)

    _footer()


def _footer():
    st.markdown("""
    <div class="footer">
        <div class="footer-l">BrandPulse AI · BERTopic · DistilBERT · Llama 3.1 · NewsAPI · HackerNews · Google Trends</div>
        <div class="footer-r">github.com/mohit-luthra/brandpulse-ai</div>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()