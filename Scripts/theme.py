"""
theme.py
========
Command-center visual theme shared by every tab.

apply_plotly_theme() restyles the built-in "plotly_dark" template (which most
charts in the app request explicitly) and makes it the default, so every
Plotly chart picks up the same palette, fonts, grid and hover style without
per-chart changes. Colours match Scripts/styles.css (:root --cc-* tokens).
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

BG = "#070b14"
PANEL = "#0d1424"
PANEL_2 = "#111a2e"
BORDER = "rgba(56,189,248,0.14)"
ACCENT = "#22d3ee"
GOOD = "#34d399"
WARN = "#fbbf24"
BAD = "#f87171"
PURPLE = "#c084fc"
BLUE = "#60a5fa"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
GRID = "rgba(148,163,184,0.12)"
COLORWAY = [ACCENT, GOOD, WARN, PURPLE, BLUE, BAD, "#f472b6", "#a3e635", "#fb923c", "#2dd4bf"]
SEQ = [[0, "#0b1220"], [0.35, "#0e4a5c"], [0.7, "#14b8a6"], [1, "#facc15"]]
DIVERGING = [[0, BAD], [0.5, "#1e293b"], [1, GOOD]]

_applied = False


def apply_plotly_theme() -> None:
    global _applied
    if _applied:
        return
    base = pio.templates["plotly_dark"]
    lay = base.layout
    lay.paper_bgcolor = "rgba(0,0,0,0)"
    lay.plot_bgcolor = "rgba(0,0,0,0)"
    lay.font = dict(family="Inter, sans-serif", color="#cbd5e1", size=12)
    lay.title = dict(font=dict(family="Inter, sans-serif", size=14, color=TEXT))
    lay.colorway = COLORWAY
    lay.colorscale = dict(sequential=SEQ, sequentialminus=SEQ, diverging=DIVERGING)
    lay.hoverlabel = dict(bgcolor=PANEL_2, bordercolor=ACCENT, font=dict(family="JetBrains Mono, monospace", color=TEXT, size=12))
    lay.legend = dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#cbd5e1"))
    for ax in ("xaxis", "yaxis"):
        a = getattr(lay, ax)
        a.gridcolor = GRID
        a.zerolinecolor = "rgba(148,163,184,0.25)"
        a.linecolor = "rgba(148,163,184,0.25)"
        a.tickfont = dict(color=MUTED)
        a.title = dict(font=dict(color=MUTED))
    lay.polar = dict(bgcolor="rgba(0,0,0,0)",
                     radialaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
                     angularaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color="#cbd5e1")))
    pio.templates["plotly_dark"] = base
    pio.templates.default = "plotly_dark"
    _applied = True
