"""
blind.py - disguise player names across the whole app during a blind practice week
===================================================================================
While a practice week is being researched (Week > Practice > "Research this week in the app"), every
player name the app draws is swapped for that practice run's fake name, and headshots are hidden. The
swap happens where things are drawn, not in the data: Streamlit's output functions (tables, text, charts,
metrics, pickers' labels, tabs, expanders) are wrapped once per process, and the wrappers do nothing unless
the session has an active name map, so the rest of the app is untouched.

Names are matched in the two forms the data uses ("Scheffler, Scottie" and "Scottie Scheffler"), each
replaced in the same form ("Fenwick, Owen" / "Owen Fenwick"). Headshot image URLs are replaced with a blank.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

STATE = "_blind"                  # session_state key holding the active Blinder
BLANK = "data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw=="
IMG_RE = re.compile(r"https?://[^\s\"'()<>]*(?:cloudinary|headshot|pgatour|pga-tour|espncdn|datagolf)[^\s\"'()<>]*", re.I)


def _flip(name: str) -> str | None:
    """"Last, First" -> "First Last"."""
    if "," in name:
        last, first = [x.strip() for x in name.split(",", 1)]
        if first and last:
            return f"{first} {last}"
    return None


class Blinder:
    def __init__(self, real: dict, fake: dict):
        """real: {dg_id: "Last, First" or a set of spellings}, fake: {dg_id: "First Last"}."""
        sub = {}
        for d, rs in real.items():
            f = fake.get(d)
            if not f:
                continue
            fl, *rest = f.split(" ", 1)
            f_lf = f"{rest[0]}, {fl}" if rest else f
            for r in ([rs] if isinstance(rs, str) else list(rs)):
                if not isinstance(r, str) or not r.strip():
                    continue
                r = r.strip()
                if "," in r:
                    sub.setdefault(r, f_lf)
                    if _flip(r):
                        sub.setdefault(_flip(r), f)
                else:
                    sub.setdefault(r, f)
        self.map = sub
        keys = sorted(sub, key=len, reverse=True)
        self.re = re.compile(r"(?<![\w])(" + "|".join(re.escape(k) for k in keys) + r")(?![\w])") if keys else None

    # ── values ──
    def text(self, s):
        if not isinstance(s, str) or not s:
            return s
        if self.re is not None:
            s = self.re.sub(lambda m: self.map[m.group(0)], s)
        return IMG_RE.sub(BLANK, s)

    def df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in out.columns:
            if out[c].dtype == object or str(out[c].dtype) in ("string", "category"):
                u = pd.Series(out[c].astype(object).unique())
                m = dict(zip(u, u.map(self.any)))
                out[c] = out[c].astype(object).map(lambda v: m.get(v, v) if not isinstance(v, (list, dict, np.ndarray)) else self.any(v))
        if out.index.dtype == object:
            out.index = out.index.map(self.any)
        out.columns = [self.any(c) if isinstance(c, str) else c for c in out.columns]
        return out

    def any(self, x):
        if isinstance(x, str):
            return self.text(x)
        if isinstance(x, pd.DataFrame):
            return self.df(x)
        if isinstance(x, pd.Series):
            return self.df(x.to_frame()).iloc[:, 0].rename(self.any(x.name) if isinstance(x.name, str) else x.name)
        if isinstance(x, dict):
            return {k: self.any(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(self.any(v) for v in x)
        if isinstance(x, np.ndarray) and x.dtype == object:
            return np.array([self.any(v) for v in x], dtype=object)
        return x

    def styler(self, s):
        s.data = self.df(s.data)
        return s

    def fig(self, fig):
        try:
            import plotly.graph_objects as go
            d = fig.to_dict()
            lay = d.get("layout", {})
            if lay.get("images"):
                lay["images"] = []
            return go.Figure(self.any(d))
        except Exception:
            return fig


def active() -> Blinder | None:
    try:
        return st.session_state.get(STATE)
    except Exception:
        return None


# ── wrappers ─────────────────────────────────────────────────────────────────
_TEXT_FIRST = ["markdown", "caption", "info", "warning", "success", "error", "subheader", "header", "title", "text",
               "code", "html", "toast", "expander", "status"]
_LABEL_ONLY = ["button", "download_button", "checkbox", "toggle", "text_input", "number_input", "slider",
               "file_uploader", "date_input", "text_area", "form_submit_button"]
_PICKERS = ["selectbox", "multiselect", "radio", "segmented_control", "pills", "select_slider"]


def _wrap_text(fn):
    def w(self, body=None, *a, **k):
        b = active()
        if b is not None:
            body = b.text(body) if isinstance(body, str) else body
            for key in ("help", "label"):
                if isinstance(k.get(key), str):
                    k[key] = b.text(k[key])
        return fn(self, body, *a, **k) if body is not None else fn(self, *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_label(fn):
    def w(self, label=None, *a, **k):
        b = active()
        if b is not None and isinstance(label, str):
            label = b.text(label)
        return fn(self, label, *a, **k) if label is not None else fn(self, *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_picker(fn):
    def w(self, label=None, options=None, *a, **k):
        b = active()
        if b is not None:
            label = b.text(label) if isinstance(label, str) else label
            ff = k.get("format_func") or str
            k["format_func"] = lambda x, ff=ff, b=b: b.text(str(ff(x)))
        if options is None:
            return fn(self, label, *a, **k)
        return fn(self, label, options, *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_data(fn):
    def w(self, data=None, *a, **k):
        b = active()
        if b is not None and data is not None:
            if hasattr(data, "data") and hasattr(data, "set_properties"):   # pandas Styler
                data = b.styler(data)
            elif isinstance(data, (pd.DataFrame, pd.Series, list, dict)):
                data = b.any(data)
        return fn(self, data, *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_fig(fn):
    def w(self, figure_or_data=None, *a, **k):
        b = active()
        if b is not None and figure_or_data is not None:
            figure_or_data = b.fig(figure_or_data)
        return fn(self, figure_or_data, *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_metric(fn):
    def w(self, label, value=None, delta=None, *a, **k):
        b = active()
        if b is not None:
            label, value, delta = b.text(label), b.text(value) if isinstance(value, str) else value, \
                b.text(delta) if isinstance(delta, str) else delta
        return fn(self, label, value, delta, *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_tabs(fn):
    def w(self, tabs, *a, **k):
        b = active()
        if b is not None:
            tabs = [b.text(t) for t in tabs]
        return fn(self, tabs, *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_image(fn):
    def w(self, image, *a, **k):
        if active() is not None:
            image = BLANK
            k.pop("caption", None)
        return fn(self, image, *a, **k)
    w.__wrapped__ = fn
    return w


def _wrap_write(fn):
    def w(self, *args, **k):
        b = active()
        if b is not None:
            args = tuple(b.fig(x) if type(x).__name__ == "Figure" else b.any(x) for x in args)
        return fn(self, *args, **k)
    w.__wrapped__ = fn
    return w


def install():
    """Wrap Streamlit's output functions once per process (no-ops unless a name map is active)."""
    if getattr(DeltaGenerator, "_blind_installed", False):
        return
    groups = [(_TEXT_FIRST, _wrap_text), (_LABEL_ONLY, _wrap_label), (_PICKERS, _wrap_picker),
              (["dataframe", "table", "data_editor", "bar_chart", "line_chart", "area_chart", "json"], _wrap_data),
              (["plotly_chart"], _wrap_fig), (["metric"], _wrap_metric), (["tabs"], _wrap_tabs),
              (["image"], _wrap_image), (["write"], _wrap_write)]
    main = st.markdown.__self__   # st.markdown etc. are methods bound to the main container at import
    for names, wrap in groups:
        for n in names:
            fn = getattr(DeltaGenerator, n, None)
            if fn is not None:
                setattr(DeltaGenerator, n, wrap(fn))
                if hasattr(st, n):
                    setattr(st, n, getattr(main, n))
    try:   # st.html / components draw raw HTML
        import streamlit.components.v1 as comp
        _h = comp.html

        def html(body, *a, **k):
            b = active()
            return _h(b.text(body) if b is not None and isinstance(body, str) else body, *a, **k)
        comp.html = html
    except Exception:
        pass
    DeltaGenerator._blind_installed = True


def set_active(blinder: Blinder | None):
    if blinder is None:
        st.session_state.pop(STATE, None)
    else:
        st.session_state[STATE] = blinder
