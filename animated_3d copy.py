"""
Qatar GCC Live Monte Carlo Animation
=====================================
Pulls real QNBK price from Yahoo Finance.
Paths grow continuously on screen like a live simulation.

Install:  pip install dash dash-bootstrap-components plotly numpy scipy yfinance
Run:      python animated_3d.py
Open:     http://127.0.0.1:8050
"""

import numpy as np
from scipy.stats import norm
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import yfinance as yf
from datetime import datetime
import threading
import time

# ─────────────────────────────────────────────
#  LIVE PRICE FETCHER
# ─────────────────────────────────────────────
TICKERS = {
    "QNBK": {"yahoo": "QNBK.QA", "name": "Qatar National Bank",        "K_offset": 0.50},
    "QEWS": {"yahoo": "QEWS.QA", "name": "Qatar Electricity & Water",  "K_offset": 0.70},
    "ORDS": {"yahoo": "ORDS.QA", "name": "Ooredoo",                    "K_offset": 0.40},
    "CBQK": {"yahoo": "CBQK.QA", "name": "Commercial Bank Qatar",      "K_offset": 0.25},
}

FALLBACK = {
    "QNBK": 18.50,
    "QEWS": 22.30,
    "ORDS":  8.10,
    "CBQK":  6.45,
}

price_cache = {}
sigma_cache = {}

def fetch_live(ticker):
    """Fetch latest price and historical volatility from Yahoo Finance."""
    try:
        info = yf.Ticker(TICKERS[ticker]["yahoo"])
        hist = info.history(period="6mo", interval="1d")
        if hist.empty:
            raise ValueError("No data")
        price = float(hist["Close"].iloc[-1])
        returns = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
        sigma = float(returns.std() * np.sqrt(252))
        price_cache[ticker] = price
        sigma_cache[ticker] = max(sigma, 0.05)
        return price, sigma
    except Exception:
        price_cache[ticker] = FALLBACK[ticker]
        sigma_cache[ticker] = 0.25
        return FALLBACK[ticker], 0.25

def refresh_prices_background():
    """Keep prices fresh every 60 seconds in background."""
    while True:
        for t in TICKERS:
            fetch_live(t)
        time.sleep(60)

# Pre-fetch on startup
print("Fetching live Qatar market prices...")
for t in TICKERS:
    p, s = fetch_live(t)
    print(f"  {t}: QAR {p:.2f}  σ={s:.1%}")

threading.Thread(target=refresh_prices_background, daemon=True).start()

# ─────────────────────────────────────────────
#  SIMULATION ENGINE  (vectorised)
# ─────────────────────────────────────────────
def simulate(S0, K, T, r, sigma, n_paths=300, n_steps=120):
    rng = np.random.default_rng()          # fresh seed = different each run
    dt  = T / n_steps
    Z   = rng.standard_normal((n_paths, n_steps))
    log_returns = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths   = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_returns, axis=1)], axis=1
    )
    paths    = S0 * np.exp(log_paths)
    terminal = paths[:, -1]
    payoffs  = np.maximum(terminal - K, 0)
    mc_price = np.exp(-r * T) * payoffs.mean()
    itm_prob = (terminal > K).mean()
    bs_price = black_scholes(S0, K, T, r, sigma)
    return paths, terminal, payoffs, mc_price, itm_prob, bs_price

def black_scholes(S0, K, T, r, sigma):
    if T <= 0:
        return max(S0 - K, 0)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

# ─────────────────────────────────────────────
#  ANIMATED 3D FIGURE BUILDER
#  frame=0..n_steps draws paths growing left→right
# ─────────────────────────────────────────────
def make_animated_figure(paths, payoffs, K, T, S0):
    n_paths, n_steps_plus1 = paths.shape
    n_steps = n_steps_plus1 - 1
    t_full  = np.linspace(0, T, n_steps_plus1)

    max_pay  = payoffs.max() + 1e-10
    n_show   = min(n_paths, 80)

    def clr(pay):
        t = pay / max_pay
        return f"rgb({int(30+t*200)},{int(80+t*140)},{int(220-t*80)})"

    # ── Build frames (every 3 steps for speed) ──────────────────────────
    frames = []
    frame_steps = list(range(3, n_steps_plus1, 3)) + [n_steps]

    for fs in frame_steps:
        t_slice = t_full[:fs]
        traces  = []

        # Paths
        for i in range(n_show):
            itm = payoffs[i] > 0
            traces.append(go.Scatter3d(
                x=t_slice,
                y=[i] * fs,
                z=paths[i, :fs],
                mode="lines",
                line=dict(width=2 if itm else 1, color=clr(payoffs[i])),
                opacity=0.80 if itm else 0.30,
                showlegend=False,
                hoverinfo="skip",
            ))

        # Strike plane (always full width)
        traces.append(go.Surface(
            x=[[0, T], [0, T]],
            y=[[0, 0], [n_show, n_show]],
            z=[[K, K], [K, K]],
            colorscale=[[0, "rgba(248,81,73,0.15)"], [1, "rgba(248,81,73,0.15)"]],
            showscale=False, showlegend=False, hoverinfo="skip",
        ))

        # Mean path up to current step
        mean_z = paths[:, :fs].mean(axis=0)
        traces.append(go.Scatter3d(
            x=t_slice, y=[n_show // 2] * fs, z=mean_z,
            mode="lines",
            line=dict(width=5, color="#ffd700"),
            name="Mean", showlegend=False, hoverinfo="skip",
        ))

        frames.append(go.Frame(data=traces, name=str(fs)))

    # ── Initial (frame 0 — just the starting point) ──────────────────────
    init_traces = []
    for i in range(n_show):
        init_traces.append(go.Scatter3d(
            x=[0], y=[i], z=[S0],
            mode="lines",
            line=dict(width=1, color=clr(payoffs[i])),
            opacity=0.4,
            showlegend=False, hoverinfo="skip",
        ))
    init_traces.append(go.Surface(
        x=[[0, T], [0, T]], y=[[0, 0], [n_show, n_show]],
        z=[[K, K], [K, K]],
        colorscale=[[0, "rgba(248,81,73,0.15)"], [1, "rgba(248,81,73,0.15)"]],
        showscale=False, showlegend=False, hoverinfo="skip",
    ))
    init_traces.append(go.Scatter3d(
        x=[0], y=[n_show // 2], z=[S0],
        mode="lines", line=dict(width=4, color="#ffd700"),
        showlegend=False, hoverinfo="skip",
    ))

    fig = go.Figure(data=init_traces, frames=frames)

    fig.update_layout(
        paper_bgcolor="#0d1117",
        scene=dict(
            bgcolor="#0d1117",
            xaxis=dict(title="Time (years)", color="#8b949e",
                       gridcolor="#30363d", showbackground=False,
                       range=[0, T]),
            yaxis=dict(title="Path", color="#8b949e",
                       gridcolor="#30363d", showbackground=False),
            zaxis=dict(title="Price (QAR)", color="#8b949e",
                       gridcolor="#30363d", showbackground=False),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
        ),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            y=0.02, x=0.5, xanchor="center",
            buttons=[
                dict(label="▶  Play",
                     method="animate",
                     args=[None, dict(
                         frame=dict(duration=60, redraw=True),
                         fromcurrent=True,
                         mode="immediate",
                         transition=dict(duration=0),
                     )]),
                dict(label="⏸  Pause",
                     method="animate",
                     args=[[None], dict(
                         frame=dict(duration=0, redraw=False),
                         mode="immediate",
                     )]),
            ],
            font=dict(color="#e6edf3"),
            bgcolor="#161b22",
            bordercolor="#30363d",
        )],
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="Progress: ", font=dict(color="#8b949e")),
            pad=dict(t=10, b=5),
            steps=[dict(
                method="animate",
                args=[[str(fs)], dict(
                    mode="immediate",
                    frame=dict(duration=60, redraw=True),
                    transition=dict(duration=0),
                )],
                label=f"{int(fs/n_steps*100)}%",
            ) for fs in frame_steps],
            bgcolor="#161b22",
            bordercolor="#30363d",
            font=dict(color="#8b949e"),
        )],
        margin=dict(l=0, r=0, t=10, b=60),
        height=500,
        font=dict(color="#e6edf3"),
    )
    return fig

# ─────────────────────────────────────────────
#  SUPPORTING CHARTS
# ─────────────────────────────────────────────
BG    = "#0d1117"
CARD  = "#161b22"
BORD  = "#30363d"
BLUE  = "#58a6ff"
GREEN = "#3fb950"
RED   = "#f85149"
MUTED = "#8b949e"
TEXT  = "#e6edf3"

def make_hist(terminal, K):
    itm = terminal[terminal >= K]
    otm = terminal[terminal <  K]
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=otm, nbinsx=35, name="OTM",
        marker_color="rgba(139,148,158,0.5)", marker_line_width=0))
    fig.add_trace(go.Histogram(x=itm, nbinsx=35, name="ITM",
        marker_color="rgba(88,166,255,0.65)", marker_line_width=0))
    fig.add_vline(x=K, line_color=RED, line_dash="dash", line_width=1.5,
                  annotation_text=f"K={K:.2f}", annotation_font_color=RED)
    mu  = np.log(terminal).mean()
    sig = np.log(terminal).std()
    xs  = np.linspace(terminal.min(), terminal.max(), 200)
    pdf = np.exp(-0.5*((np.log(xs)-mu)/sig)**2) / (xs*sig*np.sqrt(2*np.pi))
    scale = len(terminal)*(terminal.max()-terminal.min())/35
    fig.add_trace(go.Scatter(x=xs, y=pdf*scale, mode="lines",
        line=dict(color="#ffd700", width=2, dash="dot"), name="Log-normal"))
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=CARD, barmode="overlay",
        xaxis=dict(title="Terminal price (QAR)", color=MUTED, gridcolor=BORD),
        yaxis=dict(title="Count", color=MUTED, gridcolor=BORD),
        legend=dict(font=dict(color=TEXT, size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10,r=10,t=10,b=10), height=220, font=dict(color=TEXT))
    return fig

def make_conv(payoffs, r, T, bs):
    ns, ps = [], []
    for n in range(50, len(payoffs)+1, 50):
        ns.append(n)
        ps.append(np.exp(-r*T)*payoffs[:n].mean())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=ps, mode="lines+markers",
        line=dict(color=BLUE, width=2), marker=dict(size=3), name="MC"))
    fig.add_hline(y=bs, line_color=GREEN, line_dash="dash", line_width=1.5,
                  annotation_text=f"BS={bs:.4f}", annotation_font_color=GREEN,
                  annotation_position="bottom right")
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=CARD,
        xaxis=dict(title="Paths", color=MUTED, gridcolor=BORD),
        yaxis=dict(title="Call price (QAR)", color=MUTED, gridcolor=BORD),
        legend=dict(font=dict(color=TEXT, size=10), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10,r=10,t=10,b=10), height=220, font=dict(color=TEXT))
    return fig

def make_heat(paths, T):
    subset = paths[:60, :]
    t_ax   = np.linspace(0, T, paths.shape[1])
    fig = go.Figure(go.Heatmap(
        z=subset, x=t_ax, y=list(range(60)),
        colorscale="Plasma", showscale=True,
        colorbar=dict(title="QAR", tickfont=dict(color=MUTED),
                      titlefont=dict(color=MUTED), thickness=8),
        hovertemplate="t=%{x:.2f}y  path=%{y}  QAR %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(paper_bgcolor=BG, plot_bgcolor=CARD,
        xaxis=dict(title="Time (years)", color=MUTED, gridcolor=BORD),
        yaxis=dict(title="Path", color=MUTED, gridcolor=BORD),
        margin=dict(l=10,r=10,t=10,b=10), height=220, font=dict(color=TEXT))
    return fig

def stat_card(label, value, color=TEXT):
    return dbc.Col(html.Div([
        html.P(label, style={"color": MUTED, "fontSize": "11px",
                             "marginBottom": "2px", "letterSpacing": "0.06em",
                             "textTransform": "uppercase"}),
        html.P(value, style={"color": color, "fontSize": "20px",
                             "fontWeight": "600", "margin": 0,
                             "fontFamily": "monospace"}),
    ], style={"background": CARD, "border": f"1px solid {BORD}",
              "borderRadius": "8px", "padding": "12px 16px"}),
    xs=6, md=3)

# ─────────────────────────────────────────────
#  LAYOUT
# ─────────────────────────────────────────────
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY],
                title="Qatar Live MC")
SL = {"color": MUTED, "fontSize": "12px", "fontFamily": "monospace"}

app.layout = dbc.Container(fluid=True, style={"background": BG,
                           "minHeight": "100vh", "padding": "20px"}, children=[

    # Header
    dbc.Row(dbc.Col(html.Div([
        html.Span("🇶🇦 ", style={"fontSize": "26px"}),
        html.Span("Qatar Live Monte Carlo",
                  style={"color": TEXT, "fontSize": "22px", "fontWeight": "700",
                         "fontFamily": "monospace"}),
        html.Span(id="subtitle",
                  style={"color": MUTED, "fontSize": "13px", "marginLeft": "12px"}),
        html.Span(id="live-badge",
                  style={"color": GREEN, "fontSize": "11px", "marginLeft": "16px",
                         "fontFamily": "monospace"}),
    ], style={"borderBottom": f"1px solid {BORD}", "paddingBottom": "12px",
              "marginBottom": "16px"}))),

    # Stock buttons + refresh
    dbc.Row([
        dbc.Col(dbc.ButtonGroup([
            dbc.Button(t, id=f"btn-{t}", n_clicks=0, size="sm",
                       color="secondary", outline=True,
                       style={"fontFamily": "monospace", "fontSize": "12px"})
            for t in TICKERS
        ]), width="auto"),
        dbc.Col(dbc.Button("⟳ Refresh prices", id="btn-refresh", n_clicks=0,
                           size="sm", color="success", outline=True,
                           style={"fontFamily": "monospace", "fontSize": "12px"}),
                width="auto"),
        dbc.Col(dbc.Button("▶ New simulation", id="btn-sim", n_clicks=0,
                           size="sm", color="primary", outline=True,
                           style={"fontFamily": "monospace", "fontSize": "12px"}),
                width="auto"),
    ], className="mb-3 g-2"),

    # Controls
    dbc.Card(style={"background": CARD, "border": f"1px solid {BORD}",
                    "marginBottom": "14px"}, children=dbc.CardBody(dbc.Row([
        dbc.Col([html.Label("S₀ — spot (QAR)", style=SL),
                 dcc.Slider(5, 40, 0.5, value=18.5, id="sl-s0", marks=None,
                            tooltip={"always_visible": True, "placement": "bottom"})], md=2),
        dbc.Col([html.Label("K — strike (QAR)", style=SL),
                 dcc.Slider(5, 40, 0.5, value=19.0, id="sl-k", marks=None,
                            tooltip={"always_visible": True, "placement": "bottom"})], md=2),
        dbc.Col([html.Label("σ — volatility", style=SL),
                 dcc.Slider(0.05, 0.80, 0.01, value=0.25, id="sl-sigma", marks=None,
                            tooltip={"always_visible": True, "placement": "bottom"})], md=2),
        dbc.Col([html.Label("T — maturity (months)", style=SL),
                 dcc.Slider(1, 24, 1, value=6, id="sl-T", marks=None,
                            tooltip={"always_visible": True, "placement": "bottom"})], md=2),
        dbc.Col([html.Label("r — risk-free rate", style=SL),
                 dcc.Slider(0.00, 0.12, 0.001, value=0.025, id="sl-r", marks=None,
                            tooltip={"always_visible": True, "placement": "bottom"})], md=2),
        dbc.Col([html.Label("N — paths", style=SL),
                 dcc.Slider(100, 600, 50, value=300, id="sl-n", marks=None,
                            tooltip={"always_visible": True, "placement": "bottom"})], md=2),
    ]))),

    # Stat cards
    dbc.Row(id="stat-cards", className="mb-3 g-2"),

    # 3D animated plot
    dbc.Card(style={"background": CARD, "border": f"1px solid {BORD}",
                    "marginBottom": "14px"}, children=dbc.CardBody([
        html.P("LIVE 3D GBM PATH ANIMATION — press ▶ Play to animate",
               style={"color": MUTED, "fontSize": "11px", "marginBottom": "6px",
                      "letterSpacing": "0.07em"}),
        dcc.Graph(id="graph-3d",
                  config={"displayModeBar": True, "scrollZoom": True,
                          "toImageButtonOptions": {"format": "png", "scale": 2}}),
    ])),

    # Bottom charts
    dbc.Row([
        dbc.Col(dbc.Card(style={"background": CARD, "border": f"1px solid {BORD}"}, children=dbc.CardBody([
            html.P("TERMINAL PRICE DISTRIBUTION",
                   style={"color": MUTED, "fontSize": "10px", "letterSpacing": "0.07em"}),
            dcc.Graph(id="graph-hist", config={"displayModeBar": False}),
        ])), md=4),
        dbc.Col(dbc.Card(style={"background": CARD, "border": f"1px solid {BORD}"}, children=dbc.CardBody([
            html.P("MC CONVERGENCE vs BLACK-SCHOLES",
                   style={"color": MUTED, "fontSize": "10px", "letterSpacing": "0.07em"}),
            dcc.Graph(id="graph-conv", config={"displayModeBar": False}),
        ])), md=4),
        dbc.Col(dbc.Card(style={"background": CARD, "border": f"1px solid {BORD}"}, children=dbc.CardBody([
            html.P("PATH PRICE HEATMAP",
                   style={"color": MUTED, "fontSize": "10px", "letterSpacing": "0.07em"}),
            dcc.Graph(id="graph-heat", config={"displayModeBar": False}),
        ])), md=4),
    ], className="g-2"),

    # Auto-refresh ticker every 60s
    dcc.Interval(id="interval", interval=60_000, n_intervals=0),
    dcc.Store(id="current-ticker", data="QNBK"),
])

# ─────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────

# Stock preset buttons → update sliders with live prices
@app.callback(
    Output("sl-s0",           "value"),
    Output("sl-k",            "value"),
    Output("sl-sigma",        "value"),
    Output("subtitle",        "children"),
    Output("current-ticker",  "data"),
    [Input(f"btn-{t}", "n_clicks") for t in TICKERS],
    prevent_initial_call=True,
)
def apply_preset(*_):
    ctx = dash.callback_context
    if not ctx.triggered:
        raise dash.exceptions.PreventUpdate
    ticker = ctx.triggered[0]["prop_id"].split(".")[0].replace("btn-", "")
    S0    = price_cache.get(ticker, FALLBACK[ticker])
    sigma = sigma_cache.get(ticker, 0.25)
    K     = round(S0 + TICKERS[ticker]["K_offset"], 2)
    label = f"· {TICKERS[ticker]['name']} ({ticker})"
    return S0, K, sigma, label, ticker

# Refresh prices manually
@app.callback(
    Output("live-badge", "children"),
    Input("btn-refresh", "n_clicks"),
    State("current-ticker", "data"),
    prevent_initial_call=True,
)
def refresh(_,  ticker):
    p, s = fetch_live(ticker or "QNBK")
    t = datetime.now().strftime("%H:%M:%S")
    return f"● LIVE  QAR {p:.2f}  σ={s:.1%}  {t}"

# Main simulation callback
@app.callback(
    Output("graph-3d",    "figure"),
    Output("graph-hist",  "figure"),
    Output("graph-conv",  "figure"),
    Output("graph-heat",  "figure"),
    Output("stat-cards",  "children"),
    Output("live-badge",  "children", allow_duplicate=True),
    Input("sl-s0",    "value"),
    Input("sl-k",     "value"),
    Input("sl-sigma", "value"),
    Input("sl-T",     "value"),
    Input("sl-r",     "value"),
    Input("sl-n",     "value"),
    Input("btn-sim",  "n_clicks"),
    Input("interval", "n_intervals"),
    State("current-ticker", "data"),
    prevent_initial_call="initial_call",
)
def update_all(S0, K, sigma, T_months, r, n_paths, _sim, _iv, ticker):
    T = T_months / 12

    paths, terminal, payoffs, mc_price, itm_prob, bs_price = simulate(
        S0, K, T, r, sigma, n_paths=int(n_paths)
    )
    delta = (mc_price - bs_price) / bs_price * 100 if bs_price > 0 else 0

    cards = [
        stat_card("Live Spot Price",     f"QAR {S0:.2f}",       BLUE),
        stat_card("MC Call Price",       f"QAR {mc_price:.4f}", BLUE),
        stat_card("Black-Scholes",       f"QAR {bs_price:.4f}", GREEN),
        stat_card("Prob. ITM",           f"{itm_prob*100:.1f}%",
                  GREEN if itm_prob > 0.5 else RED),
    ]

    live_label = (f"● {ticker or 'QNBK'}  "
                  f"QAR {S0:.2f}  σ={sigma:.1%}  "
                  f"{datetime.now().strftime('%H:%M:%S')}")

    return (
        make_animated_figure(paths, payoffs, K, T, S0),
        make_hist(terminal, K),
        make_conv(payoffs, r, T, bs_price),
        make_heat(paths, T),
        cards,
        live_label,
    )


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Qatar Live Monte Carlo Dashboard")
    print("  Open in browser →  http://127.0.0.1:8050")
    print("  Press ▶ Play in the 3D chart to animate paths")
    print("=" * 55 + "\n")
    app.run(debug=False, port=8050)
