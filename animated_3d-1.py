"""
Qatar GCC Monte Carlo Option Pricing Dashboard
============================================
Run:  python qatar_monte_carlo.py
Then open:  http://127.0.0.1:8050
"""

import numpy as np
from scipy.stats import norm
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc

# ─────────────────────────────────────────────
#  MARKET PRESETS  (GCC stocks)
# ─────────────────────────────────────────────
STOCKS = {
    "QNBK": {"name": "Qatar National Bank",        "S0": 18.50, "K": 19.00, "sigma": 0.25},
    "QEWS": {"name": "Qatar Electricity & Water",  "S0": 22.30, "K": 23.00, "sigma": 0.20},
    "ORDS": {"name": "Ooredoo",                    "S0":  8.10, "K":  8.50, "sigma": 0.30},
    "CBQK": {"name": "Commercial Bank Qatar",      "S0":  6.45, "K":  6.70, "sigma": 0.22},
}

# ─────────────────────────────────────────────
#  SIMULATION ENGINE  (fully vectorised – no Python loops)
# ─────────────────────────────────────────────
def simulate(S0, K, T, r, sigma, n_paths=1000, n_steps=100, seed=42):
    rng = np.random.default_rng(seed)
    dt  = T / n_steps
    Z   = rng.standard_normal((n_paths, n_steps))
    log_returns = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths   = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_returns, axis=1)], axis=1
    )
    paths    = S0 * np.exp(log_paths)                   # shape (n_paths, n_steps+1)
    terminal = paths[:, -1]
    payoffs  = np.maximum(terminal - K, 0)
    mc_price = np.exp(-r * T) * payoffs.mean()
    itm_prob = (terminal > K).mean()
    return paths, terminal, payoffs, mc_price, itm_prob


def black_scholes(S0, K, T, r, sigma):
    if T <= 0:
        return max(S0 - K, 0)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def convergence_series(payoffs, r, T, step=50):
    sizes, prices = [], []
    for n in range(step, len(payoffs) + 1, step):
        sizes.append(n)
        prices.append(np.exp(-r * T) * payoffs[:n].mean())
    return sizes, prices


# ─────────────────────────────────────────────
#  COLOUR HELPERS
# ─────────────────────────────────────────────
DARK_BG   = "#0d1117"
CARD_BG   = "#161b22"
BORDER    = "#30363d"
ACCENT    = "#58a6ff"
GREEN     = "#3fb950"
RED       = "#f85149"
MUTED     = "#8b949e"
TEXT      = "#e6edf3"
SUBTEXT   = "#c9d1d9"


def path_color(payoff, max_payoff):
    t = payoff / (max_payoff + 1e-10)
    r = int(30  + t * 180)
    g = int(100 + t * 100)
    b = int(220 - t * 80)
    return f"rgb({r},{g},{b})"


# ─────────────────────────────────────────────
#  3D PATHS FIGURE
# ─────────────────────────────────────────────
def make_3d_figure(paths, payoffs, K, T, n_display=80):
    max_pay = payoffs.max()
    t_axis  = np.linspace(0, T, paths.shape[1])

    fig = go.Figure()

    # --- GBM paths (skip every other for speed, still looks dense) ---
    step = max(1, paths.shape[0] // n_display)
    for i in range(0, min(paths.shape[0], n_display * step), step):
        clr = path_color(payoffs[i], max_pay)
        itm = payoffs[i] > 0
        fig.add_trace(go.Scatter3d(
            x=t_axis, y=[i] * len(t_axis), z=paths[i],
            mode="lines",
            line=dict(width=2 if itm else 1,
                      color=clr),
            opacity=0.75 if itm else 0.35,
            showlegend=False,
            hoverinfo="skip",
        ))

    # --- Strike plane ---
    y_range = [0, n_display]
    t_range = [0, T]
    fig.add_trace(go.Surface(
        x=[[0, T], [0, T]],
        y=[[0, 0], [n_display, n_display]],
        z=[[K, K], [K, K]],
        colorscale=[[0, "rgba(248,81,73,0.18)"], [1, "rgba(248,81,73,0.18)"]],
        showscale=False,
        name="Strike K",
        hoverinfo="skip",
    ))

    # --- Mean path ---
    mean_path = paths.mean(axis=0)
    fig.add_trace(go.Scatter3d(
        x=t_axis, y=[n_display // 2] * len(t_axis), z=mean_path,
        mode="lines",
        line=dict(width=5, color="#ffd700"),
        name="Mean path",
        opacity=1.0,
    ))

    fig.update_layout(
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        scene=dict(
            bgcolor=DARK_BG,
            xaxis=dict(title="Time (years)", color=MUTED, gridcolor=BORDER, showbackground=False),
            yaxis=dict(title="Path index",   color=MUTED, gridcolor=BORDER, showbackground=False),
            zaxis=dict(title="Price (QAR)",  color=MUTED, gridcolor=BORDER, showbackground=False),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(font=dict(color=TEXT), bgcolor="rgba(0,0,0,0)"),
        font=dict(color=TEXT),
        height=420,
    )
    return fig


# ─────────────────────────────────────────────
#  HISTOGRAM FIGURE
# ─────────────────────────────────────────────
def make_hist_figure(terminal, K):
    itm = terminal[terminal >= K]
    otm = terminal[terminal <  K]

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=otm, nbinsx=40, name="OTM",
        marker_color="rgba(139,148,158,0.55)",
        marker_line=dict(width=0),
    ))
    fig.add_trace(go.Histogram(
        x=itm, nbinsx=40, name="ITM",
        marker_color="rgba(88,166,255,0.70)",
        marker_line=dict(width=0),
    ))
    fig.add_vline(x=K, line_color=RED, line_dash="dash", line_width=1.5,
                  annotation_text=f"K = {K:.2f}", annotation_font_color=RED,
                  annotation_position="top right")

    # Log-normal fit
    mu_ln  = np.log(terminal).mean()
    sig_ln = np.log(terminal).std()
    xs = np.linspace(terminal.min(), terminal.max(), 200)
    pdf = (1 / (xs * sig_ln * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((np.log(xs) - mu_ln) / sig_ln) ** 2
    )
    scale = len(terminal) * (terminal.max() - terminal.min()) / 40
    fig.add_trace(go.Scatter(
        x=xs, y=pdf * scale, mode="lines",
        line=dict(color="#ffd700", width=2, dash="dot"),
        name="Log-normal fit",
    ))

    fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
        barmode="overlay",
        xaxis=dict(title="Terminal price (QAR)", color=MUTED, gridcolor=BORDER),
        yaxis=dict(title="Count", color=MUTED, gridcolor=BORDER),
        legend=dict(font=dict(color=SUBTEXT, size=11), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=240,
        font=dict(color=TEXT),
    )
    return fig


# ─────────────────────────────────────────────
#  CONVERGENCE FIGURE
# ─────────────────────────────────────────────
def make_conv_figure(payoffs, r, T, bs_price):
    sizes, prices = convergence_series(payoffs, r, T, step=50)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sizes, y=prices, mode="lines+markers",
        line=dict(color=ACCENT, width=2),
        marker=dict(size=4, color=ACCENT),
        name="MC estimate",
    ))
    fig.add_hline(y=bs_price, line_color=GREEN, line_dash="dash", line_width=1.5,
                  annotation_text=f"BS = {bs_price:.4f}",
                  annotation_font_color=GREEN,
                  annotation_position="bottom right")

    fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
        xaxis=dict(title="Paths simulated", color=MUTED, gridcolor=BORDER),
        yaxis=dict(title="Call price (QAR)", color=MUTED, gridcolor=BORDER),
        legend=dict(font=dict(color=SUBTEXT, size=11), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=10, b=10),
        height=240,
        font=dict(color=TEXT),
    )
    return fig


# ─────────────────────────────────────────────
#  HEATMAP FIGURE
# ─────────────────────────────────────────────
def make_heatmap_figure(paths, T, n_display=60):
    subset = paths[:n_display, :]
    t_axis = np.linspace(0, T, paths.shape[1])

    fig = go.Figure(go.Heatmap(
        z=subset,
        x=t_axis,
        y=list(range(n_display)),
        colorscale="Plasma",
        showscale=True,
        colorbar=dict(
            title="QAR",
            tickfont=dict(color=MUTED),
            titlefont=dict(color=MUTED),
            thickness=10,
        ),
        hovertemplate="Time: %{x:.2f}y<br>Path: %{y}<br>Price: QAR %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
        xaxis=dict(title="Time (years)", color=MUTED, gridcolor=BORDER),
        yaxis=dict(title="Path index",   color=MUTED, gridcolor=BORDER),
        margin=dict(l=10, r=10, t=10, b=10),
        height=240,
        font=dict(color=TEXT),
    )
    return fig


# ─────────────────────────────────────────────
#  STAT CARD HELPER
# ─────────────────────────────────────────────
def stat_card(label, value, color=TEXT):
    return dbc.Col(
        html.Div([
            html.P(label, style={"color": MUTED, "fontSize": "11px",
                                 "marginBottom": "2px", "letterSpacing": "0.05em"}),
            html.P(value, style={"color": color, "fontSize": "22px",
                                 "fontWeight": "600", "margin": 0,
                                 "fontFamily": "monospace"}),
        ], style={
            "background": CARD_BG,
            "border": f"1px solid {BORDER}",
            "borderRadius": "8px",
            "padding": "12px 16px",
        }),
        xs=6, md=3,
    )


# ─────────────────────────────────────────────
#  DASH APP LAYOUT
# ─────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Qatar MC Simulator",
)

slider_style = {"color": MUTED, "fontSize": "12px", "fontFamily": "monospace"}

LABEL = lambda txt: html.Label(txt, style=slider_style)

app.layout = dbc.Container(fluid=True, style={"background": DARK_BG, "minHeight": "100vh",
                                               "padding": "24px"}, children=[

    # ── Header ──────────────────────────────────────────────────────────────
    dbc.Row(dbc.Col(html.Div([
        html.Span("🇶🇦", style={"fontSize": "28px", "marginRight": "10px"}),
        html.Span("GCC Monte Carlo Option Pricing",
                  style={"color": TEXT, "fontSize": "24px", "fontWeight": "700",
                         "fontFamily": "monospace"}),
        html.Span(" · Qatar National Bank (QNBK)",
                  id="subtitle",
                  style={"color": MUTED, "fontSize": "14px", "marginLeft": "10px"}),
    ], style={"borderBottom": f"1px solid {BORDER}", "paddingBottom": "14px",
              "marginBottom": "20px"}))),

    # ── Stock preset buttons ─────────────────────────────────────────────────
    dbc.Row([
        dbc.Col(
            dbc.ButtonGroup([
                dbc.Button(ticker, id=f"btn-{ticker}", n_clicks=0, size="sm",
                           color="secondary", outline=True,
                           style={"fontFamily": "monospace", "fontSize": "12px"})
                for ticker in STOCKS
            ]),
            width="auto"
        ),
        dbc.Col(html.Div(id="run-status",
                         style={"color": GREEN, "fontSize": "12px",
                                "fontFamily": "monospace", "paddingTop": "5px"}),
                width="auto"),
    ], className="mb-3"),

    # ── Controls ─────────────────────────────────────────────────────────────
    dbc.Card(style={"background": CARD_BG, "border": f"1px solid {BORDER}",
                    "marginBottom": "16px"}, children=dbc.CardBody(
        dbc.Row([
            dbc.Col([
                LABEL("S₀  Spot price (QAR)"),
                dcc.Slider(10, 30, 0.5, value=18.5, id="sl-s0",
                           marks=None, tooltip={"always_visible": True, "placement": "bottom"}),
            ], md=2),
            dbc.Col([
                LABEL("K  Strike price (QAR)"),
                dcc.Slider(10, 30, 0.5, value=19.0, id="sl-k",
                           marks=None, tooltip={"always_visible": True, "placement": "bottom"}),
            ], md=2),
            dbc.Col([
                LABEL("σ  Volatility"),
                dcc.Slider(0.05, 0.80, 0.01, value=0.25, id="sl-sigma",
                           marks=None, tooltip={"always_visible": True, "placement": "bottom"}),
            ], md=2),
            dbc.Col([
                LABEL("T  Maturity (months)"),
                dcc.Slider(1, 24, 1, value=6, id="sl-T",
                           marks=None, tooltip={"always_visible": True, "placement": "bottom"}),
            ], md=2),
            dbc.Col([
                LABEL("r  Risk-free rate"),
                dcc.Slider(0.00, 0.12, 0.001, value=0.025, id="sl-r",
                           marks=None, tooltip={"always_visible": True, "placement": "bottom"}),
            ], md=2),
            dbc.Col([
                LABEL("N  Paths"),
                dcc.Slider(200, 5000, 200, value=1000, id="sl-n",
                           marks=None, tooltip={"always_visible": True, "placement": "bottom"}),
            ], md=2),
        ])
    )),

    # ── Stat cards ───────────────────────────────────────────────────────────
    dbc.Row(id="stat-cards", className="mb-3 g-2"),

    # ── 3D plot ──────────────────────────────────────────────────────────────
    dbc.Card(style={"background": CARD_BG, "border": f"1px solid {BORDER}",
                    "marginBottom": "16px"}, children=dbc.CardBody([
        html.P("3D Geometric Brownian Motion paths",
               style={"color": MUTED, "fontSize": "11px", "marginBottom": "6px",
                      "letterSpacing": "0.07em", "textTransform": "uppercase"}),
        dcc.Graph(id="graph-3d", config={"displayModeBar": True, "scrollZoom": True}),
    ])),

    # ── Bottom row: hist | convergence | heatmap ─────────────────────────────
    dbc.Row([
        dbc.Col(dbc.Card(style={"background": CARD_BG, "border": f"1px solid {BORDER}"}, children=dbc.CardBody([
            html.P("Terminal price distribution",
                   style={"color": MUTED, "fontSize": "11px", "marginBottom": "4px",
                          "textTransform": "uppercase", "letterSpacing": "0.07em"}),
            dcc.Graph(id="graph-hist", config={"displayModeBar": False}),
        ])), md=4),
        dbc.Col(dbc.Card(style={"background": CARD_BG, "border": f"1px solid {BORDER}"}, children=dbc.CardBody([
            html.P("Monte Carlo convergence vs Black-Scholes",
                   style={"color": MUTED, "fontSize": "11px", "marginBottom": "4px",
                          "textTransform": "uppercase", "letterSpacing": "0.07em"}),
            dcc.Graph(id="graph-conv", config={"displayModeBar": False}),
        ])), md=4),
        dbc.Col(dbc.Card(style={"background": CARD_BG, "border": f"1px solid {BORDER}"}, children=dbc.CardBody([
            html.P("Path price heatmap",
                   style={"color": MUTED, "fontSize": "11px", "marginBottom": "4px",
                          "textTransform": "uppercase", "letterSpacing": "0.07em"}),
            dcc.Graph(id="graph-heat", config={"displayModeBar": False}),
        ])), md=4),
    ], className="g-2"),

    # ── Hidden store for preset ────────────────────────────────────────────────
    dcc.Store(id="preset-store"),
])


# ─────────────────────────────────────────────
#  CALLBACKS
# ─────────────────────────────────────────────

# Preset buttons → update sliders
@app.callback(
    Output("sl-s0",    "value"),
    Output("sl-k",     "value"),
    Output("sl-sigma", "value"),
    Output("subtitle", "children"),
    [Input(f"btn-{t}", "n_clicks") for t in STOCKS],
    prevent_initial_call=True,
)
def apply_preset(*clicks):
    ctx = dash.callback_context
    if not ctx.triggered:
        raise dash.exceptions.PreventUpdate
    ticker = ctx.triggered[0]["prop_id"].split(".")[0].replace("btn-", "")
    s = STOCKS[ticker]
    return s["S0"], s["K"], s["sigma"], f" · {s['name']} ({ticker})"


# Sliders → all charts
@app.callback(
    Output("graph-3d",    "figure"),
    Output("graph-hist",  "figure"),
    Output("graph-conv",  "figure"),
    Output("graph-heat",  "figure"),
    Output("stat-cards",  "children"),
    Output("run-status",  "children"),
    Input("sl-s0",    "value"),
    Input("sl-k",     "value"),
    Input("sl-sigma", "value"),
    Input("sl-T",     "value"),
    Input("sl-r",     "value"),
    Input("sl-n",     "value"),
)
def update_all(S0, K, sigma, T_months, r, n_paths):
    T = T_months / 12

    paths, terminal, payoffs, mc_price, itm_prob = simulate(
        S0, K, T, r, sigma, n_paths=int(n_paths)
    )
    bs_price = black_scholes(S0, K, T, r, sigma)
    delta_pct = (mc_price - bs_price) / bs_price * 100 if bs_price > 0 else 0

    cards = [
        stat_card("MC Call Price",       f"QAR {mc_price:.4f}", ACCENT),
        stat_card("Black-Scholes Price", f"QAR {bs_price:.4f}", GREEN),
        stat_card("Prob. ITM",           f"{itm_prob*100:.1f}%",
                  GREEN if itm_prob > 0.5 else RED),
        stat_card("MC vs BS Δ",          f"{delta_pct:+.2f}%",
                  GREEN if abs(delta_pct) < 2 else RED),
    ]

    status = (f"✓ {int(n_paths):,} paths · "
              f"T={T:.2f}y · σ={sigma:.0%} · r={r:.1%}")

    return (
        make_3d_figure(paths, payoffs, K, T),
        make_hist_figure(terminal, K),
        make_conv_figure(payoffs, r, T, bs_price),
        make_heatmap_figure(paths, T),
        cards,
        status,
    )


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Qatar GCC Monte Carlo Dashboard")
    print("  Open in browser →  http://127.0.0.1:8050")
    print("=" * 55 + "\n")
    app.run(debug=False, port=8050)