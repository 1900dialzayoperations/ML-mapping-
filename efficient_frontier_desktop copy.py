"""
GCC Efficient Frontier — Qatar Portfolio Optimization
=====================================================
Bloomberg-style Dash/HTML interactive tool.
Academic-grade: Efficient Frontier, CML, Sharpe, Min-Variance.

Install:  pip install dash dash-bootstrap-components plotly numpy scipy yfinance pandas
Run:      python efficient_frontier_desktop.py
Open:     http://127.0.0.1:8052
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
import yfinance as yf
import threading

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
#  BLOOMBERG PALETTE
# ─────────────────────────────────────────────────────────────────────────────
BB_BG     = "#0a0a0a"
BB_PANEL  = "#111111"
BB_BORDER = "#1e1e1e"
BB_BORDER2= "#2a2a2a"
BB_ORANGE = "#ff6600"
BB_WHITE  = "#e8e8e8"
BB_GREY   = "#6e6e6e"
BB_GREEN  = "#00c805"
BB_RED    = "#ff3333"
BB_YELLOW = "#ffcc00"
BB_BLUE   = "#4da6ff"

STOCK_COLORS = {
    "QNBK": "#4da6ff",
    "QEWS": "#00c805",
    "ORDS": "#ffcc00",
    "CBQK": "#ff6633",
}

STOCKS = {
    "QNBK": {"yahoo": "QNBK.QA", "name": "Qatar National Bank"},
    "QEWS": {"yahoo": "QEWS.QA", "name": "Qatar Elec & Water"},
    "ORDS": {"yahoo": "ORDS.QA", "name": "Ooredoo"},
    "CBQK": {"yahoo": "CBQK.QA", "name": "Commercial Bank Qatar"},
}

TICKERS  = list(STOCKS.keys())
N_ASSETS = len(TICKERS)

# ─────────────────────────────────────────────────────────────────────────────
#  FETCH HISTORICAL DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Fetching 1-year historical data from Yahoo Finance...")

raw_prices = {}
for ticker in TICKERS:
    try:
        hist = yf.Ticker(STOCKS[ticker]["yahoo"]).history(period="1y", interval="1d")
        if hist.empty:
            raise ValueError
        raw_prices[ticker] = hist["Close"]
        print(f"  ✓ {ticker}: {len(hist)} days  last=QAR {hist['Close'].iloc[-1]:.2f}")
    except Exception:
        fallbacks = {"QNBK": 17.80, "QEWS": 14.92, "ORDS": 13.20, "CBQK": 4.39}
        sigs      = {"QNBK": 0.21,  "QEWS": 0.14,  "ORDS": 0.27,  "CBQK": 0.21}
        S0 = fallbacks[ticker]; sig = sigs[ticker]
        np.random.seed(TICKERS.index(ticker))
        dt = 1/252
        Z  = np.random.randn(252)
        lp = np.cumsum((0.06 - 0.5*sig**2)*dt + sig*np.sqrt(dt)*Z)
        raw_prices[ticker] = pd.Series(S0 * np.exp(lp))
        print(f"  ✗ {ticker}: fallback")

prices_df = pd.DataFrame(raw_prices).dropna()
returns   = np.log(prices_df / prices_df.shift(1)).dropna()

mu_ann    = returns.mean().values * 252
cov_ann   = returns.cov().values  * 252
sigma_ann = np.sqrt(np.diag(cov_ann))
corr_mat  = returns.corr().values

print(f"\nAnnualised returns: { {t: f'{r:.1%}' for t, r in zip(TICKERS, mu_ann)} }")

# ─────────────────────────────────────────────────────────────────────────────
#  PORTFOLIO MATH
# ─────────────────────────────────────────────────────────────────────────────
def port_return(w): return float(w @ mu_ann)
def port_vol(w):    return float(np.sqrt(w @ cov_ann @ w))
def port_sharpe(w, rf): return (port_return(w) - rf) / port_vol(w)

def min_variance_weights():
    w0     = np.ones(N_ASSETS) / N_ASSETS
    bounds = [(0, 1)] * N_ASSETS
    cons   = {"type": "eq", "fun": lambda w: w.sum() - 1}
    res    = minimize(port_vol, w0, method="SLSQP",
                      bounds=bounds, constraints=cons,
                      options={"ftol": 1e-12, "maxiter": 1000})
    return res.x

def max_sharpe_weights(rf):
    w0     = np.ones(N_ASSETS) / N_ASSETS
    bounds = [(0, 1)] * N_ASSETS
    cons   = {"type": "eq", "fun": lambda w: w.sum() - 1}
    neg_sr = lambda w: -port_sharpe(w, rf)
    res    = minimize(neg_sr, w0, method="SLSQP",
                      bounds=bounds, constraints=cons,
                      options={"ftol": 1e-12, "maxiter": 1000})
    return res.x

def frontier_points(rf, n_target=100):
    r_min   = mu_ann.min() * 0.8
    r_max   = mu_ann.max() * 1.2
    targets = np.linspace(r_min, r_max, n_target)
    vols, rets = [], []
    w0     = np.ones(N_ASSETS) / N_ASSETS
    bounds = [(0, 1)] * N_ASSETS
    for target in targets:
        cons = [
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w, t=target: port_return(w) - t},
        ]
        res = minimize(port_vol, w0, method="SLSQP",
                       bounds=bounds, constraints=cons,
                       options={"ftol": 1e-9, "maxiter": 500})
        if res.success and 0 < res.fun < 2.0:
            vols.append(res.fun)
            rets.append(target)
    return np.array(vols), np.array(rets)

def random_portfolios(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    W   = rng.dirichlet(np.ones(N_ASSETS), size=n)
    v   = np.array([port_vol(w) for w in W])
    r   = np.array([port_return(w) for w in W])
    return v, r, W

# ─────────────────────────────────────────────────────────────────────────────
#  INITIAL COMPUTE
# ─────────────────────────────────────────────────────────────────────────────
RF_INIT = 0.025
print("\nComputing efficient frontier...")
rand_vols, rand_rets, rand_W = random_portfolios(5000)
w_mv  = min_variance_weights()
w_ms  = max_sharpe_weights(RF_INIT)
front_vols, front_rets = frontier_points(RF_INIT)
print("  ✓ Done")

# ─────────────────────────────────────────────────────────────────────────────
#  PLOTLY FIGURE BUILDER
# ─────────────────────────────────────────────────────────────────────────────
def build_figure(rf, rand_v, rand_r, w_mv_, w_ms_, fv, fr):
    sharpes = (rand_r - rf) / rand_v

    fig = make_subplots(
        rows=2, cols=3,
        column_widths=[0.48, 0.27, 0.25],
        row_heights=[0.62, 0.38],
        specs=[
            [{"rowspan": 1}, {"rowspan": 1}, {"rowspan": 1}],
            [{"colspan": 1}, {"colspan": 1}, {"colspan": 1}],
        ],
        subplot_titles=[
            "Efficient Frontier  ·  Mean-Variance Optimisation  (long-only)",
            "Correlation Matrix",
            "Portfolio Summary",
            "Min-Variance Weights",
            "Max-Sharpe Weights",
            "",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.06,
    )

    # ── 1. Random portfolio scatter ─────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=rand_v * 100, y=rand_r * 100,
        mode="markers",
        marker=dict(size=4, color=sharpes, colorscale="Plasma",
                    opacity=0.45, showscale=True,
                    colorbar=dict(
                        title=dict(text="Sharpe", font=dict(color=BB_GREY, size=10)),
                        tickfont=dict(color=BB_GREY, size=9),
                        thickness=10, x=0.305, len=0.6,
                        outlinecolor=BB_BORDER,
                    )),
        name="Random portfolios",
        hovertemplate="σ=%{x:.2f}%<br>ret=%{y:.2f}%<br>SR=%{marker.color:.2f}<extra></extra>",
    ), row=1, col=1)

    # ── 2. Efficient frontier ──────────────────────────────────────────────
    if len(fv) > 2:
        eff_idx  = np.argmin(fv)
        eff_v    = fv[eff_idx:]; eff_r = fr[eff_idx:]
        sort_idx = np.argsort(eff_v)
        fig.add_trace(go.Scatter(
            x=eff_v[sort_idx] * 100, y=eff_r[sort_idx] * 100,
            mode="lines", line=dict(color=BB_ORANGE, width=3),
            name="Efficient Frontier",
            hovertemplate="σ=%{x:.2f}%  ret=%{y:.2f}%<extra>Efficient Frontier</extra>",
        ), row=1, col=1)

        ineff_v = fv[:eff_idx + 1]; ineff_r = fr[:eff_idx + 1]
        fig.add_trace(go.Scatter(
            x=ineff_v * 100, y=ineff_r * 100,
            mode="lines", line=dict(color=BB_GREY, width=1.5, dash="dash"),
            name="Inefficient region", opacity=0.6,
        ), row=1, col=1)

    # ── 3. Capital Market Line ─────────────────────────────────────────────
    ms_v = port_vol(w_ms_) * 100
    ms_r = port_return(w_ms_) * 100
    slope = (ms_r - rf * 100) / ms_v
    cml_x = np.array([0, ms_v * 2.5])
    cml_y = rf * 100 + slope * cml_x
    fig.add_trace(go.Scatter(
        x=cml_x, y=cml_y,
        mode="lines", line=dict(color=BB_GREEN, width=1.8, dash="dashdot"),
        name="Capital Market Line",
        hovertemplate="CML: ret=%{y:.2f}%<extra></extra>",
    ), row=1, col=1)

    # ── 4. Risk-free rate line ─────────────────────────────────────────────
    x_range = [rand_v.min() * 80, rand_v.max() * 120]
    fig.add_shape(type="line",
        x0=x_range[0], x1=x_range[1],
        y0=rf * 100,   y1=rf * 100,
        line=dict(color=BB_YELLOW, width=1, dash="dot"),
        row=1, col=1)
    fig.add_annotation(
        x=x_range[0] + 0.5, y=rf * 100 + 0.3,
        text=f"rf = {rf:.2%}", showarrow=False,
        font=dict(color=BB_YELLOW, size=10, family="monospace"),
        row=1, col=1)

    # ── 5. Individual stocks ───────────────────────────────────────────────
    for i, ticker in enumerate(TICKERS):
        clr = STOCK_COLORS[ticker]
        fig.add_trace(go.Scatter(
            x=[sigma_ann[i] * 100], y=[mu_ann[i] * 100],
            mode="markers+text",
            marker=dict(size=14, symbol="diamond", color=clr,
                        line=dict(color=BB_WHITE, width=1.5)),
            text=[ticker],
            textposition="top right",
            textfont=dict(color=clr, size=10, family="monospace"),
            name=ticker,
            hovertemplate=(f"<b>{ticker}</b><br>"
                           f"ret={mu_ann[i]:.2%}<br>"
                           f"σ={sigma_ann[i]:.2%}<br>"
                           f"SR={((mu_ann[i]-rf)/sigma_ann[i]):.2f}"
                           "<extra></extra>"),
        ), row=1, col=1)

    # ── 6. Min-Variance star ───────────────────────────────────────────────
    mv_v = port_vol(w_mv_) * 100
    mv_r = port_return(w_mv_) * 100
    fig.add_trace(go.Scatter(
        x=[mv_v], y=[mv_r],
        mode="markers+text",
        marker=dict(size=20, symbol="star", color=BB_BLUE,
                    line=dict(color=BB_WHITE, width=1.5)),
        text=["Min Var"], textposition="bottom right",
        textfont=dict(color=BB_BLUE, size=10, family="monospace"),
        name=f"Min Variance  SR={port_sharpe(w_mv_, rf):.2f}",
        hovertemplate=(f"<b>Min Variance</b><br>"
                       f"ret={mv_r:.2f}%<br>σ={mv_v:.2f}%<br>"
                       f"SR={port_sharpe(w_mv_, rf):.2f}<extra></extra>"),
    ), row=1, col=1)

    # ── 7. Max-Sharpe star ─────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=[ms_v], y=[ms_r],
        mode="markers+text",
        marker=dict(size=22, symbol="star", color=BB_ORANGE,
                    line=dict(color=BB_WHITE, width=1.5)),
        text=["Max SR"], textposition="top right",
        textfont=dict(color=BB_ORANGE, size=10, family="monospace"),
        name=f"Max Sharpe  SR={port_sharpe(w_ms_, rf):.2f}",
        hovertemplate=(f"<b>Max Sharpe</b><br>"
                       f"ret={ms_r:.2f}%<br>σ={ms_v:.2f}%<br>"
                       f"SR={port_sharpe(w_ms_, rf):.2f}<extra></extra>"),
    ), row=1, col=1)

    # ── 8. Correlation heatmap ─────────────────────────────────────────────
    annots = []
    for i in range(N_ASSETS):
        for j in range(N_ASSETS):
            annots.append(dict(
                x=TICKERS[j], y=TICKERS[i],
                text=f"{corr_mat[i,j]:.2f}",
                showarrow=False,
                font=dict(color=BB_BG if abs(corr_mat[i,j]) > 0.4 else BB_WHITE,
                          size=11, family="monospace"),
                xref="x2", yref="y2",
            ))

    fig.add_trace(go.Heatmap(
        z=corr_mat,
        x=TICKERS, y=TICKERS,
        colorscale="RdYlGn",
        zmin=-1, zmax=1,
        showscale=False,
        hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
    ), row=1, col=2)

    # ── 9. Weight bars — Min Variance ──────────────────────────────────────
    fig.add_trace(go.Bar(
        x=TICKERS, y=w_mv_ * 100,
        marker_color=[STOCK_COLORS[t] for t in TICKERS],
        marker_line_color=BB_BORDER, marker_line_width=0.5,
        name="MV Weights",
        text=[f"{w*100:.1f}%" for w in w_mv_],
        textposition="outside",
        textfont=dict(color=BB_WHITE, size=9, family="monospace"),
        hovertemplate="%{x}: %{y:.1f}%<extra>Min Variance</extra>",
        showlegend=False,
    ), row=2, col=1)

    # ── 10. Weight bars — Max Sharpe ───────────────────────────────────────
    fig.add_trace(go.Bar(
        x=TICKERS, y=w_ms_ * 100,
        marker_color=[STOCK_COLORS[t] for t in TICKERS],
        marker_line_color=BB_BORDER, marker_line_width=0.5,
        name="MS Weights",
        text=[f"{w*100:.1f}%" for w in w_ms_],
        textposition="outside",
        textfont=dict(color=BB_WHITE, size=9, family="monospace"),
        hovertemplate="%{x}: %{y:.1f}%<extra>Max Sharpe</extra>",
        showlegend=False,
    ), row=2, col=2)

    # ── Global layout ──────────────────────────────────────────────────────
    fig.update_layout(
        paper_bgcolor=BB_BG,
        plot_bgcolor=BB_PANEL,
        font=dict(family="monospace", color=BB_WHITE, size=10),
        height=750,
        margin=dict(l=50, r=30, t=80, b=40),
        legend=dict(
            x=0.01, y=0.68,
            bgcolor="rgba(15,15,15,0.85)",
            bordercolor=BB_BORDER2,
            borderwidth=1,
            font=dict(size=9, color=BB_WHITE),
        ),
        annotations=annots,
    )

    # Axis styling — frontier
    fig.update_xaxes(
        title_text="Annualised Volatility σ (%)",
        title_font=dict(size=10, color=BB_GREY),
        gridcolor=BB_BORDER, zerolinecolor=BB_BORDER,
        tickfont=dict(color=BB_GREY, size=9),
        row=1, col=1,
    )
    fig.update_yaxes(
        title_text="Annualised Return μ (%)",
        title_font=dict(size=10, color=BB_GREY),
        gridcolor=BB_BORDER, zerolinecolor=BB_BORDER,
        tickfont=dict(color=BB_GREY, size=9),
        row=1, col=1,
    )

    # Axis styling — weight charts
    for col in [1, 2]:
        fig.update_xaxes(tickfont=dict(color=BB_WHITE, size=10),
                         gridcolor=BB_BORDER, row=2, col=col)
        fig.update_yaxes(title_text="Weight (%)",
                         title_font=dict(size=9, color=BB_GREY),
                         gridcolor=BB_BORDER,
                         tickfont=dict(color=BB_GREY, size=9),
                         row=2, col=col)

    # Correlation axis
    fig.update_xaxes(tickfont=dict(color=BB_WHITE, size=10), row=1, col=2)
    fig.update_yaxes(tickfont=dict(color=BB_WHITE, size=10), row=1, col=2)

    # Subplot title colours
    for ann in fig.layout.annotations:
        if ann.text in [
            "Efficient Frontier  ·  Mean-Variance Optimisation  (long-only)",
            "Correlation Matrix", "Portfolio Summary",
            "Min-Variance Weights", "Max-Sharpe Weights",
        ]:
            ann.font.color  = BB_WHITE
            ann.font.size   = 10
            ann.font.family = "monospace"

    return fig


def build_stats_table(rf, w_mv_, w_ms_):
    """Returns a Dash table as HTML."""
    rows = []
    portfolios = [
        ("Min Variance", w_mv_, BB_BLUE),
        ("Max Sharpe",   w_ms_, BB_ORANGE),
    ]
    for label, w, clr in portfolios:
        ret = port_return(w)
        vol = port_vol(w)
        sr  = port_sharpe(w, rf)
        rows.append(html.Tr([
            html.Td(label, style={"color": clr, "fontWeight": "bold"}),
            html.Td(f"{ret:.2%}", style={"color": BB_WHITE}),
            html.Td(f"{vol:.2%}", style={"color": BB_WHITE}),
            html.Td(f"{sr:.3f}",  style={"color": BB_YELLOW, "fontWeight": "bold"}),
        ]))

    rows.append(html.Tr([html.Td("─" * 8, colSpan=4,
                                  style={"color": BB_BORDER2, "fontSize": "10px"})]))

    for i, ticker in enumerate(TICKERS):
        sr_i = (mu_ann[i] - rf) / sigma_ann[i]
        rows.append(html.Tr([
            html.Td(ticker, style={"color": STOCK_COLORS[ticker], "fontWeight": "bold"}),
            html.Td(f"{mu_ann[i]:.2%}",   style={"color": BB_WHITE}),
            html.Td(f"{sigma_ann[i]:.2%}", style={"color": BB_WHITE}),
            html.Td(f"{sr_i:.3f}",          style={"color": BB_YELLOW}),
        ]))

    header = html.Thead(html.Tr([
        html.Th("Portfolio",    style={"color": BB_GREY}),
        html.Th("Return μ",     style={"color": BB_GREY}),
        html.Th("Volatility σ", style={"color": BB_GREY}),
        html.Th("Sharpe SR",    style={"color": BB_GREY}),
    ]))

    return html.Table(
        [header, html.Tbody(rows)],
        style={
            "width": "100%", "fontSize": "11px",
            "fontFamily": "monospace", "borderCollapse": "collapse",
            "color": BB_WHITE,
        },
    )

# ─────────────────────────────────────────────────────────────────────────────
#  DASH APP
# ─────────────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.DARKLY],
                title="GCC Efficient Frontier  |  Qatar Portfolio Optimization")

SL = {"color": BB_GREY, "fontSize": "10px", "fontFamily": "monospace",
      "textTransform": "uppercase", "letterSpacing": "0.07em"}

CARD = {"background": BB_PANEL, "border": f"1px solid {BB_BORDER2}",
        "borderRadius": "8px", "padding": "14px 18px", "marginBottom": "14px"}

app.layout = dbc.Container(fluid=True, style={"background": BB_BG, "minHeight": "100vh",
                                               "padding": "0"}, children=[

    # ── Header ────────────────────────────────────────────────────────────
    html.Div(style={"background": "#0d0d0d", "borderBottom": f"1px solid {BB_BORDER2}",
                    "padding": "8px 24px", "display": "flex",
                    "alignItems": "center", "justifyContent": "space-between"}, children=[
        html.Div([
            html.Span("GCC", style={"color": BB_ORANGE, "fontSize": "15px",
                                     "fontWeight": "900", "fontFamily": "monospace",
                                     "letterSpacing": "0.12em"}),
            html.Span("  Qatar GCC Portfolio Optimization  ·  "
                      "Mean-Variance Efficient Frontier",
                      style={"color": BB_WHITE, "fontSize": "11px",
                             "fontFamily": "monospace"}),
        ]),
        html.Div([
            html.Span(f"{t}  ", style={"color": STOCK_COLORS[t], "fontSize": "10px",
                                        "fontFamily": "monospace", "fontWeight": "bold"})
            for t in TICKERS
        ] + [
            html.Span(datetime.now().strftime("%d %b %Y  %H:%M"),
                      style={"color": BB_GREY, "fontSize": "10px",
                             "fontFamily": "monospace", "marginLeft": "18px"})
        ]),
    ]),

    html.Div(style={"padding": "18px 22px"}, children=[

        # ── Controls ──────────────────────────────────────────────────────
        dbc.Row([
            dbc.Col([
                html.P("RISK-FREE RATE  r", style={**SL, "marginBottom": "4px"}),
                dcc.Slider(0.00, 0.10, 0.001, value=RF_INIT, id="sl-rf",
                           marks={0: "0%", 0.025: "2.5%", 0.05: "5%",
                                  0.075: "7.5%", 0.10: "10%"},
                           tooltip={"always_visible": True, "placement": "bottom"}),
            ], md=5),
            dbc.Col([
                html.P("SIMULATION PATHS", style={**SL, "marginBottom": "4px"}),
                dcc.Slider(1000, 10000, 1000, value=5000, id="sl-n",
                           marks={1000: "1k", 5000: "5k", 10000: "10k"},
                           tooltip={"always_visible": True, "placement": "bottom"}),
            ], md=4),
            dbc.Col([
                html.Br(),
                dbc.Button("↺  Recalculate", id="btn-recalc", n_clicks=0,
                           color="warning", outline=True, size="sm",
                           style={"fontFamily": "monospace", "fontSize": "11px",
                                  "borderColor": BB_ORANGE, "color": BB_ORANGE}),
            ], md=3, style={"paddingTop": "6px"}),
        ], className="mb-3", style={**CARD}),

        # ── Main chart ────────────────────────────────────────────────────
        dbc.Card(style={**CARD, "padding": "8px"}, children=[
            dcc.Graph(id="graph-frontier",
                      config={"displayModeBar": True, "scrollZoom": True,
                              "toImageButtonOptions": {"format": "png", "scale": 2,
                                                       "filename": "gcc_frontier"}},
                      style={"height": "760px"}),
        ]),

        # ── Stats table ───────────────────────────────────────────────────
        dbc.Card(style=CARD, children=[
            html.P("PORTFOLIO STATISTICS  ·  rf-adjusted Sharpe Ratio",
                   style={**SL, "color": BB_ORANGE, "marginBottom": "10px"}),
            html.Div(id="stats-table"),
            html.P(f"Model: Geometric Brownian Motion  ·  Data: 1-year QSE history  ·  "
                   f"Long-only constraints  ·  SLSQP optimiser",
                   style={**SL, "marginTop": "10px", "fontSize": "9px"}),
        ]),
    ]),

    dcc.Store(id="store-seed", data=42),
])

# ─────────────────────────────────────────────────────────────────────────────
#  CALLBACK
# ─────────────────────────────────────────────────────────────────────────────
@app.callback(
    Output("graph-frontier", "figure"),
    Output("stats-table",    "children"),
    Output("store-seed",     "data"),
    Input("sl-rf",      "value"),
    Input("sl-n",       "value"),
    Input("btn-recalc", "n_clicks"),
    State("store-seed", "data"),
)
def update(rf, n_sims, n_clicks, seed):
    # New seed on recalculate button
    new_seed = seed + 1 if n_clicks else seed

    rv, rr, rW = random_portfolios(int(n_sims), seed=new_seed)
    wmv  = min_variance_weights()
    wms  = max_sharpe_weights(rf)
    fv, fr = frontier_points(rf)

    fig   = build_figure(rf, rv, rr, wmv, wms, fv, fr)
    table = build_stats_table(rf, wmv, wms)

    return fig, table, new_seed


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  GCC Efficient Frontier  |  Qatar Portfolio Optimization")
    print("  Open →  http://127.0.0.1:8052")
    print("  Drag the slider to update the frontier live")
    print("=" * 60 + "\n")
    app.run(debug=False, port=8052)
