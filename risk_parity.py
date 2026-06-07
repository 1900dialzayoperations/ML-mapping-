"""
GCC Risk Parity — Live Desktop Dashboard
=========================================
Bloomberg-style matplotlib window.
Updates every second (prices/weights), every minute (full recalculation).
Self-running — no browser, no buttons needed.

Install:  pip install matplotlib numpy scipy yfinance
Run:      python gcc_risk_parity.py
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch
import yfinance as yf
import threading
import time
from datetime import datetime, timedelta
from scipy.optimize import minimize

# ─────────────────────────────────────────────────────────────────────────────
#  BLOOMBERG PALETTE
# ─────────────────────────────────────────────────────────────────────────────
BB_BG     = "#0a0a0a"
BB_PANEL  = "#0f0f0f"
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

FALLBACK   = {"QNBK": 17.80, "QEWS": 14.92, "ORDS": 13.20, "CBQK": 4.39}
FALLBACK_S = {"QNBK": 0.21,  "QEWS": 0.14,  "ORDS": 0.27,  "CBQK": 0.21}

plt.rcParams.update({
    "font.family":       "monospace",
    "font.size":         9,
    "text.color":        BB_WHITE,
    "axes.facecolor":    BB_PANEL,
    "axes.edgecolor":    BB_BORDER,
    "axes.labelcolor":   BB_GREY,
    "axes.titlecolor":   BB_WHITE,
    "xtick.color":       BB_GREY,
    "ytick.color":       BB_GREY,
    "grid.color":        BB_BORDER,
    "grid.linewidth":    0.5,
    "figure.facecolor":  BB_BG,
    "legend.framealpha": 0.0,
    "legend.labelcolor": BB_WHITE,
})

# ─────────────────────────────────────────────────────────────────────────────
#  SHARED STATE  (written by background thread, read by animation)
# ─────────────────────────────────────────────────────────────────────────────
state = {
    "prices":      {t: FALLBACK[t]   for t in TICKERS},
    "prev_prices": {t: FALLBACK[t]   for t in TICKERS},
    "sigmas":      {t: FALLBACK_S[t] for t in TICKERS},
    "cov":         None,
    "corr":        None,
    "weights_rp":  np.ones(N_ASSETS) / N_ASSETS,   # risk parity weights
    "weights_ew":  np.ones(N_ASSETS) / N_ASSETS,   # equal weight benchmark
    "risk_contribs": np.ones(N_ASSETS) / N_ASSETS, # risk contributions
    "port_vol_rp": 0.0,
    "port_vol_ew": 0.0,
    "port_ret_rp": 0.0,
    "sharpe_rp":   0.0,
    "last_full":   None,    # timestamp of last full recalculation
    "last_tick":   None,    # timestamp of last price fetch
    "status":      "Initialising...",
    # Rolling history for live charts (last 120 data points)
    "history": {
        "timestamps": [],
        "port_vol":   [],
        "weights":    {t: [] for t in TICKERS},
        "risk_contrib": {t: [] for t in TICKERS},
    },
    "lock": threading.Lock(),
}

RF = 0.025  # Qatar risk-free rate

# ─────────────────────────────────────────────────────────────────────────────
#  RISK PARITY MATH
# ─────────────────────────────────────────────────────────────────────────────
def port_vol(w, cov):
    return float(np.sqrt(np.maximum(w @ cov @ w, 1e-12)))

def risk_contributions(w, cov):
    """Marginal risk contribution of each asset."""
    pv   = port_vol(w, cov)
    mcr  = cov @ w          # marginal contribution to variance
    rc   = w * mcr / pv     # risk contribution (absolute)
    return rc / rc.sum()    # normalise to proportions

def risk_parity_weights(cov):
    """
    Solve for weights such that each asset contributes equally to portfolio risk.
    Minimise sum of squared differences in risk contributions.
    """
    n   = cov.shape[0]
    w0  = np.ones(n) / n
    target = 1.0 / n        # equal risk contribution target

    def objective(w):
        rc = risk_contributions(w, cov)
        return np.sum((rc - target) ** 2)

    def grad(w):
        eps = 1e-6
        g   = np.zeros(n)
        f0  = objective(w)
        for i in range(n):
            wp    = w.copy(); wp[i] += eps
            g[i]  = (objective(wp) - f0) / eps
        return g

    bounds  = [(0.01, 1.0)] * n          # minimum 1% per asset
    cons    = {"type": "eq", "fun": lambda w: w.sum() - 1}
    result  = minimize(objective, w0, method="SLSQP",
                       jac=grad, bounds=bounds, constraints=cons,
                       options={"ftol": 1e-10, "maxiter": 1000})
    w = result.x
    w = np.maximum(w, 0.01)
    w /= w.sum()
    return w

# ─────────────────────────────────────────────────────────────────────────────
#  DATA FETCHING
# ─────────────────────────────────────────────────────────────────────────────
def fetch_full():
    """Full recalculation from 6-month history. Runs every 60 seconds."""
    import pandas as pd

    raw = {}
    for ticker in TICKERS:
        try:
            hist = yf.Ticker(STOCKS[ticker]["yahoo"]).history(
                period="6mo", interval="1d")
            if hist.empty:
                raise ValueError
            raw[ticker] = hist["Close"]
        except Exception:
            pass

    if len(raw) < 2:
        with state["lock"]:
            state["status"] = "Using fallback data (market offline)"
        return

    import pandas as pd
    prices_df = pd.DataFrame(raw).dropna()
    rets      = np.log(prices_df / prices_df.shift(1)).dropna()
    cov_ann   = rets.cov().values * 252
    corr      = rets.corr().values
    mu_ann    = rets.mean().values * 252
    sigma_ann = np.sqrt(np.diag(cov_ann))

    # Prices & changes
    new_prices = {}
    for i, t in enumerate(TICKERS):
        if t in raw:
            new_prices[t] = float(prices_df[t].iloc[-1])

    w_rp = risk_parity_weights(cov_ann)
    w_ew = np.ones(N_ASSETS) / N_ASSETS
    rc   = risk_contributions(w_rp, cov_ann)

    pv_rp = port_vol(w_rp, cov_ann)
    pv_ew = port_vol(w_ew, cov_ann)
    pr_rp = float(w_rp @ mu_ann)
    sr_rp = (pr_rp - RF) / pv_rp if pv_rp > 0 else 0.0

    now = datetime.now()

    with state["lock"]:
        state["prev_prices"] = dict(state["prices"])
        state["prices"].update(new_prices)
        state["sigmas"]      = {t: float(sigma_ann[i]) for i, t in enumerate(TICKERS)}
        state["cov"]         = cov_ann
        state["corr"]        = corr
        state["weights_rp"]  = w_rp
        state["weights_ew"]  = w_ew
        state["risk_contribs"] = rc
        state["port_vol_rp"] = pv_rp
        state["port_vol_ew"] = pv_ew
        state["port_ret_rp"] = pr_rp
        state["sharpe_rp"]   = sr_rp
        state["last_full"]   = now
        state["last_tick"]   = now
        state["status"]      = f"Full recalc  {now.strftime('%H:%M:%S')}"

        # Append to rolling history (keep last 120 points)
        h = state["history"]
        h["timestamps"].append(now)
        h["port_vol"].append(pv_rp * 100)
        for i, t in enumerate(TICKERS):
            h["weights"][t].append(w_rp[i] * 100)
            h["risk_contrib"][t].append(rc[i] * 100)
        # Trim to 120
        MAX = 120
        if len(h["timestamps"]) > MAX:
            h["timestamps"] = h["timestamps"][-MAX:]
            h["port_vol"]   = h["port_vol"][-MAX:]
            for t in TICKERS:
                h["weights"][t]     = h["weights"][t][-MAX:]
                h["risk_contrib"][t] = h["risk_contrib"][t][-MAX:]

    print(f"  ✓ Full recalc {now.strftime('%H:%M:%S')}  "
          f"RP vol={pv_rp:.2%}  EW vol={pv_ew:.2%}  SR={sr_rp:.2f}")


def fetch_tick():
    """Quick price tick. Runs every 10 seconds — updates prices only."""
    try:
        for ticker in TICKERS:
            tk   = yf.Ticker(STOCKS[ticker]["yahoo"])
            fast = tk.fast_info
            px   = getattr(fast, "last_price", None) or \
                   getattr(fast, "previous_close", None)
            if px:
                with state["lock"]:
                    state["prev_prices"][ticker] = state["prices"][ticker]
                    state["prices"][ticker] = float(px)
        with state["lock"]:
            state["last_tick"] = datetime.now()
            state["status"]    = f"Tick  {datetime.now().strftime('%H:%M:%S')}"
    except Exception:
        pass


def background_loop():
    """Background thread: full recalc every 60s, tick every 10s."""
    # First full fetch immediately
    fetch_full()
    last_full_time = time.time()

    while True:
        time.sleep(10)
        fetch_tick()
        if time.time() - last_full_time >= 60:
            fetch_full()
            last_full_time = time.time()


# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE SETUP
# ─────────────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor(BB_BG)
fig.canvas.manager.set_window_title(
    "GCC Risk Parity  |  Live Dashboard  |  Bloomberg Terminal")

gs = gridspec.GridSpec(
    3, 4, figure=fig,
    hspace=0.52, wspace=0.32,
    left=0.05, right=0.97, top=0.91, bottom=0.06,
    height_ratios=[0.34, 0.34, 0.32],
)

# Row 0: ticker cards (4 small panels)
card_axes = [fig.add_subplot(gs[0, i]) for i in range(4)]

# Row 1: weight bar | risk contrib bar | portfolio vol history | corr heatmap
ax_wt   = fig.add_subplot(gs[1, 0])
ax_rc   = fig.add_subplot(gs[1, 1])
ax_vol  = fig.add_subplot(gs[1, 2])
ax_corr = fig.add_subplot(gs[1, 3])

# Row 2: weight history (stacked area) | risk contrib history | summary panel
ax_wh   = fig.add_subplot(gs[2, 0:2])
ax_rch  = fig.add_subplot(gs[2, 2])
ax_sum  = fig.add_subplot(gs[2, 3])

all_axes = card_axes + [ax_wt, ax_rc, ax_vol, ax_corr, ax_wh, ax_rch, ax_sum]
for ax in all_axes:
    ax.set_facecolor(BB_PANEL)
    for sp in ax.spines.values():
        sp.set_edgecolor(BB_BORDER)

ax_sum.axis("off")

# ─────────────────────────────────────────────────────────────────────────────
#  DRAW FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def draw_header(s):
    fig.texts.clear()
    now  = datetime.now().strftime("%d %b %Y  %H:%M:%S")
    lf   = s["last_full"]
    lf_s = lf.strftime("%H:%M:%S") if lf else "—"
    next_s = ""
    if lf:
        nxt = lf + timedelta(seconds=60)
        rem = max(0, int((nxt - datetime.now()).total_seconds()))
        next_s = f"  next in {rem}s"

    fig.text(0.01,  0.965, "RP",
             color=BB_ORANGE, fontsize=13, fontweight="bold",
             fontfamily="monospace", va="center")
    fig.text(0.045, 0.965,
             "GCC Risk Parity  ·  Live Portfolio Dashboard  ·  Qatar Stock Exchange",
             color=BB_WHITE, fontsize=9, fontfamily="monospace", va="center")
    fig.text(0.99,  0.965,
             f"Last full recalc: {lf_s}{next_s}   {now}",
             color=BB_GREY, fontsize=8, fontfamily="monospace",
             va="center", ha="right")


def draw_ticker_cards(s):
    for i, ticker in enumerate(TICKERS):
        ax  = card_axes[i]
        ax.clear()
        ax.set_facecolor(BB_PANEL)
        for sp in ax.spines.values():
            sp.set_edgecolor(STOCK_COLORS[ticker])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.axis("off")

        price = s["prices"][ticker]
        prev  = s["prev_prices"][ticker]
        chg   = price - prev
        pct   = chg / prev * 100 if prev else 0
        arrow = "▲" if chg >= 0 else "▼"
        p_clr = BB_GREEN if chg >= 0 else BB_RED
        clr   = STOCK_COLORS[ticker]
        w_rp  = s["weights_rp"][i]
        rc    = s["risk_contribs"][i]
        sig   = s["sigmas"][ticker]

        ax.text(0.5, 0.88, ticker, color=clr, fontsize=14, fontweight="bold",
                ha="center", va="top", fontfamily="monospace")
        ax.text(0.5, 0.65, f"QAR {price:.2f}", color=BB_WHITE, fontsize=13,
                ha="center", va="top", fontfamily="monospace", fontweight="bold")
        ax.text(0.5, 0.46, f"{arrow}  {abs(pct):.2f}%", color=p_clr, fontsize=11,
                ha="center", va="top", fontfamily="monospace")

        ax.axhline(0.36, color=BB_BORDER2, linewidth=0.6, xmin=0.05, xmax=0.95)

        ax.text(0.08, 0.28, "RP Weight", color=BB_GREY,  fontsize=7.5,
                va="top", fontfamily="monospace")
        ax.text(0.08, 0.14, f"{w_rp*100:.1f}%",  color=clr, fontsize=10,
                va="top", fontfamily="monospace", fontweight="bold")

        ax.text(0.55, 0.28, "Risk Contrib", color=BB_GREY, fontsize=7.5,
                va="top", fontfamily="monospace")
        ax.text(0.55, 0.14, f"{rc*100:.1f}%", color=BB_YELLOW, fontsize=10,
                va="top", fontfamily="monospace", fontweight="bold")

        # σ badge bottom
        ax.text(0.5, 0.03, f"σ = {sig:.1%}", color=BB_GREY, fontsize=7,
                ha="center", va="bottom", fontfamily="monospace")


def draw_weight_bar(s):
    ax_wt.clear()
    ax_wt.set_facecolor(BB_PANEL)
    for sp in ax_wt.spines.values():
        sp.set_edgecolor(BB_BORDER)

    w_rp = s["weights_rp"] * 100
    w_ew = s["weights_ew"] * 100
    x    = np.arange(N_ASSETS)
    w    = 0.35

    bars_rp = ax_wt.bar(x - w/2, w_rp, width=w,
                         color=[STOCK_COLORS[t] for t in TICKERS],
                         edgecolor=BB_BORDER, linewidth=0.5, label="Risk Parity")
    bars_ew = ax_wt.bar(x + w/2, w_ew, width=w,
                         color=BB_GREY, alpha=0.4,
                         edgecolor=BB_BORDER, linewidth=0.5, label="Equal Weight")

    for bar, v in zip(bars_rp, w_rp):
        ax_wt.text(bar.get_x() + bar.get_width()/2,
                   bar.get_height() + 0.4,
                   f"{v:.1f}%", ha="center", va="bottom",
                   fontsize=7, color=BB_WHITE, fontfamily="monospace")

    ax_wt.set_xticks(x)
    ax_wt.set_xticklabels(TICKERS, fontsize=8)
    ax_wt.set_ylabel("Weight (%)", fontsize=7, color=BB_GREY)
    ax_wt.set_title("Portfolio Weights  ·  RP vs EW", fontsize=8,
                     color=BB_WHITE, pad=3)
    ax_wt.legend(fontsize=7, loc="upper right")
    ax_wt.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_wt.tick_params(labelsize=7.5)
    ax_wt.set_ylim(0, max(w_rp.max(), 33) + 8)


def draw_risk_contrib(s):
    ax_rc.clear()
    ax_rc.set_facecolor(BB_PANEL)
    for sp in ax_rc.spines.values():
        sp.set_edgecolor(BB_BORDER)

    rc   = s["risk_contribs"] * 100
    clrs = [STOCK_COLORS[t] for t in TICKERS]

    wedges, texts, autotexts = ax_rc.pie(
        rc, labels=TICKERS, colors=clrs,
        autopct="%1.1f%%", startangle=90,
        pctdistance=0.75, labeldistance=1.12,
        wedgeprops={"edgecolor": BB_BG, "linewidth": 1.5},
        textprops={"fontsize": 8, "fontfamily": "monospace",
                   "color": BB_WHITE},
    )
    for at in autotexts:
        at.set_fontsize(7.5)
        at.set_color(BB_BG)
        at.set_fontweight("bold")

    # Target line annotation
    target = 100 / N_ASSETS
    ax_rc.text(0, -1.45, f"Target: {target:.1f}% each",
               ha="center", fontsize=7, color=BB_GREY,
               fontfamily="monospace")

    ax_rc.set_title("Risk Contributions  ·  Target 25% each",
                     fontsize=8, color=BB_WHITE, pad=3)


def draw_vol_history(s):
    ax_vol.clear()
    ax_vol.set_facecolor(BB_PANEL)
    for sp in ax_vol.spines.values():
        sp.set_edgecolor(BB_BORDER)

    h  = s["history"]
    ts = h["timestamps"]
    pv = h["port_vol"]

    if len(ts) > 1:
        t_idx = list(range(len(ts)))
        ax_vol.plot(t_idx, pv, color=BB_ORANGE, linewidth=1.8,
                    label="RP Portfolio σ")
        ax_vol.fill_between(t_idx, pv, alpha=0.15, color=BB_ORANGE)

        # EW vol reference line (last known)
        ev = s["port_vol_ew"] * 100
        ax_vol.axhline(ev, color=BB_GREY, linewidth=1.0,
                       linestyle="--", alpha=0.7, label=f"EW σ = {ev:.1f}%")

        # Latest value annotation
        ax_vol.annotate(f"{pv[-1]:.2f}%",
                        xy=(t_idx[-1], pv[-1]),
                        xytext=(-36, 6), textcoords="offset points",
                        color=BB_ORANGE, fontsize=8,
                        fontfamily="monospace",
                        arrowprops=dict(arrowstyle="-", color=BB_BORDER2))

    ax_vol.set_ylabel("Annualised Vol (%)", fontsize=7, color=BB_GREY)
    ax_vol.set_title("Portfolio Volatility  ·  Live History",
                      fontsize=8, color=BB_WHITE, pad=3)
    ax_vol.legend(fontsize=7, loc="upper left")
    ax_vol.grid(True, linestyle="--", alpha=0.3)
    ax_vol.tick_params(labelsize=7, labelbottom=False)


def draw_corr(s):
    ax_corr.clear()
    ax_corr.set_facecolor(BB_PANEL)
    for sp in ax_corr.spines.values():
        sp.set_edgecolor(BB_BORDER)

    corr = s["corr"]
    if corr is None:
        ax_corr.text(0.5, 0.5, "Fetching...", ha="center", va="center",
                     color=BB_GREY, fontfamily="monospace")
        ax_corr.set_title("Correlation", fontsize=8, color=BB_WHITE, pad=3)
        return

    im = ax_corr.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax_corr.set_xticks(range(N_ASSETS))
    ax_corr.set_yticks(range(N_ASSETS))
    ax_corr.set_xticklabels(TICKERS, fontsize=8, color=BB_WHITE)
    ax_corr.set_yticklabels(TICKERS, fontsize=8, color=BB_WHITE)

    for i in range(N_ASSETS):
        for j in range(N_ASSETS):
            v = corr[i, j]
            ax_corr.text(j, i, f"{v:.2f}", ha="center", va="center",
                          fontsize=8, fontfamily="monospace",
                          color=BB_BG if abs(v) > 0.4 else BB_WHITE,
                          fontweight="bold")

    ax_corr.set_title("Correlation Matrix  ·  6-month",
                       fontsize=8, color=BB_WHITE, pad=3)


def draw_weight_history(s):
    ax_wh.clear()
    ax_wh.set_facecolor(BB_PANEL)
    for sp in ax_wh.spines.values():
        sp.set_edgecolor(BB_BORDER)

    h  = s["history"]
    ts = h["timestamps"]
    if len(ts) < 2:
        ax_wh.text(0.5, 0.5, "Building history...", ha="center", va="center",
                   color=BB_GREY, fontfamily="monospace", transform=ax_wh.transAxes)
        ax_wh.set_title("Weight History  ·  Stacked Area", fontsize=8,
                         color=BB_WHITE, pad=3)
        return

    x      = list(range(len(ts)))
    clrs   = [STOCK_COLORS[t] for t in TICKERS]
    labels = TICKERS
    data   = [h["weights"][t] for t in TICKERS]

    ax_wh.stackplot(x, data, labels=labels, colors=clrs, alpha=0.85)
    ax_wh.axhline(100, color=BB_BORDER2, linewidth=0.5)

    ax_wh.set_ylabel("Weight (%)", fontsize=7, color=BB_GREY)
    ax_wh.set_title("Risk Parity Weight History  ·  Live Stacked Area",
                     fontsize=8, color=BB_WHITE, pad=3)
    ax_wh.set_ylim(0, 105)
    ax_wh.legend(fontsize=7.5, loc="lower left", ncol=4)
    ax_wh.grid(True, axis="y", linestyle="--", alpha=0.2)
    ax_wh.tick_params(labelsize=7, labelbottom=False)


def draw_rc_history(s):
    ax_rch.clear()
    ax_rch.set_facecolor(BB_PANEL)
    for sp in ax_rch.spines.values():
        sp.set_edgecolor(BB_BORDER)

    h  = s["history"]
    ts = h["timestamps"]
    if len(ts) < 2:
        ax_rch.set_title("Risk Contribution History", fontsize=8,
                          color=BB_WHITE, pad=3)
        return

    x = list(range(len(ts)))
    for ticker in TICKERS:
        rc_hist = h["risk_contrib"][ticker]
        ax_rch.plot(x, rc_hist, color=STOCK_COLORS[ticker],
                    linewidth=1.4, label=ticker)

    # 25% target line
    ax_rch.axhline(25, color=BB_YELLOW, linewidth=0.8,
                   linestyle="--", alpha=0.7, label="Target 25%")

    ax_rch.set_ylabel("Risk Contrib (%)", fontsize=7, color=BB_GREY)
    ax_rch.set_title("Risk Contribution History  ·  Live",
                      fontsize=8, color=BB_WHITE, pad=3)
    ax_rch.set_ylim(0, 60)
    ax_rch.legend(fontsize=7, loc="upper right", ncol=2)
    ax_rch.grid(True, linestyle="--", alpha=0.3)
    ax_rch.tick_params(labelsize=7, labelbottom=False)


def draw_summary(s):
    ax_sum.clear()
    ax_sum.set_facecolor(BB_PANEL)
    ax_sum.axis("off")
    ax_sum.set_xlim(0, 1); ax_sum.set_ylim(0, 1)

    ax_sum.text(0.05, 0.97, "RISK PARITY SUMMARY",
                color=BB_ORANGE, fontsize=8, fontweight="bold",
                fontfamily="monospace", va="top")

    rows = [
        ("Port Vol (RP)",  f"{s['port_vol_rp']*100:.2f}%",  BB_ORANGE),
        ("Port Vol (EW)",  f"{s['port_vol_ew']*100:.2f}%",  BB_GREY),
        ("Vol Reduction",
         f"{(s['port_vol_ew']-s['port_vol_rp'])*100:.2f}%",
         BB_GREEN if s["port_vol_rp"] < s["port_vol_ew"] else BB_RED),
        ("Port Return",    f"{s['port_ret_rp']*100:.2f}%",  BB_WHITE),
        ("Sharpe (RP)",    f"{s['sharpe_rp']:.3f}",         BB_YELLOW),
        ("", "", ""),
    ]

    # Per-asset rows
    for i, ticker in enumerate(TICKERS):
        rows.append((
            f"{ticker} σ",
            f"{s['sigmas'][ticker]*100:.1f}%",
            STOCK_COLORS[ticker],
        ))

    y = 0.87
    for label, value, color in rows:
        if not label:
            ax_sum.axhline(y + 0.015, color=BB_BORDER2, linewidth=0.5,
                           xmin=0.03, xmax=0.97)
            y -= 0.04
            continue
        ax_sum.text(0.05, y, label, color=BB_GREY,  fontsize=7.5,
                    fontfamily="monospace", va="top")
        ax_sum.text(0.70, y, value, color=color, fontsize=8,
                    fontfamily="monospace", va="top", fontweight="bold",
                    ha="right")
        y -= 0.087

    # Status
    ax_sum.text(0.05, 0.03, s["status"], color=BB_GREY, fontsize=6.5,
                fontfamily="monospace", va="bottom")


# ─────────────────────────────────────────────────────────────────────────────
#  ANIMATION UPDATE  (called every second)
# ─────────────────────────────────────────────────────────────────────────────
FRAME_COUNT = [0]

def update(frame):
    FRAME_COUNT[0] += 1

    with state["lock"]:
        # Deep copy what we need so we don't hold the lock while drawing
        s = {
            "prices":       dict(state["prices"]),
            "prev_prices":  dict(state["prev_prices"]),
            "sigmas":       dict(state["sigmas"]),
            "cov":          state["cov"],
            "corr":         state["corr"],
            "weights_rp":   state["weights_rp"].copy(),
            "weights_ew":   state["weights_ew"].copy(),
            "risk_contribs": state["risk_contribs"].copy(),
            "port_vol_rp":  state["port_vol_rp"],
            "port_vol_ew":  state["port_vol_ew"],
            "port_ret_rp":  state["port_ret_rp"],
            "sharpe_rp":    state["sharpe_rp"],
            "last_full":    state["last_full"],
            "last_tick":    state["last_tick"],
            "status":       state["status"],
            "history": {
                "timestamps": list(state["history"]["timestamps"]),
                "port_vol":   list(state["history"]["port_vol"]),
                "weights":    {t: list(state["history"]["weights"][t])
                               for t in TICKERS},
                "risk_contrib": {t: list(state["history"]["risk_contrib"][t])
                                 for t in TICKERS},
            },
        }

    draw_header(s)
    draw_ticker_cards(s)
    draw_weight_bar(s)
    draw_risk_contrib(s)
    draw_vol_history(s)
    draw_summary(s)

    # Corr and history panels redraw every 10 frames (less intensive)
    if FRAME_COUNT[0] % 10 == 0:
        draw_corr(s)
        draw_weight_history(s)
        draw_rc_history(s)

    return []


# ─────────────────────────────────────────────────────────────────────────────
#  LAUNCH
# ─────────────────────────────────────────────────────────────────────────────
print("\nStarting background data thread...")
bg = threading.Thread(target=background_loop, daemon=True)
bg.start()

# Give the first fetch a moment to land
time.sleep(0.5)

print("\n" + "=" * 60)
print("  GCC Risk Parity  |  Live Dashboard")
print("  Updates: price tick every 10s  |  full recalc every 60s")
print("  Close the window to exit")
print("=" * 60 + "\n")

ani = animation.FuncAnimation(
    fig,
    update,
    interval=1000,      # redraw every 1 second
    blit=False,
    cache_frame_data=False,
)

plt.show()