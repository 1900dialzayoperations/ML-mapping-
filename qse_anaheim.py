"""
QSE Anaheim — Qatar GCC Monte Carlo Simulation
================================================
Bloomberg-style desktop animation. Self-running, no browser needed.

Install:  pip install matplotlib numpy scipy yfinance
Run:      python qse_anaheim.py
"""

import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # opens a native desktop window
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.stats import norm
from scipy.stats import lognorm
import yfinance as yf
import threading
import time
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
#  BLOOMBERG COLOUR PALETTE
# ─────────────────────────────────────────────────────────────────────────────
BB_BG       = "#0a0a0a"   # near-black terminal background
BB_PANEL    = "#0f0f0f"   # slightly lighter panel bg
BB_BORDER   = "#1e1e1e"   # border / grid lines
BB_ORANGE   = "#ff6600"   # Bloomberg signature orange
BB_WHITE    = "#e8e8e8"   # primary text
BB_GREY     = "#6e6e6e"   # secondary text / muted
BB_GREEN    = "#00c805"   # positive / ITM
BB_RED      = "#ff3333"   # negative / OTM
BB_YELLOW   = "#ffcc00"   # mean path / highlight
BB_BLUE     = "#4da6ff"   # QNBK accent
BB_LBLUE    = "#00aaff"   # chart line accent

STOCK_COLORS = {
    "QNBK": "#4da6ff",
    "QEWS": "#00c805",
    "ORDS": "#ffcc00",
    "CBQK": "#ff6633",
}

STOCKS = {
    "QNBK": {"yahoo": "QNBK.QA", "name": "Qatar National Bank",     "K_off": 0.50},
    "QEWS": {"yahoo": "QEWS.QA", "name": "Qatar Elec & Water",      "K_off": 0.70},
    "ORDS": {"yahoo": "ORDS.QA", "name": "Ooredoo",                  "K_off": 0.40},
    "CBQK": {"yahoo": "CBQK.QA", "name": "Commercial Bank Qatar",   "K_off": 0.25},
}

FALLBACK   = {"QNBK": 17.80, "QEWS": 14.92, "ORDS": 13.20, "CBQK": 4.39}
FALLBACK_S = {"QNBK": 0.21,  "QEWS": 0.14,  "ORDS": 0.27,  "CBQK": 0.21}

# ─────────────────────────────────────────────────────────────────────────────
#  SIMULATION PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
N_PATHS   = 300    # total paths per stock
N_STEPS   = 120    # time steps
T         = 0.5    # 6-month maturity (years)
R         = 0.025  # Qatar risk-free rate
ANIM_STEP = 3      # steps revealed per frame (controls animation speed)

# ─────────────────────────────────────────────────────────────────────────────
#  LIVE PRICE FETCH
# ─────────────────────────────────────────────────────────────────────────────
market = {t: {"price": FALLBACK[t], "sigma": FALLBACK_S[t], "prev": FALLBACK[t]}
          for t in STOCKS}

def fetch_ticker(ticker):
    try:
        hist = yf.Ticker(STOCKS[ticker]["yahoo"]).history(period="6mo", interval="1d")
        if hist.empty:
            raise ValueError
        price = float(hist["Close"].iloc[-1])
        prev  = float(hist["Close"].iloc[-2]) if len(hist) > 1 else price
        rets  = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
        sigma = max(float(rets.std() * np.sqrt(252)), 0.05)
        market[ticker] = {"price": price, "sigma": sigma, "prev": prev}
        print(f"  ✓ {ticker}: QAR {price:.2f}  σ={sigma:.1%}")
    except Exception:
        print(f"  ✗ {ticker}: using fallback QAR {FALLBACK[ticker]:.2f}")

print("Fetching live Qatar Exchange prices...")
threads = [threading.Thread(target=fetch_ticker, args=(t,)) for t in STOCKS]
for th in threads: th.start()
for th in threads: th.join()

# ─────────────────────────────────────────────────────────────────────────────
#  MONTE CARLO ENGINE  (fully vectorised — all paths at once)
# ─────────────────────────────────────────────────────────────────────────────
def simulate_gbm(S0, K, sigma, n_paths=N_PATHS, n_steps=N_STEPS, T=T, r=R):
    rng = np.random.default_rng()
    dt  = T / n_steps
    Z   = rng.standard_normal((n_paths, n_steps))
    log_increments = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths      = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_increments, axis=1)], axis=1
    )
    paths    = S0 * np.exp(log_paths)
    terminal = paths[:, -1]
    payoffs  = np.maximum(terminal - K, 0)
    mc_price = np.exp(-r * T) * payoffs.mean()
    prob_itm = (terminal > K).mean()
    bs_price = black_scholes(S0, K, T, r, sigma)
    return paths, terminal, payoffs, mc_price, prob_itm, bs_price

def black_scholes(S, K, T, r, sig):
    if T <= 0 or sig <= 0:
        return max(S - K, 0.0)
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))

def hex_to_rgba(hex_color, alpha=1.0):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16)/255, int(h[2:4],16)/255, int(h[4:6],16)/255
    return (r, g, b, alpha)

# ─────────────────────────────────────────────────────────────────────────────
#  PRE-SIMULATE ALL FOUR STOCKS
# ─────────────────────────────────────────────────────────────────────────────
sims = {}
for ticker in STOCKS:
    d  = market[ticker]
    S0 = d["price"]
    K  = round(S0 + STOCKS[ticker]["K_off"], 2)
    sims[ticker] = simulate_gbm(S0, K, d["sigma"])
    print(f"  {ticker}: MC={sims[ticker][3]:.4f}  BS={sims[ticker][5]:.4f}  "
          f"ITM={sims[ticker][4]*100:.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
#  FIGURE SETUP — Bloomberg dark terminal style
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "monospace",
    "font.size":        9,
    "text.color":       BB_WHITE,
    "axes.facecolor":   BB_PANEL,
    "axes.edgecolor":   BB_BORDER,
    "axes.labelcolor":  BB_GREY,
    "axes.titlecolor":  BB_WHITE,
    "xtick.color":      BB_GREY,
    "ytick.color":      BB_GREY,
    "grid.color":       BB_BORDER,
    "grid.linewidth":   0.5,
    "figure.facecolor": BB_BG,
    "lines.linewidth":  1.0,
    "legend.framealpha": 0.0,
    "legend.labelcolor": BB_WHITE,
})

fig = plt.figure(figsize=(18, 10))
fig.patch.set_facecolor(BB_BG)
fig.canvas.manager.set_window_title("QSE · Qatar GCC Monte Carlo  |  Bloomberg Terminal")

# ── Grid layout ──────────────────────────────────────────────────────────────
# Top header strip + 4-panel grid below
gs_outer = gridspec.GridSpec(2, 1, figure=fig,
                              height_ratios=[0.06, 0.94], hspace=0.0)
gs_main  = gridspec.GridSpecFromSubplotSpec(
    2, 4, subplot_spec=gs_outer[1],
    hspace=0.42, wspace=0.28,
)
fig.subplots_adjust(left=0.05, right=0.97, top=0.92, bottom=0.07)


# Header bar (no axes, just text)
ax_hdr = fig.add_subplot(gs_outer[0])
ax_hdr.set_facecolor("#111111")
ax_hdr.set_xlim(0, 1); ax_hdr.set_ylim(0, 1)
ax_hdr.axis("off")

# ── Top row: 4 path-animation panels (one per stock) ─────────────────────────
path_axes = []
for col in range(4):
    ax = fig.add_subplot(gs_main[0, col])
    ax.set_facecolor(BB_PANEL)
    for spine in ax.spines.values():
        spine.set_edgecolor(BB_BORDER)
    ax.grid(True, axis="both", linestyle="--", alpha=0.4)
    path_axes.append(ax)

# ── Bottom row: stat panel + histogram + convergence + heatmap ───────────────
ax_stat = fig.add_subplot(gs_main[1, 0])
ax_hist = fig.add_subplot(gs_main[1, 1])
ax_conv = fig.add_subplot(gs_main[1, 2])
ax_heat = fig.add_subplot(gs_main[1, 3])

for ax in [ax_stat, ax_hist, ax_conv, ax_heat]:
    ax.set_facecolor(BB_PANEL)
    for spine in ax.spines.values():
        spine.set_edgecolor(BB_BORDER)

ax_stat.axis("off")

# ─────────────────────────────────────────────────────────────────────────────
#  DRAW HEADER BAR
# ─────────────────────────────────────────────────────────────────────────────
def draw_header():
    ax_hdr.clear()
    ax_hdr.set_facecolor("#0d0d0d")
    ax_hdr.set_xlim(0, 1); ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")

    # Title left
    ax_hdr.text(0.01, 0.55, "QSE", color=BB_ORANGE, fontsize=13,
                fontweight="bold", va="center", ha="left", fontfamily="monospace")
    ax_hdr.text(0.055, 0.55, "Qatar Stock Exchange  ·  GCC Monte Carlo Option Pricing",
                color=BB_WHITE, fontsize=9, va="center", ha="left", fontfamily="monospace")

    # Live ticker right side
    x = 0.40
    for ticker in STOCKS:
        d     = market[ticker]
        price = d["price"]
        prev  = d["prev"]
        chg   = price - prev
        pct   = chg / prev * 100 if prev else 0
        arrow = "▲" if chg >= 0 else "▼"
        col   = BB_GREEN if chg >= 0 else BB_RED
        clr   = STOCK_COLORS[ticker]

        ax_hdr.text(x, 0.70, ticker, color=clr, fontsize=8,
                    fontweight="bold", va="center", fontfamily="monospace")
        ax_hdr.text(x, 0.25, f"QAR {price:.2f}", color=BB_WHITE, fontsize=7.5,
                    va="center", fontfamily="monospace")
        ax_hdr.text(x + 0.075, 0.25, f"{arrow}{abs(pct):.2f}%", color=col,
                    fontsize=7.5, va="center", fontfamily="monospace")
        x += 0.155

    # Timestamp
    now = datetime.now().strftime("%d %b %Y  %H:%M:%S")
    ax_hdr.text(0.99, 0.55, now, color=BB_GREY, fontsize=7.5,
                va="center", ha="right", fontfamily="monospace")

draw_header()

# ─────────────────────────────────────────────────────────────────────────────
#  DRAW STATIC BOTTOM PANELS (once)
# ─────────────────────────────────────────────────────────────────────────────
TICKERS = list(STOCKS.keys())

def draw_stat_panel():
    ax_stat.clear()
    ax_stat.set_facecolor(BB_PANEL)
    ax_stat.axis("off")
    ax_stat.set_xlim(0, 1); ax_stat.set_ylim(0, 1)

    ax_stat.text(0.05, 0.96, "OPTION PRICING SUMMARY",
                 color=BB_ORANGE, fontsize=7.5, fontweight="bold",
                 fontfamily="monospace", va="top")

    row = 0.86
    headers = ["TICKER", "SPOT", "MC PRICE", "B-S PRICE", "PROB ITM"]
    xs      = [0.02, 0.22, 0.42, 0.62, 0.80]
    for hdr, x in zip(headers, xs):
        ax_stat.text(x, row, hdr, color=BB_GREY, fontsize=6.5,
                     fontfamily="monospace", va="top")

    # Divider
    ax_stat.axhline(row - 0.04, color=BB_BORDER, linewidth=0.8, xmin=0.02, xmax=0.98)
    row -= 0.10

    for ticker in TICKERS:
        d  = market[ticker]
        S0 = d["price"]
        K  = round(S0 + STOCKS[ticker]["K_off"], 2)
        _, _, _, mc, itm, bs = sims[ticker]
        clr = STOCK_COLORS[ticker]
        itm_col = BB_GREEN if itm > 0.5 else BB_RED

        vals = [ticker, f"{S0:.2f}", f"{mc:.4f}", f"{bs:.4f}", f"{itm*100:.1f}%"]
        cols = [clr, BB_WHITE, clr, BB_GREEN, itm_col]
        for val, col, x in zip(vals, cols, xs):
            ax_stat.text(x, row, val, color=col, fontsize=7,
                         fontfamily="monospace", va="top", fontweight="bold")
        row -= 0.13

    # Legend
    ax_stat.axhline(row + 0.06, color=BB_BORDER, linewidth=0.5, xmin=0.02, xmax=0.98)
    ax_stat.text(0.05, row - 0.01,
                 f"T = 6 months  |  r = {R*100:.1f}%  |  N = {N_PATHS} paths",
                 color=BB_GREY, fontsize=6.5, fontfamily="monospace", va="top")
    ax_stat.text(0.05, row - 0.10,
                 "Model: Geometric Brownian Motion\nσ from 6-month historical data",
                 color=BB_GREY, fontsize=6.5, fontfamily="monospace", va="top")


def draw_histogram():
    ax_hist.clear()
    ax_hist.set_facecolor(BB_PANEL)
    for spine in ax_hist.spines.values():
        spine.set_edgecolor(BB_BORDER)

    # Overlay all 4 stock distributions
    for ticker in TICKERS:
        clr = STOCK_COLORS[ticker]
        d   = market[ticker]
        S0  = d["price"]
        K   = round(S0 + STOCKS[ticker]["K_off"], 2)
        _, terminal, _, _, _, _ = sims[ticker]

        # Normalise so all stocks show on same scale
        normed = (terminal - terminal.mean()) / terminal.std()
        ax_hist.hist(normed, bins=40, alpha=0.35, color=clr, density=True,
                     label=ticker, edgecolor="none")

    # Standard normal overlay
    xs = np.linspace(-4, 4, 200)
    ax_hist.plot(xs, norm.pdf(xs), color=BB_YELLOW, linewidth=1.2,
                 linestyle="--", label="Normal fit", alpha=0.8)
    ax_hist.axvline(0, color=BB_ORANGE, linewidth=0.8, linestyle=":", alpha=0.8)

    ax_hist.set_xlabel("Normalised Terminal Price", fontsize=7, color=BB_GREY)
    ax_hist.set_ylabel("Density", fontsize=7, color=BB_GREY)
    ax_hist.set_title("Terminal Price Distribution", fontsize=8,
                      color=BB_WHITE, pad=4)
    ax_hist.legend(fontsize=6.5, ncol=2, loc="upper right")
    ax_hist.grid(True, linestyle="--", alpha=0.3)
    ax_hist.tick_params(labelsize=7)


def draw_convergence():
    ax_conv.clear()
    ax_conv.set_facecolor(BB_PANEL)
    for spine in ax_conv.spines.values():
        spine.set_edgecolor(BB_BORDER)

    for ticker in TICKERS:
        clr = STOCK_COLORS[ticker]
        d   = market[ticker]
        S0  = d["price"]
        K   = round(S0 + STOCKS[ticker]["K_off"], 2)
        _, _, payoffs, _, _, bs = sims[ticker]

        ns, prices = [], []
        for n in range(20, len(payoffs) + 1, 20):
            ns.append(n)
            prices.append(np.exp(-R * T) * payoffs[:n].mean())

        ax_conv.plot(ns, prices, color=clr, linewidth=1.2, alpha=0.85, label=ticker)
        ax_conv.axhline(bs, color=clr, linewidth=0.6, linestyle="--", alpha=0.5)

    ax_conv.set_xlabel("Number of Paths", fontsize=7, color=BB_GREY)
    ax_conv.set_ylabel("Call Price (QAR)", fontsize=7, color=BB_GREY)
    ax_conv.set_title("MC Convergence  ·  dashed = B-S Price", fontsize=8,
                      color=BB_WHITE, pad=4)
    ax_conv.legend(fontsize=6.5, ncol=2, loc="upper right")
    ax_conv.grid(True, linestyle="--", alpha=0.3)
    ax_conv.tick_params(labelsize=7)


def draw_heatmap():
    ax_heat.clear()
    ax_heat.set_facecolor(BB_PANEL)
    for spine in ax_heat.spines.values():
        spine.set_edgecolor(BB_BORDER)

    # Stack normalised paths from all 4 stocks side by side
    combined = []
    for ticker in TICKERS:
        paths, _, _, _, _, _ = sims[ticker]
        subset = paths[:25, :]                         # 25 paths each
        normed = (subset - subset.min()) / (subset.max() - subset.min() + 1e-10)
        combined.append(normed)

    grid = np.vstack(combined)                         # 100 × 121
    t_axis = np.linspace(0, T * 12, N_STEPS + 1)      # months

    im = ax_heat.imshow(
        grid, aspect="auto", origin="upper",
        extent=[t_axis[0], t_axis[-1], grid.shape[0], 0],
        cmap="inferno", vmin=0, vmax=1,
    )

    # Stock dividers
    for i, (y, ticker) in enumerate(zip([25, 50, 75], TICKERS[1:])):
        ax_heat.axhline(y, color=BB_BORDER, linewidth=1.0)

    # Stock labels on y axis
    for i, ticker in enumerate(TICKERS):
        ax_heat.text(-0.3, i * 25 + 12, ticker, color=STOCK_COLORS[ticker],
                     fontsize=6.5, fontfamily="monospace", va="center", ha="right",
                     transform=ax_heat.get_yaxis_transform())

    cb = plt.colorbar(im, ax=ax_heat, pad=0.02, fraction=0.04)
    cb.ax.tick_params(labelsize=6, colors=BB_GREY)
    cb.outline.set_edgecolor(BB_BORDER)

    ax_heat.set_xlabel("Time (months)", fontsize=7, color=BB_GREY)
    ax_heat.set_yticks([])
    ax_heat.set_title("GBM Path Heatmap  (normalised)", fontsize=8,
                      color=BB_WHITE, pad=4)
    ax_heat.tick_params(labelsize=7)


# Draw static panels once
draw_stat_panel()
draw_histogram()
draw_convergence()
draw_heatmap()

# ─────────────────────────────────────────────────────────────────────────────
#  ANIMATE PATHS — all 4 stocks simultaneously, paths grow left to right
# ─────────────────────────────────────────────────────────────────────────────
t_full = np.linspace(0, T * 12, N_STEPS + 1)   # time axis in months

# Pre-sort paths so ITM is plotted last (on top)
sorted_sims = {}
for i, ticker in enumerate(TICKERS):
    paths, terminal, payoffs, mc, itm, bs = sims[ticker]
    d  = market[ticker]
    S0 = d["price"]
    K  = round(S0 + STOCKS[ticker]["K_off"], 2)
    order = np.argsort(payoffs)   # OTM first, ITM last (brightest on top)
    sorted_sims[ticker] = {
        "paths": paths[order], "payoffs": payoffs[order],
        "terminal": terminal, "mc": mc, "bs": bs,
        "itm": itm, "S0": S0, "K": K, "sigma": d["sigma"],
        "color": STOCK_COLORS[ticker],
    }

# Initialise path line artists
path_line_artists = {ticker: [] for ticker in TICKERS}
mean_line_artists  = {}
strike_line_artists = {}

for i, ticker in enumerate(TICKERS):
    ax   = path_axes[i]
    clr  = STOCK_COLORS[ticker]
    sd   = sorted_sims[ticker]
    S0, K = sd["S0"], sd["K"]
    n_pay = sd["payoffs"]
    max_pay = n_pay.max() + 1e-10

    # Path lines (thin, drawn per-path)
    for j in range(N_PATHS):
        alpha  = 0.08 + 0.55 * (n_pay[j] / max_pay)
        r_c, g_c, b_c, _ = hex_to_rgba(clr)
        # OTM paths in grey, ITM paths in stock colour
        line_clr = (r_c, g_c, b_c, alpha) if n_pay[j] > 0 else (0.3, 0.3, 0.3, 0.06)
        ln, = ax.plot([], [], lw=0.5, color=line_clr, rasterized=True)
        path_line_artists[ticker].append(ln)

    # Mean path
    mean_ln, = ax.plot([], [], lw=2.0, color=BB_YELLOW, zorder=10,
                       label="Mean path")
    mean_line_artists[ticker] = mean_ln

    # Strike line (horizontal dashed)
    strike_ln = ax.axhline(K, color=BB_RED, linewidth=0.8,
                            linestyle="--", alpha=0.7, zorder=5)
    strike_line_artists[ticker] = strike_ln

    # Panel styling
    ax.set_xlim(0, T * 12)
    price_range = sd["paths"].max() - sd["paths"].min()
    ax.set_ylim(sd["paths"].min() - 0.05 * price_range,
                sd["paths"].max() + 0.05 * price_range)
    ax.set_title(f"{ticker}  ·  {STOCKS[ticker]['name']}", fontsize=8,
                 color=clr, pad=3, fontfamily="monospace")
    ax.set_xlabel("Time (months)", fontsize=6.5, color=BB_GREY)
    ax.set_ylabel("Price (QAR)",   fontsize=6.5, color=BB_GREY)
    ax.tick_params(labelsize=6.5)
    ax.grid(True, linestyle="--", alpha=0.25)

    # Annotation: K label
    ax.text(T * 12 * 0.01, K, f" K={K:.2f}", color=BB_RED,
            fontsize=6.5, va="bottom", fontfamily="monospace", zorder=6)

    # Stats annotation (top-left of panel)
    ax.text(0.02, 0.97,
            f"MC={sd['mc']:.3f}  BS={sd['bs']:.3f}\n"
            f"σ={sd['sigma']:.1%}  ITM={sd['itm']*100:.1f}%",
            transform=ax.transAxes, color=BB_WHITE, fontsize=6.2,
            va="top", fontfamily="monospace",
            bbox=dict(facecolor=BB_BG, edgecolor=BB_BORDER, pad=2, linewidth=0.5))

# ─────────────────────────────────────────────────────────────────────────────
#  ANIMATION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
TOTAL_FRAMES = (N_STEPS // ANIM_STEP) + 10   # +10 pause frames at end

def update(frame):
    # Loop: after all paths drawn, pause then restart
    step = min(frame * ANIM_STEP, N_STEPS)

    artists_changed = []
    for ticker in TICKERS:
        sd    = sorted_sims[ticker]
        paths = sd["paths"]
        t_sub = t_full[:step + 1]

        # Update each path line
        for j, ln in enumerate(path_line_artists[ticker]):
            ln.set_data(t_sub, paths[j, :step + 1])
            artists_changed.append(ln)

        # Update mean path
        mean = paths[:, :step + 1].mean(axis=0)
        mean_line_artists[ticker].set_data(t_sub, mean)
        artists_changed.append(mean_line_artists[ticker])

    return artists_changed


# ─────────────────────────────────────────────────────────────────────────────
#  ROLLING TITLE CLOCK  (updates header every second)
# ─────────────────────────────────────────────────────────────────────────────
last_clock = [time.time()]

def on_draw(event):
    now = time.time()
    if now - last_clock[0] > 1.0:
        draw_header()
        last_clock[0] = now

fig.canvas.mpl_connect("draw_event", on_draw)

# ─────────────────────────────────────────────────────────────────────────────
#  RUN ANIMATION
# ─────────────────────────────────────────────────────────────────────────────
ani = animation.FuncAnimation(
    fig,
    update,
    frames=TOTAL_FRAMES,
    interval=30,           # ms between frames — 30 ms ≈ 33 fps, very smooth
    blit=True,
    repeat=True,           # loops forever
    repeat_delay=1500,     # 1.5 s pause before restarting
)

print("\n" + "=" * 60)
print("  QSE Anaheim  |  Bloomberg-style Monte Carlo")
print("  Window opening now — animation runs automatically")
print("  Close the window to exit")
print("=" * 60 + "\n")

plt.tight_layout(rect=[0, 0, 1, 1])
plt.show()