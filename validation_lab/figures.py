"""Reproducible diagnostics for the offline demo. SVG only, no plotting backend."""

import numpy as np

from validation_lab.selection import evaluate_selection
from validation_lab.validation import _circular_indices, _sharpe

INK, BLUE, GREEN, AMBER = "#172b42", "#1559ad", "#007663", "#a54808"
GRID, SUB = "#d5dfe9", "#435971"


class Figure:
    def __init__(self, title, seed, height=486):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
            f'viewBox="0 0 960 {height}" role="img"><title>{title}</title>',
            f'<rect width="960" height="{height}" fill="#fff" rx="8"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.rect(26, 24, 5, 56, "#ef8f22")
        self.label(45, 39, f"STOCK AGENT    /    SYNTHETIC DATA    /    SEED {seed}", 16, SUB, 700)
        self.label(44, 78, title, 30, INK, 700)

    def rect(self, x, y, w, h, color):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" '
                          f'height="{h:.1f}" fill="{color}"/>')

    def label(self, x, y, value, size=18, color=INK, weight=400, align="start"):
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
                          f'font-weight="{weight}" text-anchor="{align}">{value}</text>')

    def line(self, points, color, width=2):
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                          f'stroke-width="{width}" stroke-linejoin="round"/>')

    def svg(self):
        return "\n".join([*self.parts, "</g></svg>", ""])


def uncertainty(report, tables):
    fig = Figure("What changes when the same history is resampled?", report["seed"])
    pnl = tables["round_trips"].pnl.to_numpy()
    rng = np.random.default_rng(report["seed"])
    paths = np.array([rng.permutation(pnl).cumsum() for _ in range(1000)])
    low, mid, high = np.percentile(paths, [5, 50, 95], axis=0) / 1000
    observed = pnl.cumsum() / 1000
    curves = np.column_stack([np.zeros(4), np.array([low, mid, high, observed])])
    bottom, top = np.floor(curves.min()), np.ceil(curves.max())
    xs = np.linspace(86, 455, curves.shape[1])
    ys = 360 - 188 * (curves - bottom) / max(1, top - bottom)
    fig.label(29, 128, "Cumulative ledger P&amp;L ($k)", 21, BLUE, 700)
    fig.label(29, 153, "1,000 random orderings of the same outcomes", 17, SUB)
    for value in [bottom, 0, top]:
        y = 360 - 188 * (value - bottom) / max(1, top - bottom)
        fig.rect(86, y, 369, 1, GRID)
        fig.label(76, y + 6, f"{value:.0f}", 16, SUB, align="end")
    for x, lo, hi in zip(xs, ys[0], ys[2]):
        fig.rect(x, hi, 371 / len(pnl), lo - hi, "#c2ddfc")
    fig.line(zip(xs, ys[1]), BLUE)
    fig.line(zip(xs, ys[3]), AMBER, 2.5)
    fig.label(86, 387, "0", 16, SUB)
    fig.label(455, 387, f"{len(pnl)} ledger entries", 16, SUB, align="end")
    fig.label(29, 426, "Recorded order", 18, AMBER, 700)
    fig.label(187, 426, "Median and 5–95% band", 18, BLUE, 700)
    fig.label(29, 458, "The last value is fixed by construction.", 18, SUB)

    ci = report["diagnostics"]["block_bootstrap"]
    size = ci["block_size"]
    ret = tables["equity"].net_return.to_numpy()
    n = len(ret)
    rng = np.random.default_rng(42)  # Same default as block_bootstrap_sharpe_ci.
    samples = []
    for _ in range(ci["n_bootstrap"]):
        starts = rng.integers(0, n, size=(n + size - 1) // size)
        samples.append(_sharpe(ret[_circular_indices(starts, size, n)], 252))
    if not np.allclose(np.percentile(samples, [2.5, 97.5]),
                       [ci["ci_lower"], ci["ci_upper"]], atol=0.00006):
        raise ValueError("Bootstrap figure and report disagree")
    counts, edges = np.histogram(samples, bins=26)
    fig.rect(481, 110, 1, 352, GRID)
    fig.label(510, 128, "Annualized Sharpe", 21, GREEN, 700)
    fig.label(510, 153, f'{len(samples):,} resamples in {size}-day blocks', 17, SUB)
    for j, count in enumerate(counts):
        h = 182 * count / max(counts)
        fig.rect(520 + j * 15, 360 - h, 13, h, GREEN)
    if edges[0] < 0 < edges[-1]:
        zero = 520 - 390 * edges[0] / (edges[-1] - edges[0])
        fig.rect(zero, 173, 2, 189, INK)
        fig.label(zero, 387, "0", 16, SUB, align="middle")
    for x, v in [(520, edges[0]), (910, edges[-1])]:
        fig.label(x, 387, f"{v:.1f}", 16, SUB, align="middle")
    fig.label(510, 426, f'95% interval   [{ci["ci_lower"]:.3f}, {ci["ci_upper"]:+.3f}]', 19, GREEN, 700)
    fig.label(510, 458, "Fixed portfolio · next-open returns", 18, SUB)
    return fig.svg()


def sensitivity(report):
    fig = Figure("How sensitive is the fixed portfolio?", report["seed"])
    data = report["diagnostics"]
    cells = {(c["transaction_bps"], c["slippage_bps"]): c["net_sharpe"]
             for c in data["cost_stress"]["cells"] if c["impact_coef"] == 0}
    lo, hi = min(cells.values()), max(cells.values())
    fig.label(28, 128, "Execution costs", 22, BLUE, 700)
    fig.label(28, 158, "Net Sharpe with impact disabled", 18, SUB)
    fig.label(28, 201, "Fee", 17, SUB)
    for j, slip in enumerate(sorted({s for f, s in cells})):
        fig.label(144 + j * 90, 201, f"{slip:g}", 18, SUB, 700, "middle")
        for i, fee in enumerate(sorted({f for f, s in cells})):
            y = 214 + 45 * i
            if j == 0:
                fig.label(46, y + 27, f"{fee:g}", 18, SUB, 700, "middle")
            v = cells[fee, slip]
            color = ["#e7f3fe", "#bfdcff", "#88b3e8", "#3369a9", "#12477c"][
                round(4 * (hi - v) / max(hi - lo, 1e-9))]
            fig.rect(101 + j * 90, y, 86, 41, color)
            fg = "#fff" if color in {"#3369a9", "#12477c"} else INK
            fig.label(144 + j * 90, y + 27, f"{v:.3f}", 18, fg, 700, "middle")
    fig.label(28, 430, "Rows · transaction fee (bp)", 18, SUB)
    fig.label(28, 458, "Columns · slippage (bp)", 18, SUB)
    fig.rect(481, 110, 1, 352, GRID)
    fig.label(510, 128, "Benchmark volatility", 22, GREEN, 700)
    fig.label(510, 158, "Annualized Sharpe with modeled impact", 18, SUB)
    vol = data["regimes"]["vol"]
    values = [vol["low_vol"], vol["high_vol"]]
    extent = max(0.01, *(abs(v["sharpe"]) for v in values))
    fig.rect(709, 185, 2, 208, GRID)
    for i, v in enumerate(values):
        y = 220 + i * 111
        score = v["sharpe"]
        w = 180 * score / extent
        color = GREEN if score >= 0 else AMBER
        fig.label(510, y, ["Low", "High"][i] + f' · {v["n_bars"]} bars', 18, SUB)
        fig.label(914, y, f"{score:+.3f}", 20, color, 700, "end")
        fig.rect(710 + min(0, w), y + 15, abs(w), 28, color)
    fig.label(710, 405, "0", 16, SUB, align="middle")
    fig.label(510, 437, "Full-sample volatility groups describe", 18, SUB)
    fig.label(510, 461, "past returns. They use future information.", 18, SUB)
    return fig.svg()


def search_curve(report, tables):
    """Rerun selection for each prefix of a fixed, pre-existing column order."""
    panel = tables["candidates"]
    fig = Figure("How much does a wider search buy?", report["seed"])
    fig.label(28, 122, "Median annualized Sharpe over five expanding windows", 20, SUB)
    pairs = []
    for n in range(2, len(panel.columns) + 1):
        folds = evaluate_selection(panel.iloc[:, :n])["folds"]
        pairs.append([np.median([row[key] for row in folds])
                      for key in ("train_sharpe", "sharpe")])
    values = np.array(pairs)
    low = min(-0.25, np.floor(values.min() * 4) / 4)
    high = max(0.25, np.ceil(values.max() * 4) / 4)
    xs = np.linspace(111, 866, len(pairs))

    def to_y(v):
        return 350 - 177 * (v - low) / (high - low)

    for v in [low, 0, high]:
        y = to_y(v)
        fig.rect(99, y, 792, 1.5, SUB if v == 0 else GRID)
        fig.label(84, y + 5, f"{v:g}", 17, SUB, align="end")
    for j, color in enumerate([BLUE, AMBER]):
        coords = list(zip(xs, to_y(values[:, j])))
        fig.line(coords, color, 3)
        for x, y in coords:
            fig.rect(x - 4, y - 4, 8, 8, color)
    for n, x in enumerate(xs, 2):
        fig.label(x, 382, str(n), 18, INK, 700, "middle")
    fig.label(480, 410, "Number of portfolios searched in fixed order", 18, SUB, 400, "middle")
    for j, (name, color) in enumerate([("Training", BLUE), ("Held out", AMBER)]):
        fig.label(30 + 330 * j, 456, f"{name} at 8   {values[-1, j]:+.3f}", 21, color, 700)
    return fig.svg()


def render_figures(report, tables):
    return {"uncertainty.svg": uncertainty(report, tables),
            "sensitivity.svg": sensitivity(report),
            "search.svg": search_curve(report, tables)}
