"""Render a standalone SVG directly from the selection report."""

from html import escape


def render(selection: dict) -> str:
    folds = selection["folds"]
    extent = max(1, max(abs(row[k]) for row in folds for k in ("train_sharpe", "sharpe")))
    scale = 295 / extent
    bottom = 105 + len(folds) * 64
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {bottom}" role="img">',
        '<title>Annualized Sharpe by training and test window on synthetic data</title>',
        '<rect width="100%" height="100%" rx="14" fill="#102535"/>',
        '<g font-family="system-ui, sans-serif" fill="#f1f6f9">',
        '<text x="24" y="35" font-size="21" font-weight="600">Selection under replay</text>',
        '<text x="24" y="59" font-size="14">Annualized Sharpe · synthetic daily returns</text>',
        '<text x="585" y="35" fill="#8fbbff">■ Training</text>',
        '<text x="700" y="35" fill="#62dec7">■ Held out</text>',
        f'<path d="M480 87V{bottom-16}" stroke="#a8bac8"/>',
        '<text x="480" y="79" font-size="13" text-anchor="middle">0</text>',
    ]
    for i, row in enumerate(folds):
        y = 97 + i * 64
        name = escape(str(row["candidate"]))
        elements.append(f'<text x="24" y="{y+22}" font-size="15">F{i+1} · {name}</text>')
        for offset, key, color in [(0, "train_sharpe", "#8fbbff"), (22, "sharpe", "#62dec7")]:
            value = row[key]
            length = value * scale
            x = 480 + min(length, 0)
            end = 480 + length + (6 if value >= 0 else -6)
            align = "start" if value >= 0 else "end"
            elements.extend([
                f'<rect x="{x:.2f}" y="{y+offset}" width="{abs(length):.2f}" '
                f'height="15" rx="3" fill="{color}"/>',
                f'<text x="{end:.2f}" y="{y+offset+13}" font-size="14" '
                f'text-anchor="{align}">{value:+.2f}</text>',
            ])
    return "\n".join(elements + ["</g></svg>"]) + "\n"
