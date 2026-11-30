"""Generate SVG banner, architecture diagram, 1280x640 social card, and report chart."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
ASSETS_DIR = REPO_ROOT / "assets"
SHOTS_DIR = DOCS_DIR / "screenshots"
TMPL_DIR = REPO_ROOT / "tools" / "templates"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _fonts() -> tuple:
    base = "/usr/share/fonts/truetype/dejavu"
    try:
        return (
            ImageFont.truetype(f"{base}/DejaVuSans-Bold.ttf", 52),
            ImageFont.truetype(f"{base}/DejaVuSans.ttf", 24),
            ImageFont.truetype(f"{base}/DejaVuSans.ttf", 20),
            ImageFont.truetype(f"{base}/DejaVuSans-Bold.ttf", 31),
            ImageFont.truetype(f"{base}/DejaVuSans-Bold.ttf", 14),
        )
    except OSError:
        d = ImageFont.load_default()
        return (d, d, d, d, d)


def write_social_preview(m: dict) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1280, 640), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 1280, 12], fill=(251, 191, 36))
    draw.rounded_rectangle([40, 44, 1240, 596], radius=18, outline=(51, 65, 85), width=2)

    f_title, f_sub, f_body, f_stat, f_lbl = _fonts()
    draw.text(
        (84, 86),
        "jayanthkodamachili / forecast-cost-crossover",
        fill=(148, 163, 184),
        font=f_lbl,
    )
    draw.text((84, 124), "forecast-cost-crossover", fill=(251, 191, 36), font=f_title)
    draw.text(
        (84, 204),
        "Symmetric error metrics (MAPE/RMSE) treat over- and under-forecasting",
        fill=(226, 232, 240),
        font=f_sub,
    )
    draw.text(
        (84, 238),
        "identically, hiding when a less accurate quantile model saves dollars.",
        fill=(226, 232, 240),
        font=f_sub,
    )

    cards = [
        ("WAPE PENALTY", f"+{m['wape_delta_pp']:.2f} pp worse", (248, 113, 113)),
        ("180-DAY NET SAVINGS", f"${m['net_cost_savings_usd']:,.2f}", (52, 211, 153)),
        (
            "DEAD ZONE (RATIO 1.3)",
            f"{m['dead_zone_losing_skus']} / {m['total_skus']} SKUs lose",
            (251, 191, 36),
        ),
        (
            "VERIFIED SUITE",
            f"{m['tests_total']} tests | {m['coverage_line_pct']:.1f}%",
            (56, 189, 248),
        ),
    ]
    card_w, gap, start_x, y0 = 262, 20, 84, 330
    for idx, (lbl, val, accent) in enumerate(cards):
        x0 = start_x + idx * (card_w + gap)
        draw.rounded_rectangle(
            [x0, y0, x0 + card_w, y0 + 148],
            radius=12,
            fill=(30, 41, 59),
            outline=accent,
            width=2,
        )
        draw.text((x0 + 16, y0 + 22), lbl, fill=(148, 163, 184), font=f_lbl)
        draw.text((x0 + 16, y0 + 70), val, fill=accent, font=f_stat)

    draw.text(
        (84, 526),
        "Offline SQL cost matrix + Ridge mean vs. Newsvendor Q* residual calibration (72,000 rows)",
        fill=(148, 163, 184),
        font=f_body,
    )
    img.save(ASSETS_DIR / "social-preview.png")


def write_chart(m: dict, e2: dict, e3: dict) -> None:
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    ax1 = axes[0]
    sweep = e2["sweep"]
    xs = [r["cost_ratio"] for r in sweep]
    ys = [r["savings_pct"] for r in sweep]
    ax1.plot(xs, ys, marker="o", color="#d97706", linewidth=2.2)
    ax1.axvline(e2["dead_zone_ratio"], color="#dc2626", linestyle="--", linewidth=1.2)
    ax1.set_xscale("log")
    ax1.set_title("Cost Savings (%) vs. Underage/Overage Ratio (Log Scale)", fontsize=10.5)
    ax1.set_xlabel("Cost Ratio c_u / c_o (Dead Zone at 1.3)", fontsize=10)
    ax1.set_ylabel("Total Cost Reduction (%)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = axes[1]
    archs = [r["archetype"].replace("_", "\n") for r in e3["by_archetype"]]
    vals = [r["net_savings_usd"] / 1000.0 for r in e3["by_archetype"]]
    bars = ax2.bar(archs, vals, color=["#059669", "#64748b", "#0284c7", "#d97706"], width=0.55)
    ax2.set_title("180-Day Net Savings by Economic Archetype", fontsize=10.5)
    ax2.set_ylabel("Net Savings ($ Thousands)", fontsize=10)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    for bar, v in zip(bars, vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 4.0,
            f"${v:.1f}k",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        f"forecast-cost-crossover: WAPE +{m['wape_delta_pp']:.2f} pp worse, "
        f"yet Net Savings ${m['net_cost_savings_usd']:,.2f} ({m['cost_reduction_pct']}%)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(SHOTS_DIR / "crossover_overview.png")
    plt.close(fig)

    manifest = {
        "screenshots": [
            {
                "file": "docs/screenshots/crossover_overview.png",
                "source_data": [
                    "docs/metrics.json",
                    "docs/experiments/exp2_cost_ratio_crossover.json",
                    "docs/experiments/exp3_tier_and_archetype_breakdown.json",
                ],
                "legible_light_background": True,
            }
        ]
    }
    (SHOTS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    shutil.copyfile(TMPL_DIR / "banner.svg", DOCS_DIR / "banner.svg")
    shutil.copyfile(TMPL_DIR / "architecture.svg", DOCS_DIR / "architecture.svg")
    m = _load(DOCS_DIR / "metrics.json")["metrics"]
    e2 = _load(DOCS_DIR / "experiments" / "exp2_cost_ratio_crossover.json")
    e3 = _load(DOCS_DIR / "experiments" / "exp3_tier_and_archetype_breakdown.json")
    write_social_preview(m)
    write_chart(m, e2, e3)
    print("[render_diagrams] Generated banner, architecture, social-preview, and crossover chart")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
