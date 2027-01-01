"""Genera el informe: docs/index.html (página autónoma) y las figuras del README."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from . import ledger
from .config import DISPLAY, DOCS, REPORTS

LABELS = {"base": "Frecuencias históricas", "elo": "Elo", "forma": "Logit de forma", "dixon_coles": "Dixon-Coles",
          "media": "Media de los tres", "mercado": "Casas de apuestas"}
# Colores validados para daltonismo (azul = nuestra media, naranja = mercado); el resto, en gris
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {"media": "#257de0", "mercado": "#f47230"}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def collect() -> dict:
    rounds = [ledger.load_round(p.name) for p in ledger.round_dirs()]
    backtest_path = REPORTS / "backtest.json"
    teams = {t for r in rounds for m in r["matches"] for t in (m["home"], m["away"])}
    teams |= {r["pleno15"][k] for r in rounds if ledger.is_quiniela(r) for k in ("home", "away")}
    for r in rounds:
        season = ((r["forecasts"].get("dixon_coles") or {}).get("extras") or {}).get("season") or []
        teams |= {row["team"] for row in season}
    return {
        "generated_at": ledger._iso(ledger.now_utc()),
        "rounds": rounds,
        "names": {t: DISPLAY.get(t, t) for t in sorted(teams)},
        "verify": ledger.verify(),
        "leaderboard": ledger.cumulative_leaderboard(),
        "cobertura_bt": _json(REPORTS / "cobertura_backtest.json"),
        "backtest": json.loads(backtest_path.read_text(encoding="utf-8")) if backtest_path.exists() else None,
    }


def build_html(data: dict) -> str:
    template = resources.files("veredicto").joinpath("templates/report.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return template.replace("__DATA__", payload)


def figures(backtest: dict) -> list[Path]:
    """Dos PNG para el README: clasificación del backtest y curva de calibración."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = REPORTS / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": AXIS,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    written = []

    overall = backtest["overall"]
    order = sorted(overall, key=lambda m: -overall[m]["log_loss"])
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=160)
    for i, m in enumerate(order):
        v = overall[m]["log_loss"]
        ax.plot([v], [i], "o", ms=9, color=SERIES.get(m, MUTED), mec="white", mew=2, zorder=3)
        ax.annotate(f"{v:.3f}".replace(".", ","), (v, i), xytext=(10, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=11)
    ax.set_yticks(range(len(order)), [LABELS[m] for m in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    lo = min(v["log_loss"] for v in overall.values()) - 0.01
    hi = max(v["log_loss"] for v in overall.values()) + 0.02
    ax.set_xlim(lo, hi)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("log-loss medio (menos es mejor)")
    n_txt = f"{backtest['n_matches']:,}".replace(",", ".")
    ax.set_title(f"Backtest: {n_txt} partidos, 5 ligas, {backtest['seasons'][0]}-{backtest['seasons'][-1] + 1}",
                 loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    fig.tight_layout()
    path = out_dir / "backtest.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=160)
    ax.plot([0, 1], [0, 1], ls=(0, (6, 4)), lw=1.5, color=MUTED, zorder=1, label="Calibración perfecta")
    for m in ("mercado", "media"):
        rows = [r for r in backtest["calibration"][m] if r["n"] >= 30]
        ax.plot([r["predicted"] for r in rows], [r["observed"] for r in rows], "-o", lw=2, ms=7, color=SERIES[m],
                mec="white", mew=1.5, label=f"{LABELS[m]} (error medio {backtest['ece'][m] * 100:.1f} pt)".replace(".", ","), zorder=3)
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_xticks(ticks, [f"{int(t * 100)} %" for t in ticks])
    ax.set_yticks(ticks, [f"{int(t * 100)} %" for t in ticks])
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("probabilidad anunciada")
    ax.set_ylabel("frecuencia real")
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK, fontsize=10)
    ax.set_title("¿Cuando dice 70 %, pasa el 70 %?", loc="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "calibracion.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    written.append(path)
    return written


def build() -> list[Path]:
    data = collect()
    DOCS.mkdir(parents=True, exist_ok=True)
    page = DOCS / "index.html"
    with open(page, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_html(data))
    written = [page]
    if data["backtest"]:
        written += figures(data["backtest"])
    return written
