"""El libro de pronósticos: sellar antes, puntuar después.

Cada ronda es una carpeta `ledger/<id>/` con:
    round.json               los partidos y su hora de inicio
    forecasts/<nombre>.json  las probabilidades de cada pronosticador
    seal.json                el SHA-256 de cada fichero y un hash encadenado con la ronda anterior
    verdict.json / .md       la puntuación, cuando ya hay resultados

Una ronda de La Quiniela (`kind: "quiniela"`) mezcla Primera y Segunda: cada partido lleva su
liga y su número en el boleto, y el pleno al 15 va aparte porque no es un 1X2 sino un marcador.

La prueba de que nadie tocó los pronósticos después del partido es doble:
el hash guardado en `seal.json` y la fecha del commit en GitHub, que es anterior
al primer partido. Un pronosticador solo puede añadirse a una ronda mientras
ninguno de sus partidos haya empezado.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import scoring
from .config import LEDGER
from .data import outcome, season_of

MIN_PROB = 0.01  # nadie puede decir 0 %: un 0 % que ocurre daría una penalización infinita


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def match_id(home: str, away: str) -> str:
    return f"{home}__{away}"


def sha256_file(path: Path) -> str:
    # Se normalizan los saltos de línea: en Windows, git puede convertir LF en CRLF al descargar el repo
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def round_dirs(ledger: Path = LEDGER) -> list[Path]:
    """Las rondas, en el orden en que se crearon: así la cadena de hashes no depende del nombre."""
    if not ledger.exists():
        return []
    dirs = [p for p in ledger.iterdir() if (p / "round.json").exists()]
    return sorted(dirs, key=lambda p: (_read_json(p / "round.json").get("created_at", ""), p.name))


def is_quiniela(info: dict) -> bool:
    return info.get("kind") == "quiniela"


# --------------------------------------------------------------------------- sellar
def create_round(round_id: str, league: str, title: str, fixtures: pd.DataFrame, ledger: Path = LEDGER,
                 extra: dict | None = None, now: datetime | None = None) -> Path:
    """Crea la ronda con sus partidos. `fixtures` necesita home, away y kickoff_utc.

    Si `fixtures` trae la columna `n` (posición en el boleto de La Quiniela), cada partido guarda
    también su liga y su número, y se ordenan por él. `extra` añade campos a la ronda.
    """
    path = ledger / round_id
    if (path / "round.json").exists():
        raise FileExistsError(f"La ronda {round_id} ya existe: un sello no se reescribe.")
    if fixtures.kickoff_utc.isna().any():
        raise ValueError("Todos los partidos necesitan hora de inicio (kickoff_utc) para poder sellar.")
    matches = [{"id": match_id(h, a), "home": h, "away": a, "kickoff_utc": ko}
               for h, a, ko in zip(fixtures.home, fixtures.away, fixtures.kickoff_utc)]
    if "n" in fixtures.columns:
        for m, lg, n in zip(matches, fixtures.league, fixtures.n):
            m["league"], m["n"] = lg, int(n)
        matches.sort(key=lambda m: m["n"])
    else:
        matches.sort(key=lambda m: (m["kickoff_utc"], m["home"]))
    _write_json(path / "round.json", {"id": round_id, "league": league, "title": title,
                                      "created_at": _iso(now or now_utc()), "matches": matches, **(extra or {})})
    return path


def validate_probs(round_info: dict, probs: dict) -> dict:
    """Comprueba que hay tres probabilidades válidas por partido y las normaliza."""
    ids = [m["id"] for m in round_info["matches"]]
    missing = [i for i in ids if i not in probs]
    extra = [i for i in probs if i not in ids]
    if missing or extra:
        raise ValueError(f"Partidos que faltan: {missing}; partidos que sobran: {extra}")
    clean = {}
    for i in ids:
        p = np.asarray(probs[i], dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all() or (p <= 0).any():
            raise ValueError(f"{i}: hacen falta tres probabilidades positivas [local, empate, visitante]")
        if abs(p.sum() - 1) > 0.02 and abs(p.sum() - 100) > 2:
            raise ValueError(f"{i}: las probabilidades deben sumar 1 (o 100); suman {p.sum():.3f}")
        p = np.clip(p / p.sum(), MIN_PROB, None)
        clean[i] = [round(float(v), 6) for v in p / p.sum()]
    return clean


def add_forecast(round_id: str, name: str, probs: dict, kind: str = "modelo", note: str = "",
                 extras: dict | None = None, ledger: Path = LEDGER, now: datetime | None = None) -> Path:
    """Añade un pronosticador a la ronda y actualiza el sello. Falla si algún partido ya empezó."""
    path = ledger / round_id
    info = _read_json(path / "round.json")
    now = now or now_utc()
    first = min(_parse(m["kickoff_utc"]) for m in info["matches"])
    if now >= first:
        raise PermissionError(
            f"La ronda {round_id} empezó el {_iso(first)}: ya no se admiten pronósticos (ahora es {_iso(now)}).")
    target = path / "forecasts" / f"{name}.json"
    if target.exists():
        raise FileExistsError(f"{name} ya está sellado en {round_id}: un pronóstico no se reescribe.")
    doc = {"forecaster": name, "kind": kind, "note": note, "sealed_at": _iso(now),
           "probs": validate_probs(info, probs)}
    if extras:
        doc["extras"] = extras
    _write_json(target, doc)
    _reseal(path, ledger, now)
    return target


def _reseal(path: Path, ledger: Path, now: datetime) -> None:
    files = {"round.json": sha256_file(path / "round.json")}
    for f in sorted((path / "forecasts").glob("*.json")):
        files[f"forecasts/{f.name}"] = sha256_file(f)
    order = round_dirs(ledger)
    previous = [p for p in order[:order.index(path)] if (p / "seal.json").exists()]
    prev_hash = _read_json(previous[-1] / "seal.json")["chain_hash"] if previous else "0" * 64
    body = json.dumps(files, sort_keys=True) + prev_hash
    _write_json(path / "seal.json", {"files": files, "previous_chain_hash": prev_hash,
                                     "chain_hash": hashlib.sha256(body.encode()).hexdigest(),
                                     "sealed_at": _iso(now)})


def verify(ledger: Path = LEDGER) -> list[dict]:
    """Recalcula todos los hashes. Devuelve una fila por ronda con `ok` y los problemas."""
    report, prev_hash = [], "0" * 64
    for path in round_dirs(ledger):
        problems = []
        seal_path = path / "seal.json"
        if not seal_path.exists():
            report.append({"round": path.name, "ok": False, "problems": ["sin sello"]})
            continue
        seal = _read_json(seal_path)
        for rel, digest in seal["files"].items():
            f = path / rel
            if not f.exists():
                problems.append(f"falta {rel}")
            elif sha256_file(f) != digest:
                problems.append(f"{rel} ha cambiado después del sello")
        on_disk = {f"forecasts/{f.name}" for f in (path / "forecasts").glob("*.json")}
        for rel in sorted(on_disk - set(seal["files"])):
            problems.append(f"{rel} no está en el sello")
        body = json.dumps(seal["files"], sort_keys=True) + seal["previous_chain_hash"]
        if hashlib.sha256(body.encode()).hexdigest() != seal["chain_hash"]:
            problems.append("el hash encadenado no cuadra")
        if seal["previous_chain_hash"] != prev_hash:
            problems.append("la cadena con la ronda anterior está rota")
        prev_hash = seal["chain_hash"]
        report.append({"round": path.name, "ok": not problems, "problems": problems,
                       "chain_hash": seal["chain_hash"], "sealed_at": seal["sealed_at"]})
    return report


# --------------------------------------------------------------------------- leer y puntuar
def load_round(round_id: str, ledger: Path = LEDGER) -> dict:
    path = ledger / round_id
    info = _read_json(path / "round.json")
    info["forecasts"] = {f.stem: _read_json(f) for f in sorted((path / "forecasts").glob("*.json"))}
    info["seal"] = _read_json(path / "seal.json") if (path / "seal.json").exists() else None
    info["verdict"] = _read_json(path / "verdict.json") if (path / "verdict.json").exists() else None
    return info


def score_round(round_id: str, matches: pd.DataFrame, ledger: Path = LEDGER) -> dict | None:
    """Puntúa la ronda con los partidos ya jugados. Devuelve None si aún no hay ninguno."""
    info = load_round(round_id, ledger)
    # el mismo cruce se repite cada temporada: solo valen los resultados de la temporada de la ronda
    season = season_of(info["matches"][0]["kickoff_utc"][:10])
    lg = matches[(matches.season == season) & matches.hg.notna()]
    results = {(l, match_id(h, a)): (int(x), int(y)) for l, h, a, x, y in zip(lg.league, lg.home, lg.away, lg.hg, lg.ag)}

    def key(m):  # en La Quiniela cada partido lleva su liga; en una ronda normal, la de la ronda
        return (m.get("league", info["league"]), m["id"])

    done = [m for m in info["matches"] if key(m) in results]
    if not done:
        return None
    ids = [m["id"] for m in done]
    hg = np.array([results[key(m)][0] for m in done])
    ag = np.array([results[key(m)][1] for m in done])
    y = outcome(hg, ag)
    board = []
    for name, fc in info["forecasts"].items():
        P = np.array([fc["probs"][i] for i in ids])
        row = {"forecaster": name, "kind": fc["kind"], **scoring.summary(P, y),
               "hits": int((P.argmax(axis=1) == y).sum())}
        board.append(row)
    board.sort(key=lambda r: r["log_loss"])
    verdict = {
        "round": round_id, "scored_matches": len(ids), "total_matches": len(info["matches"]),
        "complete": len(ids) == len(info["matches"]),
        "results": [{"id": i, "home": m["home"], "away": m["away"], "hg": int(a), "ag": int(b),
                     "outcome": "1X2"[int(o)]} for i, m, a, b, o in zip(ids, done, hg, ag, y)],
        "leaderboard": board,
    }
    bands = {}
    for name, fc in info["forecasts"].items():
        ex = (fc.get("extras") or {}).get("bands")
        if ex and verdict["complete"]:
            actual = {"total_goals": int((hg + ag).sum()), "home_wins": int((hg > ag).sum()),
                      "draws": int((hg == ag).sum()), "away_wins": int((hg < ag).sum()),
                      "over_2_5": int(((hg + ag) > 2).sum())}
            bands[name] = [{"quantity": k, "p05": ex[k]["p05"], "p95": ex[k]["p95"], "actual": v,
                            "inside": bool(ex[k]["p05"] <= v <= ex[k]["p95"])} for k, v in actual.items()]
    if bands:
        verdict["bands"] = bands
    if is_quiniela(info):
        from .quiniela import score_quiniela
        verdict["quiniela"] = score_quiniela(info, verdict, results)
    path = ledger / round_id
    _write_json(path / "verdict.json", verdict)
    with open(path / "verdict.md", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(verdict_markdown(info, verdict))
    return verdict


def verdict_markdown(info: dict, verdict: dict) -> str:
    lines = [f"# Veredicto · {info['title']}", "",
             f"Partidos puntuados: {verdict['scored_matches']} de {verdict['total_matches']}.", "",
             "| # | Pronosticador | Tipo | Log-loss | Brier | RPS | Aciertos |", "|---|---|---|---|---|---|---|"]
    for k, r in enumerate(verdict["leaderboard"], 1):
        lines.append(f"| {k} | {r['forecaster']} | {r['kind']} | {r['log_loss']:.4f} | {r['brier']:.4f} | "
                     f"{r['rps']:.4f} | {r['hits']}/{r['n']} |")
    lines += ["", "Menos es mejor en log-loss, Brier y RPS. Con tan pocos partidos el orden es sobre todo azar: "
              "lo que cuenta es la clasificación acumulada.", ""]
    q = verdict.get("quiniela")
    if q:
        lines += ["## La Quiniela: aciertos de la columna de cada uno", "",
                  "| Pronosticador | Columna | Aciertos | Pleno al 15 | Categoría |", "|---|---|---|---|---|"]
        for r in q["board"]:
            pleno = "–" if r.get("pleno_pick") is None else f"{r['pleno_pick']} ({'sí' if r.get('pleno_hit') else 'no'})"
            lines.append(f"| {r['forecaster']} | {r['column']} | {r['hits']}/{r['n']} | {pleno} | {r['category']} |")
        if q.get("pleno_result"):
            lines += ["", f"Pleno al 15: {q['pleno_result']}."]
        lines.append("")
    for name, rows in (verdict.get("bands") or {}).items():
        inside = sum(r["inside"] for r in rows)
        lines += [f"## Bandas del 90 % de {name}: {inside} de {len(rows)} dentro", "",
                  "| Magnitud | Banda | Real | ¿Dentro? |", "|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['quantity']} | {r['p05']:.0f} – {r['p95']:.0f} | {r['actual']} | {'sí' if r['inside'] else 'no'} |")
        lines.append("")
    return "\n".join(lines)


def cumulative_leaderboard(ledger: Path = LEDGER, quiniela: bool = False) -> list[dict]:
    """Suma todas las rondas puntuadas: media ponderada por nº de partidos.

    Las rondas de La Quiniela repiten partidos de las rondas de liga, así que llevan su propia
    clasificación (`quiniela=True`) y no entran en la general.
    """
    acc: dict[str, dict] = {}
    for path in round_dirs(ledger):
        vp = path / "verdict.json"
        if not vp.exists() or is_quiniela(_read_json(path / "round.json")) != quiniela:
            continue
        for r in _read_json(vp)["leaderboard"]:
            a = acc.setdefault(r["forecaster"], {"forecaster": r["forecaster"], "kind": r["kind"], "n": 0,
                                                 "rounds": 0, "log_loss": 0.0, "brier": 0.0, "rps": 0.0, "hits": 0})
            for k in ("log_loss", "brier", "rps"):
                a[k] += r[k] * r["n"]
            a["n"] += r["n"]; a["hits"] += r["hits"]; a["rounds"] += 1
    out = []
    for a in acc.values():
        for k in ("log_loss", "brier", "rps"):
            a[k] /= a["n"]
        out.append(a)
    return sorted(out, key=lambda r: r["log_loss"])
