"""Línea de comandos:  python -m veredicto <orden>   (o simplemente  veredicto <orden>)

    update     descarga resultados y próximos partidos de football-data.co.uk
    result     apunta un resultado a mano
    tune       elige hiperparámetros en las temporadas de validación (lento)
    backtest   prueba histórica contra las casas de apuestas
    seal       sella los pronósticos de los próximos partidos
    prompt     escribe el encargo para que un LLM (Astra, Claude...) pronostique la ronda
    add        añade a una ronda el pronóstico de un LLM o de una persona
    verify     comprueba que ningún pronóstico sellado ha sido modificado
    score      puntúa las rondas que ya tienen resultados
    report     genera el informe (docs/index.html) y las figuras
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import backtest as bt
from . import data, ledger
from .config import DATA, HYPER, LEAGUES, LEDGER, REPORTS, display


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def cmd_update(args) -> None:
    today = pd.Timestamp.now()
    seasons = args.seasons or [data.season_of(today)]
    for path in data.download_football_data(seasons):
        print("descargado", path.relative_to(DATA.parent))


def cmd_result(args) -> None:
    path = DATA / "manual_resultados.csv"
    row = pd.DataFrame([{"league": args.league, "date": args.date, "home": args.home, "away": args.away,
                         "hg": args.hg, "ag": args.ag, "source": "manual"}])
    known = data.load_matches()
    teams = set(known[known.league == args.league].home)
    for t in (args.home, args.away):
        if t not in teams:
            sys.exit(f"Equipo desconocido en {args.league}: {t!r}. Nombres válidos: {sorted(teams)[-40:]}")
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"apuntado: {args.home} {args.hg}-{args.ag} {args.away} ({args.date})")


def cmd_tune(args) -> None:
    res = bt.tune(data.played(data.load_matches()))
    _save_json(REPORTS / "tuning.json", res)
    print("Elegidos:", res["chosen"], "\nCópialos a src/veredicto/config.py (clase Hyper) si cambian.")


def cmd_backtest(args) -> None:
    preds, res = bt.run(data.played(data.load_matches()))
    _save_json(REPORTS / "backtest.json", res)
    num = preds.select_dtypes("number").columns
    preds.assign(**{c: preds[c].round(4) for c in num}).to_csv(
        REPORTS / "backtest_predicciones.csv.gz", index=False, compression="gzip")
    print(f"{res['n_matches']} partidos, temporadas {res['seasons'][0]}-{res['seasons'][-1] + 1}")
    print(f"{'modelo':<24}{'log-loss':>9}{'Brier':>8}{'RPS':>8}{'acierto':>9}")
    for m, v in sorted(res["overall"].items(), key=lambda kv: kv[1]["log_loss"]):
        print(f"{bt.LABELS[m]:<24}{v['log_loss']:>9.4f}{v['brier']:>8.4f}{v['rps']:>8.4f}{v['accuracy']:>9.1%}")


def cmd_seal(args) -> None:
    from .forecast import forecast_fixtures
    df = data.load_matches()
    now = ledger.now_utc()
    today = pd.Timestamp(now.date())
    fx = data.fixtures(df, args.league, today, today + pd.Timedelta(days=args.days))
    fx = fx[fx.kickoff_utc.notna() & (fx.kickoff_utc > now.strftime("%Y-%m-%dT%H:%M:%SZ"))]
    if fx.empty:
        sys.exit(f"No hay partidos de {LEAGUES[args.league]} con horario en los próximos {args.days} días. "
                 "Prueba `veredicto update` o amplía --days.")
    rounds = sorted(set(int(r) for r in fx["round"].dropna()))
    suffix = f"_j{rounds[0]}" if len(rounds) == 1 else ""
    round_id = args.id or f"{fx.date.min():%Y-%m-%d}_{args.league.lower()}{suffix}"
    title = args.title or (f"{LEAGUES[args.league]} · jornada {rounds[0]}" if len(rounds) == 1
                           else f"{LEAGUES[args.league]} · {fx.date.min():%d/%m} a {fx.date.max():%d/%m}")
    ledger.create_round(round_id, args.league, title, fx)
    forecasts = forecast_fixtures(df, fx, asof=today)
    notes = {"base": "Frecuencias históricas de 1, X y 2 en la liga", "elo": "Regresión logística sobre la diferencia de Elo",
             "forma": "Regresión logística: Elo + rachas de puntos y goles", "dixon_coles": "Modelo de goles Poisson con olvido",
             "media": "Media simple de elo, forma y dixon_coles"}
    for name, fc in forecasts.items():
        ledger.add_forecast(round_id, name, fc["probs"], kind="modelo", note=notes[name], extras=fc.get("extras"), now=now)
    print(f"Sellada la ronda {round_id}: {len(fx)} partidos, {len(forecasts)} pronosticadores.")
    for m in ledger.load_round(round_id)["matches"]:
        p = forecasts["media"]["probs"][m["id"]]
        print(f"  {m['kickoff_utc']}  {display(m['home']):>14} - {display(m['away']):<14} {p[0]:5.0%} {p[1]:5.0%} {p[2]:5.0%}")
    print("Haz commit y push ANTES del primer partido: la fecha del commit es la prueba.")


def cmd_prompt(args) -> None:
    info = ledger.load_round(args.round)
    lines = [
        f"Eres un pronosticador. Da tu probabilidad de victoria local, empate y victoria visitante para cada "
        f"partido de: {info['title']}.",
        "Puedes buscar información actual (lesiones, sanciones, estado de forma, cuotas). Sé honesto con tu "
        "incertidumbre: se te puntuará con log-loss, así que una seguridad excesiva se paga cara.",
        "Responde SOLO con un JSON como el siguiente, con las mismas claves, y tres números que sumen 1 "
        "[local, empate, visitante] (ninguno por debajo de 0.01):", "", "{"]
    for k, m in enumerate(info["matches"]):
        comma = "," if k < len(info["matches"]) - 1 else ""
        lines.append(f'  "{m["id"]}": [0.00, 0.00, 0.00]{comma}   // {display(m["home"])} - {display(m["away"])}, {m["kickoff_utc"]}')
    lines += ["}", "", "Quita los comentarios // en tu respuesta."]
    print("\n".join(lines))


def cmd_add(args) -> None:
    raw = json.loads(Path(args.file).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "probs" in raw:
        raw = raw["probs"]
    target = ledger.add_forecast(args.round, args.name, raw, kind=args.kind, note=args.note or "")
    print("sellado", target.relative_to(LEDGER.parent))


def cmd_verify(args) -> None:
    report = ledger.verify()
    for r in report:
        print(f"{'OK   ' if r['ok'] else 'FALLO'} {r['round']}  {r.get('chain_hash', '')[:16]}  {'; '.join(r['problems'])}")
    if not report:
        print("No hay rondas selladas todavía.")
    if any(not r["ok"] for r in report):
        sys.exit(1)


def cmd_score(args) -> None:
    df = data.load_matches()
    any_scored = False
    for path in ledger.round_dirs():
        verdict = ledger.score_round(path.name, df)
        if verdict is None:
            print(f"{path.name}: aún sin resultados")
            continue
        any_scored = True
        state = "completa" if verdict["complete"] else f"parcial ({verdict['scored_matches']}/{verdict['total_matches']})"
        print(f"\n{path.name} · {state}")
        for k, r in enumerate(verdict["leaderboard"], 1):
            print(f"  {k}. {r['forecaster']:<14} log-loss {r['log_loss']:.4f}  Brier {r['brier']:.4f}  aciertos {r['hits']}/{r['n']}")
    if any_scored:
        board = ledger.cumulative_leaderboard()
        _save_json(LEDGER / "leaderboard.json", board)
        print("\nClasificación acumulada:")
        for k, r in enumerate(board, 1):
            print(f"  {k}. {r['forecaster']:<14} log-loss {r['log_loss']:.4f}  ({r['n']} partidos, {r['rounds']} rondas)")


def cmd_report(args) -> None:
    from .report import build
    for path in build():
        print("escrito", path.relative_to(LEDGER.parent))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="veredicto", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("update"); p.add_argument("--seasons", type=int, nargs="*"); p.set_defaults(fn=cmd_update)
    p = sub.add_parser("result")
    for name, typ in (("league", str), ("date", str), ("home", str), ("away", str), ("hg", int), ("ag", int)):
        p.add_argument(name, type=typ)
    p.set_defaults(fn=cmd_result)
    sub.add_parser("tune").set_defaults(fn=cmd_tune)
    sub.add_parser("backtest").set_defaults(fn=cmd_backtest)
    p = sub.add_parser("seal")
    p.add_argument("--league", default="SP1", choices=list(LEAGUES)); p.add_argument("--days", type=int, default=7)
    p.add_argument("--id"); p.add_argument("--title"); p.set_defaults(fn=cmd_seal)
    p = sub.add_parser("prompt"); p.add_argument("round"); p.set_defaults(fn=cmd_prompt)
    p = sub.add_parser("add")
    p.add_argument("round"); p.add_argument("file"); p.add_argument("--name", required=True)
    p.add_argument("--kind", default="llm", choices=["llm", "persona", "referencia", "modelo"]); p.add_argument("--note")
    p.set_defaults(fn=cmd_add)
    sub.add_parser("verify").set_defaults(fn=cmd_verify)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
