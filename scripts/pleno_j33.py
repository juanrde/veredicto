"""Busca las columnas para el pleno al 15 de la jornada 33 y escribe quinielas/2027-01-03_j33_pleno.json."""
import json
from datetime import datetime, timezone

import numpy as np

from veredicto import ledger, valor as v
from veredicto.config import ROOT

info = ledger.load_round("2027-01-03_quiniela_j33")
F = info["forecasts"]
ids = [m["id"] for m in info["matches"]]
A = lambda k: np.array([F[k]["probs"][i] for i in ids])
norm = lambda x: x / x.sum(1, keepdims=True)
P, Q = norm(A("cuant")), norm(A("lae"))
G = np.array(F["mercado"]["extras"]["quiniela"]["pleno15"]["grid"]); G /= G.sum()
QG = np.array(F["lae"]["extras"]["quiniela"]["pleno15"]["grid"]); QG /= QG.sum()
cell = lambda k: "012M"[k // 4] + "-" + "012M"[k % 4]
# escenarios: el modelo acierta; media con los modelos propios; un 30 % de razón a la gente; cuotas sin recalibrar
scen = {"cuant": P, "cuant+propios": (P + norm(A("media"))) / 2, "cuant+gente": .7 * P + .3 * Q, "mercado": norm(A("mercado"))}
# recaudación como la de la jornada 31; 1,1 M€ leídos como lo que cobraría un único acertante (lectura prudente)
R = 3.2e6
bote = 1.1e6 - .235 * R
mk = v.Mercado(Q, QG, R, bote, rivals=2.0)
worst, base = None, None
for name, p in scen.items():
    w, low, v15 = mk.value(p, G)
    ev = low[None] + v15                      # 16 casillas x 3^14
    worst = ev.copy() if worst is None else np.minimum(worst, ev)
    if base is None:
        base = (w, ev)
w, ev = base
def row(k, c):
    pay14 = float(mk.pay[0][c]); pay15 = float(v.after_tax(v.shared(mk.pot15, mk.n * mk.q[c] * QG.flat[k])))
    return {"columna": v.signs(c), "pleno15": cell(k), "pleno_1_entre": round(1 / (w[c] * G.flat[k])), "catorce_1_entre": round(1 / w[c]),
            "valor_esperado": round(float(ev[k, c]), 2), "valor_peor_caso": round(float(worst[k, c]), 2), "cobro_pleno_neto": round(pay14 + pay15, -2)}
def top(M, n):
    f = np.argpartition(-M.ravel(), n)[:n]; f = f[np.argsort(-M.ravel()[f])]
    return [row(*divmod(int(x), v.S)) for x in f]
J = np.multiply.outer(G.ravel(), w)
s = np.sort(J[J > 1e-8])[::-1]
out = {"jornada": 33, "calculado": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "supuestos": {"recaudacion": R, "bote_prudente": bote, "rivales": 2, "escenarios": list(scen)},
       "maxima_probabilidad": top(J, 8), "mejor_valor_robusto": top(worst, 8),
       "pleno_con_n_columnas": {str(n): round(1 / s[:n].sum()) for n in (2, 8, 32, 100, 1000, 10000)},
       "columnas_con_valor_robusto_mayor_que_precio": int((worst.max(0) > .75).sum())}
(ROOT / "quinielas/2027-01-03_j33_pleno.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=0))
