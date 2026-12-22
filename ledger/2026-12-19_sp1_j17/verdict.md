# Veredicto · LaLiga · jornada 17

Partidos puntuados: 10 de 10.

| # | Pronosticador | Tipo | Log-loss | Brier | RPS | Aciertos |
|---|---|---|---|---|---|---|
| 1 | sportradar | referencia | 0.6434 | 0.3456 | 0.1453 | 9/10 |
| 2 | dixon_coles | modelo | 0.6953 | 0.3812 | 0.1602 | 9/10 |
| 3 | media | modelo | 0.7068 | 0.3888 | 0.1633 | 9/10 |
| 4 | forma | modelo | 0.7132 | 0.3940 | 0.1655 | 9/10 |
| 5 | elo | modelo | 0.7157 | 0.3947 | 0.1656 | 8/10 |
| 6 | base | modelo | 0.9879 | 0.5898 | 0.2585 | 6/10 |

Menos es mejor en log-loss, Brier y RPS. Con tan pocos partidos el orden es sobre todo azar: lo que cuenta es la clasificación acumulada.

## Bandas del 90 % de dixon_coles: 5 de 5 dentro

| Magnitud | Banda | Real | ¿Dentro? |
|---|---|---|---|
| total_goals | 21 – 39 | 29 | sí |
| home_wins | 2 – 7 | 6 | sí |
| draws | 0 – 5 | 0 | sí |
| away_wins | 1 – 5 | 4 | sí |
| over_2_5 | 3 – 8 | 6 | sí |
