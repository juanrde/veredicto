# Veredicto

**Pronósticos de fútbol sellados antes del partido y puntuados después.**

Cualquiera puede decir «mi modelo predice el fútbol». Este proyecto obliga a demostrarlo: cada jornada,
varios pronosticadores (tres modelos estadísticos, su media, una referencia externa y, si quieres, un LLM
como GPT-6.3 Astra o Claude) entregan sus probabilidades **antes** del primer partido. Se guardan con un
hash SHA-256 y un commit en GitHub. Cuando hay resultados, se puntúan todos con la misma regla y se
actualiza una clasificación. No hay forma de «arreglar» una predicción a posteriori sin que se note.

<details>
<summary><b>🇬🇧 English summary</b></summary>

<br>

**Football forecasts sealed before kick-off and scored afterwards.** Before each LaLiga matchday, three statistical
models (Elo, Dixon-Coles and logistic regression on recent form), their average and an external reference publish
their probabilities, locked with a SHA-256 hash and a commit. Once the results are in, all of them are scored by the
same rule.

- **Backtest:** 12,457 matches from 5 leagues, seasons 2019-20 to 2025-26, walk-forward. Each forecast only uses what
  was known before the match.
- **Result:** the bookmakers win, with a log-loss of 0.973 against 0.989 for the average of the three models. The
  average still closes 85% of the gap between historical frequencies and the market, using past results only.
- **Calibration:** when the average says 70%, it happens about 70% of the time (mean calibration error: 0.5 points).
- **Matchday 17 (19-21 December 2026):** the average got 9 out of 10 results right. Ten matches are mostly chance, so
  what counts is the running table.

Run `pip install -r requirements.txt` and `python run.py verify` to check that the seals are intact. The rest of this
page is in Spanish. This is a statistics exercise, not betting advice.

</details>

Informe interactivo: [`docs/index.html`](docs/index.html) (se puede publicar tal cual con GitHub Pages).

![Backtest](reports/figures/backtest.png)

## Lo que ya sabemos: el backtest

Antes de fiarse de un pronóstico hay que saber cuánto acierta quien lo hace. Prueba *walk-forward* sobre
**12.457 partidos**: 5 ligas (LaLiga, Premier, Bundesliga, Serie A, Ligue 1), temporadas
2019-20 a 2025-26. Cada pronóstico usa solo lo que se sabía
antes del partido y los hiperparámetros se eligieron con las temporadas 2015-16 a 2018-19, que no entran en la prueba.

| Pronosticador | Log-loss | Brier | RPS | Acierta el signo |
|---|---|---|---|---|
| Casas de apuestas | 0,9730 | 0,5785 | 0,1963 | 53,6 % |
| **Media de los tres** | 0,9887 | 0,5892 | 0,2012 | 52,5 % |
| Dixon-Coles | 0,9901 | 0,5902 | 0,2017 | 52,4 % |
| Logit de forma | 0,9907 | 0,5903 | 0,2017 | 52,4 % |
| Elo | 0,9914 | 0,5908 | 0,2019 | 52,3 % |
| Frecuencias históricas | 1,0753 | 0,6510 | 0,2310 | 43,1 % |

Menos es mejor en log-loss, Brier y RPS.

- **Las casas de apuestas ganan, y no por azar.** La diferencia de log-loss con nuestra media es 0,016
  (intervalo del 95 % por bootstrap: 0,013 a 0,018). Quien te diga que su modelo casero bate al
  mercado debería enseñarte una tabla como esta.
- **Aun así, la media cierra el 85 % del camino** entre repetir frecuencias históricas y el mercado, usando
  solo resultados pasados.
- **Promediar ayuda.** La media mejora a Elo (-0,0027) y al logit de forma (-0,0020); frente a
  Dixon-Coles (-0,0014) la mejora no es concluyente (el intervalo toca el cero).
- **Está bien calibrada.** Cuando la media dice 70 %, ocurre cerca del 70 %: error medio de calibración
  de 0,5 puntos (mercado: 0,7).
- **La forma reciente casi no añade nada.** Importancia por permutación en el logit de forma: desordenar la
  diferencia de Elo empeora el log-loss en 0,161; la siguiente variable, en 0,001.

![Calibración](reports/figures/calibracion.png)

## Veredicto de la jornada 17 (LaLiga, 19-21 de diciembre de 2026)

Sello verificado intacto (`veredicto verify`). Detalle completo en
[`ledger/2026-12-19_sp1_j17/verdict.md`](ledger/2026-12-19_sp1_j17/verdict.md).

| # | Pronosticador | Log-loss | Brier | Aciertos |
|---|---|---|---|---|
| 1 | SportRadar (referencia) | 0,6434 | 0,3456 | 9/10 |
| 2 | Dixon-Coles | 0,6953 | 0,3812 | 9/10 |
| 3 | **Media de los tres** | 0,7068 | 0,3888 | 9/10 |
| 4 | Logit de forma | 0,7132 | 0,3940 | 9/10 |
| 5 | Elo | 0,7157 | 0,3947 | 8/10 |
| 6 | Frecuencias históricas | 0,9879 | 0,5898 | 6/10 |

- La media solo falló el Valencia 0-2 Espanyol (daba un 46 % al Valencia). Elo falló además el Athletic 2-1 Betis.
- La referencia externa (SportRadar) queda por delante de todos los modelos en log-loss.
- Las cinco bandas del 90 % del modelo de goles se cumplieron: 29 goles (21–39), 6 victorias locales,
  0 empates, 4 visitantes y 6 partidos con más de 2,5 goles.
- Jornada fácil: ganaron casi todos los favoritos y no hubo empates. Con 10 partidos el orden es sobre todo
  azar; lo que cuenta es la clasificación acumulada (`ledger/leaderboard.json`).

## La ronda sellada: LaLiga · jornada 17

Sellada el 2026-12-18 a las 16:00 UTC, antes del primer partido (2026-12-19 13:00 UTC).
Hash de la ronda: `d0efad1020a7d9c659d65bb116e2d9b592ad712a87525f0e37751c4822fdc973`

| Inicio (UTC) | Partido | Media de los tres (1 · X · 2) | SportRadar (1 · X · 2) |
|---|---|---|---|
| 12-19 13:00 | Sevilla – Racing | 57 · 23 · 20 | 62 · 20 · 18 |
| 12-19 15:15 | Valencia – Espanyol | 46 · 29 · 25 | 43 · 29 · 28 |
| 12-19 17:30 | Osasuna – Villarreal | 25 · 27 · 48 | 30 · 27 · 43 |
| 12-19 20:00 | Barcelona – Real Sociedad | 82 · 12 · 6 | 86 · 8 · 6 |
| 12-20 13:00 | Rayo – Málaga | 63 · 23 · 14 | 61 · 22 · 18 |
| 12-20 15:15 | Celta – Atlético | 26 · 27 · 48 | 23 · 26 · 51 |
| 12-20 17:30 | Alavés – Elche | 47 · 27 · 25 | 54 · 25 · 21 |
| 12-20 17:30 | Getafe – Levante | 39 · 30 · 31 | 39 · 30 · 31 |
| 12-20 20:00 | Deportivo – Real Madrid | 11 · 20 · 69 | 8 · 13 · 79 |
| 12-21 20:00 | Athletic – Betis | 40 · 27 · 34 | 50 · 25 · 25 |

Bandas del 90 % del modelo de goles para la jornada: **21–39 goles** en total,
2–7 victorias locales, 0–5 empates, 1–5 victorias visitantes.

Diez partidos son muy poca muestra: en una sola jornada el orden entre pronosticadores es sobre todo azar.
La respuesta sale de acumular jornadas, y por eso el libro encadena una ronda con la siguiente.

## La Quiniela

14 partidos de Primera y Segunda a 1, X o 2, más el pleno al 15. Mismo método: se sella antes y se puntúa después.

```
python run.py quiniela quinielas/2027-01-03_j33.json   # modelos propios, mercado y quinielistas
python run.py cuant 2027-01-03_quiniela_j33            # modelo de cuotas + 1.000 columnas (necesita g++)
```

- **Segunda** (`reports/backtest_sp2.json`): 3.234 partidos; media 1,0543 de log-loss, mercado 1,0410, frecuencias 1,0728.
- **Cuant** (`scripts/laboratorio_cuant.py`): once formas de usar las cuotas, probadas en 5.865 partidos españoles. Cuotas normales 1,0089; la elegida 1,0078; boosting 1,0092. Todas rondan los 7 aciertos de 14: ese es el techo de una sola columna. El laboratorio prueba también variantes con Elo y forma algo mejores (1,0073), descartadas porque ese Elo no está actualizado en la fuente.
- **Cobertura** (`cpp/cobertura.cpp`): elige columnas para maximizar la probabilidad de que alguna llegue a 12. En 224 boletos simulados con partidos reales:

| Columnas | Coste | Prometido | Pasó |
|---|---|---|---|
| 1 | 0.75 € | 0,6 % | 1,3 % |
| 2 | 1.50 € | 1,0 % | 1,3 % |
| 8 | 6 € | 2,7 % | 3,1 % |
| 32 | 24 € | 6,9 % | 8,9 % |
| 100 | 75 € | 13,9 % | 14,7 % |
| 300 | 225 € | 25,4 % | 24,6 % |
| 1000 | 750 € | 44,8 % | 47,3 % |

**Pleno al 15** (`src/veredicto/valor.py`, `scripts/pleno_j33.py`): cálculo exacto sobre las 3^14 quinielas de dos cosas distintas, la columna más probable y la de más valor esperado (probabilidad por premio, según lo que juega la gente). El reparto se contrastó con los acertantes reales de cinco jornadas: suele errar hasta el doble, más cuando hay muy pocos acertantes; por eso se optimiza el peor de cuatro escenarios con el doble de rivales. Aun así, elegir la mejor entre millones infla el valor: es una estimación, no una ganancia.

Cubrir más no hace rentable el juego: a premios va el 55 % de lo recaudado.

## Cómo usarlo

Con PyCharm: abre la carpeta, deja que cree el entorno virtual con `requirements.txt` y usa las
configuraciones de ejecución que ya vienen (`veredicto verify`, `veredicto score`...). Desde el terminal:

```bash
pip install -r requirements.txt
python run.py verify      # ¿siguen intactos los sellos?
python run.py update      # baja resultados y próximos partidos de football-data.co.uk
python run.py score       # puntúa las rondas que ya tienen resultados
python run.py report      # regenera docs/index.html y las figuras
python run.py seal --league SP1 --days 7   # sella la próxima jornada
python run.py backtest    # repite la prueba histórica (unos 20 segundos)
pytest                    # 32 tests
```

Si un resultado tarda en aparecer en football-data, se puede apuntar a mano:
`python run.py result SP1 2026-12-19 Sevilla Santander 2 1` (nombres como en `data/README.md`).

## Añadir un LLM (GPT-6.3 Astra, Claude...) como pronosticador

1. `python run.py prompt 2026-12-19_sp1_j17` escribe el encargo (ya está en `prompts/`).
2. Pégalo en el modelo y guarda su JSON en un fichero, por ejemplo `astra.json`.
3. `python run.py add 2026-12-19_sp1_j17 astra.json --name astra-6.3 --kind llm`

El paso 3 falla a propósito si el primer partido de la ronda ya ha empezado, si falta algún partido o si
las probabilidades no suman 1. Nadie puede decir 0 %: el mínimo es 1 %.

## Cómo se evita la trampa

- `ledger/<ronda>/seal.json` guarda el SHA-256 de cada fichero de pronósticos y un hash encadenado con la
  ronda anterior. `veredicto verify` lo recalcula todo.
- Un pronóstico sellado no se puede reescribir ni añadir tarde: el código lo impide y los tests lo comprueban.
- El commit y el push se hacen **antes** del primer partido. La fecha que muestra GitHub es el notario.
- El 24 de diciembre de 2026 se reescribió la autoría de los commits de `main`; los ficheros y las fechas no cambian.
  El historial original, con el commit sellado de la jornada 17, sigue en la rama
  [`sellos-originales`](https://github.com/juanrde/veredicto/tree/sellos-originales).

## Los modelos

| Nombre | Idea | Fichero |
|---|---|---|
| `elo` | Rating Elo con ventaja de campo y margen de goles; regresión logística sobre la diferencia | `models/features.py`, `models/logit.py` |
| `forma` | Lo mismo más rachas de puntos y goles de los últimos partidos | `models/logit.py` |
| `dixon_coles` | Goles como Poisson con ataque y defensa por equipo, olvido temporal y corrección de marcadores bajos | `models/dixon_coles.py` |
| `media` | Media simple de los tres | `forecast.py` |
| `base` | Frecuencias históricas de 1, X y 2 en la liga | `forecast.py` |
| `mercado` | Probabilidades implícitas en las cuotas, sin el margen (solo en el backtest) | `scoring.py` |

Con el modelo de goles se simula además la jornada (20.000 veces) y el resto de la temporada (10.000),
sorteando en cada simulación las fuerzas de los equipos alrededor de su estimación.

## Estructura

```
src/veredicto/     el paquete: datos, modelos, métricas, backtest, simulación, libro, informe, CLI
tests/             32 tests (métricas, modelos sin fuga de información, sellos, datos)
data/              foto de datos y su procedencia (data/README.md)
ledger/            las rondas selladas y sus veredictos
reports/           backtest.json, tuning.json, predicciones del backtest y figuras
docs/index.html    informe interactivo autónomo
.github/workflows  tests en cada push; automatización semanal (experimental)
```

## Límites, dichos claramente

- Los modelos solo ven resultados pasados: no saben de lesiones, sanciones, fichajes ni alineaciones.
- La foto de datos solo trae al día LaLiga 2026-27. Para otras ligas hay que ejecutar `update`.
- La descarga de football-data.co.uk está probada con un fichero de ejemplo en su formato, no contra la web
  real, y el workflow semanal de GitHub aún no se ha ejecutado. Si algo falla ahí, se arregla en `data.py`.
- Es un ejercicio de estadística. No es una recomendación de apuestas: el propio backtest muestra que el
  mercado pronostica mejor que estos modelos.

## Datos, licencia e inspiración

Datos: [football-data.co.uk](https://www.football-data.co.uk/) a través del dataset abierto de
[xgabora](https://github.com/xgabora/Club-Football-Match-Data-2000-2025) (MIT), [openfootball](https://github.com/openfootball/football.json)
y laliga.com. Código bajo licencia MIT. La idea de publicar la predicción antes y hacer la autopsia después
viene de los vídeos de divulgación estadística de @jyts__ (calibración, Monte Carlo, importancia por permutación).
