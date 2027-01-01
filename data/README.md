# Datos

| Fichero | Qué es | Fuente |
|---|---|---|
| `historico_top5.csv.gz` | 28.960 partidos de LaLiga, Premier, Bundesliga, Serie A y Ligue 1 desde 2010-11, con resultado y cuotas 1X2 | [Club Football Match Data](https://github.com/xgabora/Club-Football-Match-Data-2000-2025) de xgabora (licencia MIT), que a su vez recopila [football-data.co.uk](https://www.football-data.co.uk/) |
| `laliga_2026-27_resultados.csv` | Los 162 partidos de LaLiga 2026-27 jugados hasta el 18-dic-2026 | Jornadas 1-5 y 7: [openfootball](https://github.com/openfootball/football.json) (dominio público). Jornadas 6 y 8-16 y los dos adelantados de la 23: laliga.com |
| `laliga_2026-27_calendario.csv` | Los 218 partidos pendientes; horarios de la jornada 17 en UTC | openfootball y SportRadar |
| `historico_sp2.csv.gz` | 7.425 partidos de Segunda desde 2010-11 | xgabora |
| `segunda_2026-27_resultados.csv` | Jornadas 1-19 de Segunda 2026-27, contrastadas con la clasificación oficial | laliga.com |
| `fd/` | Descargas de football-data.co.uk hechas con `veredicto update` | football-data.co.uk |
| `manual_resultados.csv` | Resultados apuntados a mano con `veredicto result` | tú |

Comprobaciones hechas al construir la foto de datos (`scripts/build_snapshot.py`):

- La clasificación que sale de `laliga_2026-27_resultados.csv` coincide, equipo por equipo, con la oficial de laliga.com
  a 18-dic-2026 (lo vigila el test `test_laliga_2026_27_matches_the_official_table`).
- Los 31 partidos de LaLiga 2026-27 que también trae el histórico de xgabora tienen el mismo marcador.

Los nombres de equipo son los de football-data.co.uk (`Ath Madrid`, `Sociedad`, `Vallecano`...).
