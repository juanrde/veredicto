"""Atajo para ejecutar el proyecto sin instalar nada (útil desde PyCharm).

    python run.py verify      comprueba los sellos
    python run.py score       puntúa las rondas con resultados
    python run.py report      regenera docs/index.html
    python run.py --help      todas las órdenes
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from veredicto.cli import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:] or ["--help"])
