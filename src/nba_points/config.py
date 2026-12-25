"""Paths, relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAYERS_PATH = ROOT / "players.txt"
DB_PATH = ROOT / "data" / "nba.sqlite"
APPEARANCES_PATH = ROOT / "data" / "appearances.csv.gz"
RESULTS_DIR = ROOT / "results"
