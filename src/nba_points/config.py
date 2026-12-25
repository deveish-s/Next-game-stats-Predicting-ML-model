"""Paths, relative to the repository root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAYERS_PATH = ROOT / "players.txt"
LEAGUE_PATH = ROOT / "data" / "league.csv.gz"
RESULTS_DIR = ROOT / "results"
