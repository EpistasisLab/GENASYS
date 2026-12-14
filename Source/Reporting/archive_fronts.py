"""The run's archive fronts: one CSV row per archive entry, and the run's frozen front.

``archive_fronts.csv`` replaces the old frozen-front JSON. Each row is one archive entry with its
lineage, its medians, and its non-dominated front rank under each objective. Front zero under
the run's objective is the frozen front. The same rows feed the whole-archive plot and the
holdout, so the plot and the scored teams cannot disagree.

Why front zero of the archive, not of the final population: survival selection can drop a team
that is still non-dominated. When front zero holds more teams than pop_size, crowding distance
cuts some of them, and a cut team is no longer in the population although it is still
non-dominated. Front zero of the archive, every distinct team the run evaluated, does not have
that problem, so it is the front a run is judged on.

The CSV is written once, at the end of the search and before any holdout scoring. It is the
frozen front: a later holdout reads it, not the final population.

The points are the medians the EA ranks on: median performance (maximized) against median USD
cost or median APWT (minimized), ranked with nsga_tool.non_dominated_sorting among the successful
teams. A team with median performance 0 is a failure: successful is 0 and it has no front rank.

Reads archive.json only. It does not score anything, so it can run at any time on a finished run
folder:

    python -m Source.Reporting.archive_fronts <run_dir> [--plot --objective_2 usd_cost]
"""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional

import numpy as np
from typeguard import typechecked

from ..Optimizer import nsga_tool
from ..Optimizer.objectives import OBJECTIVE_USD_COST, VALID_OBJECTIVES
from .generation_summary import ARCHIVE_JSON
from .plots import plot_front

ARCHIVE_FRONTS = "archive_fronts.csv"

# Floats are written with this many decimals. archive_rows rounds to the same number, so a
# written file reads back as exactly the rows it was made from.
_DECIMALS = 6

# The title of the whole-archive plot, shared by the EA and the command line.
ALL_FRONT_TITLE = "Whole run: every evaluated team"


@typechecked
def assert_usd_cost_present(teams: List[Dict[str, Any]]) -> None:
    """Refuse an archive written before ``cost`` was renamed ``usd_cost``.

    Every entry of a current archive has the key, a team that was never evaluated too (its
    list is empty). Old archives are not read and there is no fallback, so every reader
    calls this on the whole archive before it reads any entry.
    """
    assert all("usd_cost" in entry for entry in teams), (
        "archive.json predates usd_cost (it has 'cost'); archives from before this change "
        "are no longer supported")


@typechecked
def assert_apwt_present(teams: List[Dict[str, Any]]) -> None:
    """Refuse an archive written before APWT was recorded.

    Like ``assert_usd_cost_present``: every entry of a current archive has the key, and an
    archive without it is not read.
    """
    assert all("apwt" in entry for entry in teams), (
        "archive.json predates apwt; archives from before this change are no longer supported")


@typechecked
def assert_lineage_present(teams: List[Dict[str, Any]]) -> None:
    """Refuse an archive written before each entry recorded its lineage.

    Like the two checks above: the generation, variation and parent ids of every entry are
    needed to build the CSV, and an archive without them is not read.
    """
    assert all("generation" in entry and "variation" in entry and "parent_ids" in entry
               for entry in teams), (
        "archive.json predates lineage fields; archives from before this change are no longer "
        "supported")


@dataclass(frozen=True)
class ArchiveRow:
    """One archive entry's row in archive_fronts.csv. ``None`` is a blank cell."""

    id: int
    generation: int
    origin: Optional[str]
    parent_1: Optional[int]
    parent_2: Optional[int]
    n_evaluations: int
    median_performance: Optional[float]
    median_usd_cost: Optional[float]
    median_apwt: Optional[float]
    median_token_count: Optional[float]
    successful: Optional[int]
    front_usd_cost: Optional[int]
    front_apwt: Optional[int]


COLUMNS = tuple(field.name for field in fields(ArchiveRow))
_STR_COLUMNS = ("origin",)
_INT_COLUMNS = ("id", "generation", "parent_1", "parent_2", "n_evaluations", "successful",
                "front_usd_cost", "front_apwt")
_FLOAT_COLUMNS = ("median_performance", "median_usd_cost", "median_apwt", "median_token_count")
assert sorted(_STR_COLUMNS + _INT_COLUMNS + _FLOAT_COLUMNS) == sorted(COLUMNS), (
    "every ArchiveRow column needs a type")


def _round(value: float) -> float:
    return round(float(value), _DECIMALS)


def _parent(parent_id: int) -> Optional[int]:
    """A parent id, or None for no parent (the roots and random fallbacks carry -1)."""
    return None if int(parent_id) < 0 else int(parent_id)


def _medians(entry: Dict[str, Any]) -> Dict[str, float]:
    """The four medians of an evaluated entry, at full precision."""
    return {"performance": float(np.median(entry["performance"])),
            "usd_cost": float(np.median(entry["usd_cost"])),
            "apwt": float(np.median(entry["apwt"])),
            "token_count": float(np.median(entry["token_count"]))}


def _ranks(ids: List[int], performance: List[float], objective2: List[float]) -> Dict[int, int]:
    """Front rank of each id among the given teams: 0 is the non-dominated front."""
    if not ids:
        return {}
    ranks = nsga_tool.non_dominated_sorting(np.array(performance, dtype=np.float64),
                                            np.array(objective2, dtype=np.float64))
    return {team_id: int(rank) for team_id, rank in zip(ids, ranks)}


@typechecked
def archive_rows(archive_json_path: str) -> List[ArchiveRow]:
    """Every archive entry's row, sorted by id, computed from ``archive.json``.

    The ranks use each team's full-precision medians, as the EA does. The stored medians are
    rounded to the CSV's decimals.
    """
    with open(archive_json_path, encoding="utf-8") as f:
        teams = json.load(f)["teams"]
    assert_usd_cost_present(teams)
    assert_apwt_present(teams)
    assert_lineage_present(teams)

    medians = {int(entry["id"]): _medians(entry) for entry in teams if entry["performance"]}
    successful = sorted(team_id for team_id, m in medians.items() if m["performance"] > 0.0)
    performance = [medians[team_id]["performance"] for team_id in successful]
    usd_rank = _ranks(successful, performance, [medians[i]["usd_cost"] for i in successful])
    apwt_rank = _ranks(successful, performance, [medians[i]["apwt"] for i in successful])

    rows: List[ArchiveRow] = []
    for entry in sorted(teams, key=lambda e: int(e["id"])):
        team_id = int(entry["id"])
        parent_1, parent_2 = (_parent(p) for p in entry["parent_ids"])
        base = {"id": team_id, "generation": int(entry["generation"]),
                "origin": entry["variation"], "parent_1": parent_1, "parent_2": parent_2,
                "n_evaluations": int(entry["n_evaluations"])}
        if team_id not in medians:
            rows.append(ArchiveRow(**base, median_performance=None, median_usd_cost=None,
                                   median_apwt=None, median_token_count=None, successful=None,
                                   front_usd_cost=None, front_apwt=None))
            continue
        m = medians[team_id]
        rows.append(ArchiveRow(
            **base,
            median_performance=_round(m["performance"]),
            median_usd_cost=_round(m["usd_cost"]),
            median_apwt=_round(m["apwt"]),
            median_token_count=_round(m["token_count"]),
            successful=1 if m["performance"] > 0.0 else 0,
            front_usd_cost=usd_rank.get(team_id),
            front_apwt=apwt_rank.get(team_id)))
    return rows


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{_DECIMALS}f}"
    return str(value)


def _parse(column: str, text: str) -> Any:
    if text == "":
        return None
    if column in _INT_COLUMNS:
        return int(text)
    if column in _FLOAT_COLUMNS:
        return float(text)
    return text


@typechecked
def write_archive_fronts(run_dir: str) -> str:
    """Write ``<run_dir>/archive_fronts.csv`` from ``<run_dir>/archive.json``; returns its path.

    Written to a temporary file and then moved over the old one, so a crash mid-write leaves the
    previous file intact.
    """
    rows = archive_rows(os.path.join(run_dir, ARCHIVE_JSON))
    path = os.path.join(run_dir, ARCHIVE_FRONTS)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([_cell(getattr(row, column)) for column in COLUMNS])
    os.replace(tmp_path, path)
    return path


@typechecked
def read_archive_fronts(csv_path: str) -> List[ArchiveRow]:
    """The rows of ``archive_fronts.csv``, in file order. Blank cells come back as None.

    Raises ValueError if the header is not the expected one or a cell does not parse.
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{csv_path}: columns {reader.fieldnames} are not {list(COLUMNS)}")
        return [ArchiveRow(**{column: _parse(column, raw[column]) for column in COLUMNS})
                for raw in reader]


@typechecked
def front_zero_ids(rows: List[ArchiveRow], objective_2: str) -> List[int]:
    """The archive ids of front zero under ``objective_2``, ascending."""
    assert objective_2 in VALID_OBJECTIVES, f"Unknown objective_2: {objective_2}."
    return sorted(row.id for row in rows if getattr(row, f"front_{objective_2}") == 0)


@typechecked
def plot_archive_fronts(csv_path: str, objective_2: str, out_path: str, title: str) -> None:
    """Draw every evaluated team of the archive, failures included, from ``archive_fronts.csv``.

    The x value is the team's median ``objective_2`` and the y value its median performance.
    The front is front zero under ``objective_2``, ordered by that objective; the dominated
    teams are the successful teams with a higher rank; the failed teams are drawn apart.
    """
    assert objective_2 in VALID_OBJECTIVES, f"Unknown objective_2: {objective_2}."
    rows = [row for row in read_archive_fronts(csv_path) if row.median_performance is not None]
    objective2 = np.array([getattr(row, f"median_{objective_2}") for row in rows],
                          dtype=np.float64)
    performances = np.array([row.median_performance for row in rows], dtype=np.float64)
    ranks = [getattr(row, f"front_{objective_2}") for row in rows]
    front = np.array(sorted((i for i, rank in enumerate(ranks) if rank == 0),
                            key=lambda i: objective2[i]), dtype=np.int64)
    dominated = np.array([i for i, rank in enumerate(ranks) if rank is not None and rank > 0],
                         dtype=np.int64)
    failed = np.array([i for i, row in enumerate(rows) if row.successful == 0], dtype=np.int64)
    plot_front(objective2=objective2, performances=performances,
               ids=[row.id for row in rows], front=front, dominated=dominated, failed=failed,
               objective_2=objective_2, title=title,
               subtitle=f"{len(rows)} teams (failures included)", out_path=out_path)


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="Write a run's archive_fronts.csv.")
    parser.add_argument("run_dir", help="a run folder holding archive.json")
    parser.add_argument("--plot", action="store_true",
                        help="also draw Visuals/All_Front_PNG/all_front.png")
    parser.add_argument("--objective_2", default=OBJECTIVE_USD_COST,
                        choices=list(VALID_OBJECTIVES),
                        help="the objective the plot draws against performance: usd_cost "
                             "(default) or apwt")
    args = parser.parse_args(argv)

    path = write_archive_fronts(args.run_dir)
    rows = read_archive_fronts(path)
    print(f"Wrote {path}: {len(rows)} rows, one per archive entry.")
    for objective in VALID_OBJECTIVES:
        print(f"front zero under {objective}: {front_zero_ids(rows, objective)}")
    if args.plot:
        # Imported here: animations imports run_history, which imports this module.
        from .animations import ALL_FRONT_DIR, VISUALS_DIR
        out_path = os.path.join(args.run_dir, VISUALS_DIR, ALL_FRONT_DIR, "all_front.png")
        plot_archive_fronts(path, args.objective_2, out_path, ALL_FRONT_TITLE)
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
