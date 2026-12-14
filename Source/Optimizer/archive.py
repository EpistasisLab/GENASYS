"""Every unique team evaluated during the run.

Every run starts with an empty archive, and every team it evaluates is archived once, so the
archive holds each distinct configuration the run has evaluated and nothing else. Its entries
give each team a unique identifier, which is used to save results and record lineage.

How identity works
------------------
A team's identity is its genome: the roster (which roles are on the team) together with
every role's blueprint (model and full parameter set), plus the run's recursion_limit and
model_call_limit. Neither limit is a gene -- both are fixed per run by model_config.json --
but they bound how many steps and model calls a team may take, so the same roster under
different limits is a different experiment and must not share scores. The Archive is
handed the limits once, at construction, and folds them into every key. compute_team_key turns the genome into one
deterministic sha256 digest; that digest is the archive's internal dedup key.

What the caller sees is a plain sequential integer id (0, 1, 2, ...), handed out in the
order teams are reserved.

What each entry stores
----------------------
One entry per unique genome: its id, key, roster, and a deepcopy of the evaluated Team
carrying the full multi-evaluation record. Each per-evaluation list holds one item per
evaluation: performance, token_count, input_tokens, output_tokens, cached_input_tokens,
cache_write_input_tokens, usd_cost, apwt, agent_usage (each agent's usage by role, see
AgentCost.to_dict), eval_seconds, metrics and features. Money is recorded as usd_cost only.

Lineage is stored per entry: the generation, variation and parent ids of the breeding that
first produced the genome (the entry's reserved team). One genome can be bred again later from
other parents; each such breeding is a row of the run's generation_members.csv only.

Reserve, then finalize
----------------------
An entry is reserved before its team is evaluated, because the results folder is named after
its id, and finalized once the record is complete. A reserved entry that is never finalized
(an interrupted evaluation) holds no record and is not counted as evaluated.
"""

from typing import Any, Dict, List
from typeguard import typechecked
import copy as cp
import hashlib
import json
import numpy as np
import os

from ..Agents.blueprint import BluePrint
from ..Team_Builder.team import Team


def _to_native(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays to JSON-serializable Python types.

    Metric and feature payloads can carry numpy values; json.dump cannot serialize
    those, so everything is coerced to native ints/floats/lists before it is written.
    """
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return [_to_native(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    return obj


def _serialize_blueprint(blueprint: BluePrint) -> Dict[str, Any]:
    """Flatten one role's blueprint into a canonical, JSON-safe dict.

    Used both for the genome key and for the on-disk JSON; the same shape serves both.
    """
    return {
        "model": blueprint.get_model(),
        "parameters": _to_native(blueprint.get_params()),
    }


def _serialize_roster(team: Team) -> Dict[str, Dict[str, Any]]:
    """The team as {role: serialized_blueprint}. The set of keys IS the topology."""
    return {role: _serialize_blueprint(bp) for role, bp in team.get_roster().items()}


def _evaluations(team: Team) -> Dict[str, List[Any]]:
    """The team's per-evaluation record lists, empty for a not-yet-evaluated team.

    Team's record getters assert a non-empty record, so an entry reserve()d
    but not yet finalize()d is read as empty lists here rather than crashing a save.
    """
    if not team.is_evaluated():
        return {k: [] for k in ("performance", "token_count", "input_tokens", "output_tokens",
                                "cached_input_tokens", "cache_write_input_tokens",
                                "usd_cost", "apwt", "agent_usage", "eval_seconds", "metrics",
                                "features")}
    return {
        "performance": team.get_all_performance(),
        "token_count": team.get_all_token_count(),
        "input_tokens": team.get_all_input_tokens(),
        "output_tokens": team.get_all_output_tokens(),
        "cached_input_tokens": team.get_all_cached_input_tokens(),
        "cache_write_input_tokens": team.get_all_cache_write_input_tokens(),
        "usd_cost": team.get_all_usd_cost(),
        "apwt": team.get_all_apwt(),
        "agent_usage": team.get_all_agent_usage(),
        "eval_seconds": team.get_all_eval_seconds(),
        "metrics": team.get_all_metrics(),
        "features": team.get_all_features(),
    }


@typechecked
def compute_team_key(team: Team, recursion_limit: int, model_call_limit: int) -> str:
    """Fold a team's genome and the run's two limits into a sha256 hex digest.

    Serializing with sort_keys makes the digest independent of dict insertion order,
    so two teams built by different code paths hash identically iff they really are
    the same genome under the same step and model-call budgets.
    """
    canonical = {
        "model_call_limit": model_call_limit,
        "recursion_limit": recursion_limit,
        "roster": _serialize_roster(team),
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@typechecked
class ArchiveRecord:
    """One archived team: its id, key and full multi-evaluation record."""

    def __init__(self, team_id: int, key: str, team: Team) -> None:
        self.id = team_id
        self.key = key
        # Deepcopy so later mutation of the caller's object can never rewrite an
        # archived result.
        self.team = cp.deepcopy(team)
        return

    def is_evaluated(self) -> bool:
        return self.team.is_evaluated()

    def to_dict(self) -> Dict[str, Any]:
        """A fully JSON-serializable view of this entry, including every evaluation."""
        record = _evaluations(self.team)
        return {
            "id": self.id,
            "key": self.key,
            "generation": self.team.get_generation(),
            "variation": self.team.get_variation(),
            "parent_ids": list(self.team.get_parent_ids()),
            "roster": _serialize_roster(self.team),
            "n_evaluations": len(record["performance"]),
            **_to_native(record),
        }


@typechecked
class Archive:
    """In-memory store of every unique team genome evaluated during a run.

    Keyed internally by genome digest for O(1) dedup; each entry is handed a
    sequential integer id on the way in.
    """

    def __init__(self, recursion_limit: int, model_call_limit: int) -> None:
        """
        - recursion_limit, model_call_limit:
            The run's step and model-call budgets (ModelConfig), folded into every
            key and written to the saved JSON, so a reader can see which limits the
            scores were measured under.
        """
        assert recursion_limit > 0, f"recursion_limit must be positive: {recursion_limit}."
        assert model_call_limit > 0, f"model_call_limit must be positive: {model_call_limit}."
        self.recursion_limit = recursion_limit
        self.model_call_limit = model_call_limit
        # genome digest -> ArchiveRecord. One entry per unique genome.
        self._by_key: Dict[str, ArchiveRecord] = {}
        # Next sequential id to hand out. Monotonic; ids are never reused.
        self._next_id: int = 0
        return

    def __len__(self) -> int:
        return len(self._by_key)

    def key(self, team: Team) -> str:
        """The genome digest of ``team`` under this run's two limits."""
        return compute_team_key(team, self.recursion_limit, self.model_call_limit)

    def contains(self, team: Team) -> bool:
        """True iff this genome has already been archived (reserved or evaluated)."""
        return self.key(team) in self._by_key

    def get_id(self, team: Team) -> int:
        """The archived id for an already-present genome (used to record lineage)."""
        key = self.key(team)
        assert key in self._by_key, "Team is not in the archive; cannot resolve its id."
        return self._by_key[key].id

    def get_record(self, team: Team) -> ArchiveRecord:
        """The full entry for an already-present genome."""
        key = self.key(team)
        assert key in self._by_key, "Team is not in the archive; cannot fetch its record."
        return self._by_key[key]

    def _insert(self, key: str, team: Team) -> int:
        team_id = self._next_id
        self._by_key[key] = ArchiveRecord(team_id=team_id, key=key, team=team)
        self._next_id += 1
        return team_id

    def reserve(self, team: Team) -> int:
        """Assign an id to a genome *before* it is evaluated, and return it.

        The parallel path names each results folder after the id, so the id has to
        exist before the first attempt runs. Reserving a known genome returns the
        existing id (first seen wins). finalize() attaches the record afterwards.
        """
        key = self.key(team)
        if key in self._by_key:
            return self._by_key[key].id
        return self._insert(key, team)

    def finalize(self, team: Team) -> int:
        """Attach an evaluated team's record to its reserved entry and return the id.

        First seen wins: an entry that is already evaluated is left untouched.
        """
        key = self.key(team)
        assert key in self._by_key, "Genome was never reserved; call reserve() before finalize()."
        assert team.is_evaluated(), (
            "Team has no evaluation results; evaluate it before finalizing.")
        record = self._by_key[key]
        if not record.is_evaluated():
            record.team = cp.deepcopy(team)
        return record.id

    def records(self) -> List[ArchiveRecord]:
        """All entries, ordered by id (i.e. insertion order)."""
        return sorted(self._by_key.values(), key=lambda r: r.id)

    def to_dict(self) -> Dict[str, Any]:
        """The whole archive as a JSON-serializable dict."""
        return {
            "recursion_limit": self.recursion_limit,
            "model_call_limit": self.model_call_limit,
            "n_teams": len(self._by_key),
            "teams": [r.to_dict() for r in self.records()],
        }

    def save_json(self, path: str) -> None:
        """Write the entire archive to a single JSON file at ``path``.

        Written to a temporary file next to ``path`` and then moved over it, so a
        crash mid-write leaves the previous save intact rather than a truncated file.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp_path, path)
        return

