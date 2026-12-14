"""A team: its roster of agent blueprints and the record of every evaluation it received.

Member variables:
  - roster (Dict[str, BluePrint]): the full team for this team — a mapping of
      agent job to blueprint. Always includes "supervisor"; the remaining keys are
      the workers the Supervisor may delegate to. Membership IS the team topology.
  - performance (List[float]): a list of the performance of the pipeline for each evaluation.
  - token_count (List[int]): a list of the token count of the pipeline for each evaluation.
  - input_tokens, output_tokens, cached_input_tokens, cache_write_input_tokens
      (List[int]): the run's token breakdown for each evaluation. token_count is their
      total, as reported by the provider; the four parts are the run's input, output, cached
      input and cache-write tokens, summed over agents.
  - usd_cost (List[float]): USD spent on each evaluation, priced per agent at its own
      model's usd rates. Recorded alongside token_count rather than instead of it: once a
      population mixes models the two stop being interchangeable (a gpt-4o token and a
      gpt-4o-mini token differ ~17x in price). Always 0.0 for local models, unless their usd
      rates say otherwise.
  - apwt (List[float]): Active-Parameter-Weighted Tokens spent on each evaluation, each agent's
      tokens weighted by its model's apwt rates. Recorded for every evaluation whichever
      objective the run optimizes. With each rate set to the model's active parameters in
      billions, the value is raw B-parameter·tokens.
  - agent_usage (List[Dict[str, Dict[str, Any]]]): for each evaluation, each agent that made a
      model call, by role, in the shape AgentCost.to_dict() gives. {} for a run that crashed
      before any call.
  - eval_seconds (List[float]): wall-clock seconds each evaluation took.
  - metrics (List[Dict[str, Any]]): the full reported metric suite from each evaluation.
      performance carries only the optimized objective; this carries everything else
      (PR-AUC, accuracy, precision, recall, F1, balanced accuracy) so reporting can
      read it off a survivor without re-deriving the evaluation order.
  - features (List[List[Dict[str, Any]]]): the feature records the Supervisor committed
      in each evaluation. Kept because the post-evolution holdout stage has to rebuild
      a front pipeline's frame on the test split, and re-running the agents to recover
      the feature list would neither be cheap nor return the same answer.
"""

from typing import Any, Dict, List, Optional, Tuple
import math
from ..Agents.blueprint import BluePrint
from ..Evaluation.usage import AGENT_USAGE_KEYS
from typeguard import typechecked
import copy as cp
import numpy as np

# The variation operators an offspring can come from: mutation, crossover only, or
# crossover followed by mutation.
VARIATIONS = ("m", "c", "cm")

# The label of a random fallback: an offspring slot that variation could not fill with a
# configuration the run had not seen, so the slot was drawn at random from the common
# sampler (reproduction.py). It has no parents, so both parent ids are -1.
RANDOM_FALLBACK = "r"


@typechecked
class Team:
    def __init__(self,
                 roster: Dict[str, BluePrint],
                 parent_id0: int,
                 parent_id1: int,
                 generation: int,
                 variation: Optional[str]) -> None:
        """
        - roster:
            The full team for this Team: a mapping of agent job to blueprint.
            Must include "supervisor"; every other key is a worker the Supervisor
            may delegate to. The set of keys IS the team topology — there is no
            separate connected-workers set.
        - parent_id0:
            The ID of the first parent pipeline.
        - parent_id1:
            The ID of the second parent pipeline.
        - generation:
            The generation this pipeline was created in.
        - variation:
            The variation operators that produced this team: 'm' (mutation),
            'c' (crossover only) or 'cm' (crossover, then mutation); or 'r' (RANDOM_FALLBACK),
            a random draw that filled an offspring slot. None for an initial-population
            team (generation -1), which has no parents.
        """

        assert len(roster) > 0, "Roster dictionary cannot be empty."
        assert "supervisor" in roster, "Team must include a 'supervisor' agent."
        if generation == -1:
            assert variation is None, (
                f"An initial-population team (generation -1) has no variation: {variation!r}.")
        else:
            assert variation in VARIATIONS or variation == RANDOM_FALLBACK, (
                f"An offspring (generation {generation}) needs a variation in "
                f"{VARIATIONS + (RANDOM_FALLBACK,)}: {variation!r}.")
            if variation == RANDOM_FALLBACK:
                # A fallback is drawn from the sampler, not bred, so it names no parents.
                assert parent_id0 == -1 and parent_id1 == -1, (
                    f"A random fallback has no parents; got parent ids "
                    f"({parent_id0}, {parent_id1}).")

        self.roster = cp.deepcopy(roster)
        self.performance = []
        self.token_count = []
        self.input_tokens = []
        self.output_tokens = []
        self.cached_input_tokens = []
        self.cache_write_input_tokens = []
        self.usd_cost = []
        self.apwt = []
        self.agent_usage = []
        self.eval_seconds = []
        self.metrics = []
        self.features = []
        self.parent_id0 = parent_id0
        self.parent_id1 = parent_id1
        self.generation = generation
        self.variation = variation
        return

    def set_evaluation_result(self,
                              performance: float,
                              token_count: int,
                              eval_seconds: float,
                              metrics: Optional[Dict[str, Any]] = None,
                              features: Optional[List[Dict[str, Any]]] = None,
                              *,
                              usd_cost: float,
                              apwt: float,
                              input_tokens: int,
                              output_tokens: int,
                              cached_input_tokens: int,
                              cache_write_input_tokens: int,
                              agent_usage: Dict[str, Dict[str, Any]]) -> None:
        """
        Will append to the per-evaluation lists to keep track of multiple generation evaluations

        The token and cost arguments are required and keyword-only, so a caller that leaves
        one out fails loudly instead of recording a zero the run did not spend.

        Args:
            performance (float): the performance of the pipeline for a given evaluation
            token_count (int): the token count of the pipeline for a given evaluation
            eval_seconds (float): wall-clock seconds this evaluation took
            metrics (Optional[Dict[str, Any]]): the full reported metric suite for this
                evaluation. Defaults to an empty dict, which is what a gated or crashed
                run has — no model was trained, so there is nothing to report.
            features (Optional[List[Dict[str, Any]]]): the feature records the Supervisor
                committed. Empty for a gated or crashed run, matching metrics.
            usd_cost (float): USD spent on this evaluation, summed over agents. 0.0 is
                legitimate, not a sentinel: local models are free and a crashed run spends
                nothing.
            apwt (float): Active-Parameter-Weighted Tokens spent on this evaluation, summed
                over agents. Raw APWT can reach the tens of millions, so the agents' sum is
                checked to a relative tolerance.
            input_tokens, output_tokens, cached_input_tokens, cache_write_input_tokens (int):
                the run's token counts for this evaluation, summed over agents.
                cached_input_tokens and cache_write_input_tokens are parts of input_tokens.
            agent_usage (Dict[str, Dict[str, Any]]): each agent that made a model call, by
                role, in the shape AgentCost.to_dict() gives. {} for a run that crashed
                before any call.
        """
        assert performance >= 0.0 and performance <= 1.0, f"Performance must be between 0 and 1: {performance}."
        assert token_count >= 0, f"Token count must be non-negative: {token_count}."
        assert eval_seconds >= 0.0, f"Evaluation seconds must be non-negative: {eval_seconds}."
        assert usd_cost >= 0.0, f"USD cost must be non-negative: {usd_cost}."
        assert apwt >= 0.0, f"APWT must be non-negative: {apwt}."
        for name, count in (("input_tokens", input_tokens), ("output_tokens", output_tokens),
                            ("cached_input_tokens", cached_input_tokens),
                            ("cache_write_input_tokens", cache_write_input_tokens)):
            assert count >= 0, f"{name} must be non-negative: {count}."
        # Cache reads and cache writes are both parts of the input, so together they cannot
        # exceed it. input + output is not checked against the total: some providers report
        # their own total_tokens.
        assert cached_input_tokens + cache_write_input_tokens <= input_tokens, (
            f"Cached input ({cached_input_tokens}) plus cache writes "
            f"({cache_write_input_tokens}) cannot exceed input tokens ({input_tokens}).")
        for role, agent in agent_usage.items():
            assert set(agent) == AGENT_USAGE_KEYS, (
                f"Agent {role!r} must have exactly the keys {sorted(AGENT_USAGE_KEYS)}: "
                f"{sorted(agent)}.")
            for key in sorted(AGENT_USAGE_KEYS - {"model"}):
                assert agent[key] >= 0, f"Agent {role!r} has a negative {key}: {agent[key]}."
        # The agents' counts must add up to the run's: every agent that called a model is
        # listed, so nothing is counted in the totals and left out of the breakdown.
        for key, run_total in (("input_tokens", input_tokens),
                               ("output_tokens", output_tokens),
                               ("cached_input_tokens", cached_input_tokens),
                               ("cache_write_input_tokens", cache_write_input_tokens),
                               ("total_tokens", token_count)):
            summed = sum(agent[key] for agent in agent_usage.values())
            assert summed == run_total, (
                f"The agents' {key} sum to {summed}, but the run's {key} is {run_total}.")
        # Relative tolerance: APWT runs into the tens of millions, where an absolute 1e-9 is
        # below the float precision of the sum.
        summed_usd = sum(agent["usd_cost"] for agent in agent_usage.values())
        assert math.isclose(summed_usd, usd_cost, rel_tol=1e-9), (
            f"The agents' usd_cost sums to {summed_usd}, but the run's usd_cost is {usd_cost}.")
        summed_apwt = sum(agent["apwt"] for agent in agent_usage.values())
        assert math.isclose(summed_apwt, apwt, rel_tol=1e-9), (
            f"The agents' apwt sums to {summed_apwt}, but the run's apwt is {apwt}.")

        self.token_count.append(token_count)
        self.input_tokens.append(input_tokens)
        self.output_tokens.append(output_tokens)
        self.cached_input_tokens.append(cached_input_tokens)
        self.cache_write_input_tokens.append(cache_write_input_tokens)
        self.usd_cost.append(float(usd_cost))
        self.apwt.append(float(apwt))
        self.agent_usage.append(cp.deepcopy(agent_usage))
        self.performance.append(performance)
        self.eval_seconds.append(float(eval_seconds))
        self.metrics.append(dict(metrics or {}))
        self.features.append(cp.deepcopy(list(features or [])))
        lengths = {name: len(getattr(self, name)) for name in (
            "token_count", "input_tokens", "output_tokens", "cached_input_tokens",
            "cache_write_input_tokens", "usd_cost", "apwt", "agent_usage", "performance",
            "metrics", "features")}
        assert len(set(lengths.values())) == 1, \
            f"Per-evaluation lists must all have the same length, but they are {lengths}."
        return

    def get_roster(self) -> Dict[str, BluePrint]:
        return cp.deepcopy(self.roster)

    def get_teammate(self, agent_job: str) -> BluePrint:
        assert agent_job in self.roster, f"Agent job {agent_job} not found in roster dictionary: {list(self.roster.keys())}."
        return cp.deepcopy(self.roster[agent_job])

    def is_evaluated(self) -> bool:
        # True once at least one evaluation has been recorded.
        return len(self.performance) > 0

    def get_all_performance(self) -> List[float]:
        assert len(self.performance) > 0, "Performance list cannot be empty."
        return cp.deepcopy(self.performance)

    def get_median_performance(self) -> float:
        """The median performance across this pipeline's evaluations.

        The single value NSGA-II ranks a pipeline's performance on: the median is
        robust to a lone unlucky (or lucky) evaluation in a way the latest attempt
        is not, so a pipeline is judged on its typical behaviour across its
        ``eval_cnt`` runs rather than whichever attempt happened to finish last.
        """
        assert len(self.performance) > 0, "Performance list cannot be empty."
        return float(np.median(self.performance))

    def get_all_token_count(self) -> List[int]:
        assert len(self.token_count) > 0, "Token count list cannot be empty."
        return cp.deepcopy(self.token_count)

    def get_median_token_count(self) -> int:
        """The median token count across this pipeline's evaluations.

        Recorded in the holdout results and the generation summary. Token count is no
        longer an objective: the run optimizes usd_cost or apwt. Rounded to the nearest int
        for an even number of evaluations, where the median falls between two counts.
        """
        assert len(self.token_count) > 0, "Token count list cannot be empty."
        return int(round(float(np.median(self.token_count))))

    def get_all_input_tokens(self) -> List[int]:
        assert len(self.input_tokens) > 0, "Input token list cannot be empty."
        return cp.deepcopy(self.input_tokens)

    def get_all_output_tokens(self) -> List[int]:
        assert len(self.output_tokens) > 0, "Output token list cannot be empty."
        return cp.deepcopy(self.output_tokens)

    def get_all_cached_input_tokens(self) -> List[int]:
        assert len(self.cached_input_tokens) > 0, "Cached input token list cannot be empty."
        return cp.deepcopy(self.cached_input_tokens)

    def get_all_cache_write_input_tokens(self) -> List[int]:
        assert len(self.cache_write_input_tokens) > 0, \
            "Cache write input token list cannot be empty."
        return cp.deepcopy(self.cache_write_input_tokens)

    def get_all_usd_cost(self) -> List[float]:
        assert len(self.usd_cost) > 0, "USD cost list cannot be empty."
        return cp.deepcopy(self.usd_cost)

    def get_median_usd_cost(self) -> float:
        """The median USD cost across this pipeline's evaluations.

        The representative objective 2 NSGA-II uses once models are mixed, matching
        get_median_performance so both objectives describe the pipeline's typical
        behaviour rather than its most recent attempt.
        """
        assert len(self.usd_cost) > 0, "USD cost list cannot be empty."
        return float(np.median(self.usd_cost))

    def get_all_apwt(self) -> List[float]:
        assert len(self.apwt) > 0, "APWT list cannot be empty."
        return cp.deepcopy(self.apwt)

    def get_median_apwt(self) -> float:
        """The median APWT across this pipeline's evaluations.

        The representative objective 2 NSGA-II uses when the run optimizes APWT, matching
        get_median_performance so both objectives describe the pipeline's typical behaviour.
        """
        assert len(self.apwt) > 0, "APWT list cannot be empty."
        return float(np.median(self.apwt))

    def get_all_agent_usage(self) -> List[Dict[str, Dict[str, Any]]]:
        """Every evaluation's per-agent usage, in evaluation order.

        Each item is one evaluation's {role: AgentCost.to_dict()}, parallel to the other
        per-evaluation lists. The archive writes this so a reader can see where each
        evaluation's tokens and dollars went.
        """
        assert len(self.agent_usage) > 0, "Agent usage list cannot be empty."
        return cp.deepcopy(self.agent_usage)

    def get_all_eval_seconds(self) -> List[float]:
        return cp.deepcopy(self.eval_seconds)

    def get_all_metrics(self) -> List[Dict[str, Any]]:
        """Every evaluation's metric suite, in evaluation order.

        Parallel to performance/token_count/usd_cost, so index i is the same
        evaluation across all of them. The archive reads this to persist the full
        multi-evaluation record.
        """
        return cp.deepcopy(self.metrics)

    def get_all_features(self) -> List[List[Dict[str, Any]]]:
        """Every evaluation's committed feature records, in evaluation order.

        Parallel to the other per-evaluation lists. The archive persists this so the
        holdout stage can rebuild the frame without re-running the agents.
        """
        return cp.deepcopy(self.features)

    def median_evaluation(self) -> int:
        """Index of the evaluation whose performance is the median.

        For an even number of evaluations ``get_median_performance`` falls between
        two of them; this is the lower one, so the index always names an evaluation
        that actually ran. Ties go to the earlier evaluation.
        """
        assert len(self.performance) > 0, "Performance list cannot be empty."
        order = np.argsort(self.performance, kind="stable")
        return int(order[(len(order) - 1) // 2])

    def get_median_features(self) -> List[Dict[str, Any]]:
        """The feature records committed in the median evaluation (``median_evaluation``).

        The holdout stage rebuilds a front team's frame from these: the feature set
        behind its typical score, rather than whichever evaluation ran last.
        """
        return cp.deepcopy(self.features[self.median_evaluation()])

    def get_median_metrics(self) -> Dict[str, Any]:
        """The metric suite of the median evaluation, matching ``get_median_features``."""
        return cp.deepcopy(self.metrics[self.median_evaluation()])

    def get_parent_ids(self) -> Tuple[int, int]:
        """Return the IDs of the two parent pipelines.

        Returns:
            A tuple containing the ID of the first parent and the ID of the second parent.
        """
        return (self.parent_id0, self.parent_id1)

    def get_variation(self) -> Optional[str]:
        """Return the variation operators that produced this team ('m', 'c', 'cm' or
        'r' for a random fallback), or None for an initial-population team."""
        return self.variation

    def get_generation(self) -> int:
        """Return the generation this pipeline was created in.

        Returns:
            The generation number.
        """
        return self.generation

    def print_team(self) -> None:
        print("Agents and their blueprints:")
        for agent_job, blueprint in self.roster.items():
            print(f"{agent_job}:")
            print(f"  Model: {blueprint.model}")
            print(f"  Parameters: {blueprint.parameters}")
        return