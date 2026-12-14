"""Generates offspring teams by mutation and crossover (rates set by the user).

Reproduction is the only class that creates or alters teams, so it owns every check
on them: each team it returns is one of the topology's allowed teams, and every
blueprint on it names a configured model with parameters from that model's space.

It also fills each generation's offspring batch with configurations the run has not
evaluated (``fill_offspring_batch``), and holds the counts of that fill (``BatchStats``).
"""

from dataclasses import dataclass
from typeguard import typechecked
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import numpy as np

from ..Agents.blueprint import BluePrint
from ..Team_Builder.team import RANDOM_FALLBACK, Team
from ..Team_Builder.topology import SUPERVISOR, TopologyRules
from ..Models.model_config import ModelConfig

# Parents each variation operator consumes: mutation draws one, crossover two.
PARENTS_PER_OP = {'m': 1, 'c': 2}


@dataclass
class BatchStats:
    """The counts from one batch, or from the generation -1 row of the accounting CSV.

    Proposal counts (variation) and fallback counts are kept apart. Every proposal is either
    accepted as evolved or rejected as one of the three duplicate kinds, and every fallback
    draw is either accepted or a ``fallback_dups``.
    """
    proposals: int = 0          # variation proposals made
    dup_population: int = 0     # proposals rejected: matches a current population member
    dup_batch: int = 0          # proposals rejected: matches an offspring already accepted
    dup_archive: int = 0        # proposals rejected: evaluated earlier, not in the population
    accepted_evolved: int = 0   # proposals accepted
    fallback_draws: int = 0     # random draws made after variation gave up
    fallback_dups: int = 0      # fallback draws rejected, from any source
    accepted_fallback: int = 0  # fallback draws accepted
    unfilled_slots: int = 0     # slots that neither variation nor fallback could fill


@typechecked
class Reproduction:
    def __init__(self,
                 topology: TopologyRules,
                 model_config: ModelConfig,
                 crossover_prob: float,
                 prob_mut_blueprint: float,
                 prob_mut_parameters: float,
                 mut_parameters_cnt: int,
                 prob_mut_topology: float) -> None:
        """
        Holds everything fixed for the whole run that shapes a new team: the
        allowed teams, the models, and the variation knobs (operator probabilities
        and the mutation count).

        Parameters:
            topology (TopologyRules): The run's checked topology rules; every team
                this class returns is one of ``topology.allowed_teams``.
            model_config (ModelConfig): The run's models. Its model pool is the set
                of models a blueprint may use, and each model's param_space is the
                set of values its parameters may take.
            crossover_prob (float): Probability that an offspring is produced by
                crossover; otherwise it is produced by mutation. A crossover child
                is then mutated with probability 1 - crossover_prob.
            prob_mut_blueprint (float): Per-agent probability of a new worker
                config: a different model with random parameters.
            prob_mut_parameters (float): Per-agent probability of tuning the current
                config: up to mut_parameters_cnt of its model's parameters set to
                different values; a model with nothing to tune gets a new worker
                config instead. With prob_mut_blueprint it must sum to <= 1; the
                remainder keeps the agent unchanged.
            mut_parameters_cnt (int): Parameters changed when tuning (clamped per
                model to the parameters that have a choice).
            prob_mut_topology (float): Probability of a topology-level mutation,
                which adds or removes exactly one teammate.
        """
        assert 0 < mut_parameters_cnt, f"Number of parameters to mutate must be greater than 0: {mut_parameters_cnt}."
        assert 0.0 <= prob_mut_topology <= 1.0, f"prob_mut_topology must be between 0 and 1: {prob_mut_topology}."
        assert 0.0 <= crossover_prob <= 1.0, f"Crossover probability must be between 0 and 1: {crossover_prob}."
        assert 0.0 <= prob_mut_blueprint <= 1.0, f"prob_mut_blueprint must be between 0 and 1: {prob_mut_blueprint}."
        assert 0.0 <= prob_mut_parameters <= 1.0, f"prob_mut_parameters must be between 0 and 1: {prob_mut_parameters}."
        # The two agent-level mutation outcomes plus "keep unchanged" partition the
        # probability mass, so their sum cannot exceed 1.
        assert prob_mut_blueprint + prob_mut_parameters <= 1.0, (
            f"prob_mut_blueprint + prob_mut_parameters must be <= 1: "
            f"{prob_mut_blueprint} + {prob_mut_parameters}.")
        self.crossover_prob = float(crossover_prob)
        self.prob_mut_blueprint = float(prob_mut_blueprint)
        self.prob_mut_parameters = float(prob_mut_parameters)
        self.mut_parameters_cnt = int(mut_parameters_cnt)
        self.prob_mut_topology = float(prob_mut_topology)

        self.topology = topology
        self.model_config = model_config
        self.model_pool: List[str] = model_config.model_pool()
        assert len(self.model_pool) > 0, (
            f"{model_config.source} configures no models, so there is nothing to "
            f"build a blueprint from.")

        # Offspring whose composition was not allowed and had to be moved to the
        # nearest allowed team. The EA reads and resets this each generation; a
        # high count means the restrictions and the operators are fighting.
        self.repair_count = 0
        return

    # ---------------------------------------------------------------- checks

    def validate_team(self, team: Team) -> None:
        """Fail unless ``team`` is an allowed composition of valid blueprints."""
        roster = team.get_roster()
        assert SUPERVISOR in roster, f"Team has no '{SUPERVISOR}': {sorted(roster)}."
        assert self.topology.is_allowed(roster), (
            f"Team {sorted(roster)} is not an allowed composition.")
        for role, blueprint in roster.items():
            self.validate_blueprint(role, blueprint)

    def validate_blueprint(self, role: str, blueprint: BluePrint) -> None:
        """Fail unless ``blueprint`` names a configured model and sets exactly that
        model's parameters, each to one of its allowed values. A model with
        ``param_space: {}`` must therefore carry ``{}``."""
        model = blueprint.get_model()
        assert model in self.model_pool, (
            f"'{role}' uses model '{model}', which is not in the model pool "
            f"{self.model_pool}.")
        space = self.model_config.param_space(model)
        missing = sorted(set(space) - set(blueprint.get_params()))
        assert not missing, (
            f"'{role}' does not set {missing}, which the param_space of "
            f"'{model}' requires.")
        for param, value in blueprint.get_params().items():
            assert param in space, (
                f"'{role}' sets '{param}', which is not in the param_space of "
                f"'{model}': {sorted(space)}.")
            assert value in space[param], (
                f"'{role}' sets '{param}' = {value!r}, not one of {space[param]} "
                f"for '{model}'.")

    # ------------------------------------------------------ random generation

    @staticmethod
    def _draw(rng: np.random.Generator, values: List[Any]) -> Any:
        # Index rather than rng.choice(values), which would hand back numpy scalars
        # (np.str_, np.int64) instead of the JSON values the config holds.
        return values[int(rng.integers(len(values)))]

    def generate_random_blueprint(self, rng: np.random.Generator) -> BluePrint:
        """A random model from the model pool with random values for its parameters."""
        model = self._draw(rng, self.model_pool)
        return BluePrint(model=model,
                         parameters=self.generate_random_model_parameters(rng, model))

    def new_model_blueprint(self, rng: np.random.Generator, current: BluePrint) -> BluePrint:
        """A new worker config: a model other than ``current``'s, chosen uniformly from
        the rest of the pool, with random values for its parameters. With a single
        model in the pool there is no other, and ``current`` is returned unchanged."""
        others = [m for m in self.model_pool if m != current.get_model()]
        if not others:
            return current
        model = self._draw(rng, others)
        return BluePrint(model=model, parameters=self.generate_random_model_parameters(rng, model))

    def generate_random_model_parameters(self, rng: np.random.Generator, model: str) -> Dict[str, Any]:
        """A random value for every parameter in ``model``'s param_space."""
        assert model in self.model_pool, f"Model {model} not found in the model pool."
        return {param: self._draw(rng, values)
                for param, values in self.model_config.param_space(model).items()}

    def generate_random_team(self, rng: np.random.Generator, generation: int,
                             variation: Optional[str] = None) -> Team:
        """A uniformly random allowed team with random blueprints, and no parents.

        The initial population calls this with ``variation=None`` in generation -1, which
        makes an unparented root. A random fallback calls it with ``variation=RANDOM_FALLBACK``
        in a generation >= 0, so the team is labelled as drawn rather than bred. Both use the
        same sampler and RNG calls.
        """
        assert variation in (None, RANDOM_FALLBACK), (
            f"A randomly drawn team is a root (None) or a random fallback "
            f"({RANDOM_FALLBACK!r}), not {variation!r}.")
        allowed = self.topology.allowed_teams
        composition = allowed[int(rng.integers(len(allowed)))]
        roster = {role: self.generate_random_blueprint(rng) for role in sorted(composition)}
        return Team(roster=roster, parent_id0=-1, parent_id1=-1, generation=int(generation),
                    variation=variation)

    # ------------------------------------------------------------ variation

    def variation_order(self, rng: np.random.Generator,
                        offspring_cnt: int) -> Tuple[List[str], int]:
        """Decide, per offspring, whether it comes from mutation ('m') or crossover ('c').

        Each offspring is a crossover with probability ``crossover_prob`` and a
        mutation otherwise. Returns the operator sequence and the total number of
        parents it consumes (mutation draws 1, crossover draws 2). Whether a
        crossover child is then mutated is decided by propose_offspring.
        """
        order = rng.choice(['m', 'c'], offspring_cnt,
                           p=[1.0 - self.crossover_prob, self.crossover_prob])
        order = [str(op) for op in order]

        assert len(order) == offspring_cnt
        return order, int(sum(PARENTS_PER_OP[op] for op in order))

    @staticmethod
    def split_parents(order: List[str], parent_ids: List[int]) -> List[List[int]]:
        """The parents of each slot: slot ``i`` takes the next ``PARENTS_PER_OP[order[i]]`` ids.

        ``variation_order`` and ``parent_selection`` draw for the whole batch at once, so the ids
        come back in one flat list, in slot order. This cuts that list into one list per slot, so
        each slot keeps the parents it was given for all of its variation tries. Every id must be
        used: a count mismatch would mean a slot bred from the wrong parents.
        """
        slots: List[List[int]] = []
        position = 0
        for op in order:
            count = PARENTS_PER_OP[op]
            slots.append(list(parent_ids[position:position + count]))
            position += count
        assert position == len(parent_ids), (
            f"The operators take {position} parents but {len(parent_ids)} were drawn.")
        return slots

    def propose_offspring(self,
                          rng: np.random.Generator,
                          population: List[Team],
                          population_ids: List[int],
                          parent_ids: List[int],
                          op: str,
                          generation: int) -> Team:
        """One offspring, bred from the population members at ``parent_ids`` by ``op``.

        This is the one breeding entry point. Each batch is filled by calling it once per
        variation try (``fill_offspring_batch``). The parents and operator are the slot's own, drawn
        before the batch starts (``split_parents``), so every try of a slot passes the same
        ``parent_ids`` and ``op``; only the variation differs between tries.

        ``op`` is 'm' (one parent) or 'c' (two parents, which may be the same position).
        ``population_ids[i]`` is the archive id of ``population[i]``, so the offspring is
        stamped with the archive ids of the parent(s) it was actually built from, and
        ``generation`` is the generation it belongs to. A mutation records its single parent's
        id in both slots. A crossover records its two parents' ids, and the follow-up mutation
        (if any) keeps those two ids rather than pointing at the intermediate crossover child,
        which is never archived.

        A 'c' child is mutated with probability ``1 - crossover_prob``, and always when both
        parents are the same position. The two are coupled on purpose, to keep one knob: raising
        crossover_prob also lowers how often a crossover child is mutated, so more of them are
        exact recombinations (and more are rejected as already evaluated).

        Each offspring is labelled with the operators that ran on it: 'm' for a mutation, 'c'
        for a crossover left as is, 'cm' for a crossover followed by mutation. The label says
        which operators ran, not whether they changed anything. Every offspring is checked with
        ``validate_team`` before it is returned.

        The RNG calls are made in a fixed order, so a fixed seed gives the same offspring.
        """
        assert len(population) > 0, "Population is empty; nothing to breed from."
        assert len(population_ids) == len(population), (
            f"population_ids ({len(population_ids)}) must line up with population "
            f"({len(population)}).")
        assert generation >= 0, f"Generation must be non-negative: {generation}."
        assert op in PARENTS_PER_OP, f"Unknown operator: {op}"
        assert len(parent_ids) == PARENTS_PER_OP[op], (
            f"Operator '{op}' takes {PARENTS_PER_OP[op]} parent(s), got {len(parent_ids)}.")

        if op == 'm':
            parent_idx = parent_ids[0]
            parent_arch_id = int(population_ids[parent_idx])
            off = self.mutate(rng, population[parent_idx],
                              parent_id0=parent_arch_id, parent_id1=parent_arch_id,
                              generation=generation, variation='m')
        else:
            a_idx, b_idx = parent_ids
            a_arch_id, b_arch_id = int(population_ids[a_idx]), int(population_ids[b_idx])
            off = self.crossover(rng, population[a_idx], population[b_idx],
                                 parent_id0=a_arch_id, parent_id1=b_arch_id,
                                 generation=generation, variation='c')

            if a_idx == b_idx or rng.random() < 1.0 - self.crossover_prob:
                # Preserve the crossover's lineage through the follow-up mutation:
                # the two real parents, not the throwaway crossover child.
                off = self.mutate(rng, off,
                                  parent_id0=a_arch_id, parent_id1=b_arch_id,
                                  generation=generation, variation='cm')

        self.validate_team(off)
        return off

    def mutate(self, rng: np.random.Generator, parent: Team,
               parent_id0: int, parent_id1: int,
               generation: int, variation: str) -> Team:
        """Mutate a parent Team at the agent level and the topology level.

        The offspring's lineage is stamped from ``parent_id0``/``parent_id1`` and
        ``generation``. For a plain mutation both ids are the single parent's
        archive id; when this runs as the follow-up mutation after a crossover the
        caller passes the crossover's two parent ids through unchanged, so the
        recorded lineage stays the two grandparents rather than the throwaway
        crossover child. ``variation`` is 'm' for a plain mutation and 'cm' for the
        follow-up mutation. All four are required, so an offspring can never be
        recorded with no lineage by omission.

        Agent-level: every agent on the team rolls one of three outcomes:
            1. with probability ``prob_mut_blueprint``, a new worker config: a
               different model with random parameters (``new_model_blueprint``),
            2. with probability ``prob_mut_parameters``, tune the current config:
               give up to ``mut_parameters_cnt`` of its model's parameters a
               different value (clamped to the parameters that have a choice); a
               model with nothing to tune gets outcome 1 instead, or
            3. otherwise keep the blueprint unchanged.
        Outcomes 1 and 2 always change the agent (unless the pool holds a single
        model with nothing to tune), so 1 - prob_mut_blueprint - prob_mut_parameters
        is the chance an agent is left as it is.

        Topology-level: with probability ``prob_mut_topology``, add or remove exactly
        one teammate. Only moves that land on an allowed team are offered, so a
        removal cannot leave a restricted team behind (and then be undone by the
        repair). A fair coin picks add vs remove when both are possible; if neither
        is, the mutation is skipped. An added worker gets a fresh random blueprint.
        """

        roster = parent.get_roster()

        threshold_blueprint = self.prob_mut_blueprint
        threshold_parameters = self.prob_mut_blueprint + self.prob_mut_parameters

        for role in sorted(roster):
            roll = rng.random()

            if roll < threshold_blueprint:
                # Outcome 1, a new worker config: a different model, random parameters.
                roster[role] = self.new_model_blueprint(rng, roster[role])

            elif roll < threshold_parameters:
                # Outcome 2, tune the current config: give up to mut_parameters_cnt of
                # the model's parameters a different value. Only parameters with a
                # choice can change (fixed settings such as Ollama's num_predict cannot),
                # and the count is clamped to them, since rng.choice(replace=False)
                # cannot pick more than exist. A model with none has nothing to tune,
                # so the only change left is outcome 1.
                blueprint = roster[role]
                model_space = self.model_config.param_space(blueprint.get_model())
                mutable = sorted(k for k, v in model_space.items() if len(v) > 1)
                if not mutable:
                    roster[role] = self.new_model_blueprint(rng, blueprint)
                else:
                    n = min(self.mut_parameters_cnt, len(mutable))
                    for param in rng.choice(mutable, n, replace=False):
                        param = str(param)
                        current = blueprint.parameters.get(param)
                        others = [v for v in model_space[param] if v != current]
                        blueprint.parameters[param] = self._draw(rng, others)

            # Outcome 3 (the remaining probability mass): keep the blueprint as is.
            continue

        # Topology-level mutation: add or remove exactly one teammate. The roster
        # keys ARE the team, so this operates directly on it.
        if rng.random() < self.prob_mut_topology:
            present = frozenset(roster)
            can_add = [w for w in sorted(self.topology.available_workers - present)
                       if self.topology.is_allowed(present | {w})]
            can_remove = [w for w in sorted(present - {SUPERVISOR})
                          if self.topology.is_allowed(present - {w})]

            if can_add and (not can_remove or rng.choice([True, False])):
                roster[self._draw(rng, can_add)] = self.generate_random_blueprint(rng)
            elif can_remove:
                roster.pop(self._draw(rng, can_remove))

        # Only an invalid parent reaches the repair with an invalid team: neither
        # step above can create one.
        roster = self._repair(rng, roster, donors=[])

        return Team(roster=roster,
                    parent_id0=int(parent_id0),
                    parent_id1=int(parent_id1),
                    generation=int(generation),
                    variation=variation)

    def crossover(self, rng: np.random.Generator, parent1: Team, parent2: Team,
                  parent_id0: int, parent_id1: int,
                  generation: int, variation: str) -> Team:
        """Crossover two parents into an offspring Team.

        Step through every teammate either parent fields. For each, flip a fair
        coin to pick which parent to inherit it from; if the chosen parent does not
        field that teammate, the offspring simply lacks it. The supervisor is on
        both parents, so exactly one supervisor always survives. The result may
        still be a composition that is not allowed; ``_repair`` then moves it to the
        nearest allowed team, drawing any role it adds back from the parents.

        ``parent_id0``/``parent_id1`` are the two parents' archive ids and are
        stamped onto the offspring as its lineage, alongside ``generation`` and
        ``variation`` ('c'; propose_offspring re-labels it 'cm' if it then mutates
        it). All four are required, so an offspring can never be recorded with no
        lineage by omission.
        """

        p1_roster = parent1.get_roster()
        p2_roster = parent2.get_roster()

        roster: Dict[str, BluePrint] = {}
        for role in sorted(set(p1_roster) | set(p2_roster)):
            source = p1_roster if rng.choice([True, False]) else p2_roster
            if role in source:
                roster[role] = source[role]

        roster = self._repair(rng, roster, donors=[p1_roster, p2_roster])

        return Team(roster=roster,
                    parent_id0=int(parent_id0),
                    parent_id1=int(parent_id1),
                    generation=int(generation),
                    variation=variation)

    def _repair(self, rng: np.random.Generator, roster: Dict[str, BluePrint],
                donors: List[Dict[str, BluePrint]]) -> Dict[str, BluePrint]:
        """``roster`` if its composition is allowed, else the nearest allowed team.

        Nearest means the fewest roles added or removed; ties are broken at random.
        On the chosen team, a role already in ``roster`` keeps its blueprint (with
        whatever mutation it received), a role a donor (a parent) fields takes that
        blueprint (a random donor's, if several do), and any other role gets a
        random blueprint.
        """
        present = frozenset(roster)
        if self.topology.is_allowed(present):
            return roster

        self.repair_count += 1
        allowed = self.topology.allowed_teams
        distance = [len(team ^ present) for team in allowed]
        nearest = [team for team, d in zip(allowed, distance) if d == min(distance)]
        target = nearest[int(rng.integers(len(nearest)))]

        repaired: Dict[str, BluePrint] = {}
        for role in sorted(target):
            if role in roster:
                repaired[role] = roster[role]
                continue
            holders = [donor for donor in donors if role in donor]
            repaired[role] = (self._draw(rng, holders)[role] if holders
                              else self.generate_random_blueprint(rng))
        return repaired

    # ------------------------------------------------------------ batch filling
    #
    # Fill one offspring batch with configurations the run has not evaluated before. A run
    # evaluates a fixed number of distinct configurations (``pop_size x (gens + 1)``), so each
    # generation's batch must be full of new teams before anything is evaluated. A rejected
    # proposal costs nothing: it is never evaluated, and the batch just tries again.
    #
    # For each slot, in slot order:
    #   1. Up to ``max_variation_proposals`` variation tries, each ``vary(slot)``. The caller fixes
    #      the slot's operator and parents before the batch starts, so every try of a slot builds
    #      from the same parents; only the variation is redrawn. The first try whose key is new is
    #      accepted, and its key is added to the batch's keys at once, so a later slot cannot
    #      accept the same configuration.
    #   2. If variation gives up, up to ``max_fallback_draws`` draws from ``draw_random``, the
    #      common sampler, with the same checks. Their label is ``RANDOM_FALLBACK``. The slot's
    #      parents are unused from then on.
    #   3. If both run out, the slot is counted in ``unfilled_slots`` and the batch moves on. The
    #      batch is then short, and the caller records why.
    #
    # A slot therefore becomes random only when its own parents cannot produce anything new.
    #
    # A candidate is a duplicate if its key is in the population, in the batch already, or in the
    # archive (evaluated earlier in the run, possibly no longer in the population). It is counted
    # under the first of those that matches.
    #
    # ``fill_offspring_batch`` takes callables and knows nothing about the EA, Ray or credentials,
    # so it can be tested with stub functions.

    @staticmethod
    def _duplicate_source(team_key: str, population_keys: Set[str], batch_keys: Set[str],
                          archive_keys: Set[str]) -> Optional[str]:
        """Where ``team_key`` already occurs ('population', 'batch' or 'archive'), or None if new.

        Checked in that order, so a configuration in the population is never counted under
        the archive, even though every population member is also archived.
        """
        if team_key in population_keys:
            return "population"
        if team_key in batch_keys:
            return "batch"
        if team_key in archive_keys:
            return "archive"
        return None

    @staticmethod
    def fill_offspring_batch(
            batch_size: int,
            vary: Callable[[int], Team],
            draw_random: Callable[[], Team],
            key: Callable[[Team], str],
            population_keys: Set[str],
            archive_keys: Set[str],
            max_variation_proposals: int,
            max_fallback_draws: int) -> Tuple[List[Team], BatchStats]:
        """Up to ``batch_size`` teams, each with a key that is new to the run, and the counts.

        The caller chooses each slot's operator and parents before calling this, so this
        function never picks parents. It only decides which slot's tries to make and when a
        slot has had enough.

        Args:
            batch_size: slots to fill. The batch may come back shorter (``unfilled_slots``).
            vary: one variation try for a slot, given the slot index (0-based). It builds the
                offspring from that slot's operator and parents, so each call for the same slot
                uses the same operator and parents, and only the variation is redrawn. Slot
                ``i`` is called until it is filled or exhausted, before slot ``i + 1`` starts.
            draw_random: one fallback draw, labelled as a random fallback by the caller.
            key: the genome key of a team (``Archive.key``).
            population_keys: keys of the current population members.
            archive_keys: keys of every configuration evaluated earlier in the run.
            max_variation_proposals: proposals per slot before falling back, counting the first.
            max_fallback_draws: random draws per slot after variation gives up. Zero means no
                fallback, so a slot variation cannot fill stays empty.

        Returns:
            The accepted teams in slot order, and a BatchStats. Checked before returning:
            proposals = accepted_evolved + the three proposal-duplicate counts; fallback draws
            = accepted_fallback + fallback_dups; and accepted + unfilled_slots = batch_size.
        """
        assert batch_size > 0, f"batch_size must be positive: {batch_size}."
        assert max_variation_proposals >= 1, (
            f"max_variation_proposals must be at least 1: {max_variation_proposals}.")
        assert max_fallback_draws >= 0, (
            f"max_fallback_draws cannot be negative: {max_fallback_draws}.")

        duplicate_source = Reproduction._duplicate_source
        stats = BatchStats()
        accepted: List[Team] = []
        batch_keys: Set[str] = set()

        for slot in range(batch_size):
            filled = False

            for _ in range(max_variation_proposals):
                team = vary(slot)
                stats.proposals += 1
                team_key = key(team)
                source = duplicate_source(team_key, population_keys, batch_keys, archive_keys)
                if source is None:
                    accepted.append(team)
                    batch_keys.add(team_key)
                    stats.accepted_evolved += 1
                    filled = True
                    break
                if source == "population":
                    stats.dup_population += 1
                elif source == "batch":
                    stats.dup_batch += 1
                else:
                    stats.dup_archive += 1

            if filled:
                continue

            for _ in range(max_fallback_draws):
                team = draw_random()
                stats.fallback_draws += 1
                team_key = key(team)
                if duplicate_source(team_key, population_keys, batch_keys, archive_keys) is None:
                    accepted.append(team)
                    batch_keys.add(team_key)
                    stats.accepted_fallback += 1
                    filled = True
                    break
                stats.fallback_dups += 1

            if not filled:
                stats.unfilled_slots += 1

        # Each proposal is accepted or counted as one duplicate kind, and each fallback draw
        # likewise. A slot that fell back already counted its proposals above, so it is not
        # added again here.
        assert stats.proposals == (stats.dup_population + stats.dup_batch + stats.dup_archive
                                   + stats.accepted_evolved), (
            f"proposal accounting does not add up: {stats}")
        assert stats.fallback_draws == stats.fallback_dups + stats.accepted_fallback, (
            f"fallback accounting does not add up: {stats}")
        assert len(accepted) == stats.accepted_evolved + stats.accepted_fallback, (
            f"{len(accepted)} accepted teams but the counts say "
            f"{stats.accepted_evolved + stats.accepted_fallback}.")
        assert len(accepted) + stats.unfilled_slots == batch_size, (
            f"{len(accepted)} accepted and {stats.unfilled_slots} unfilled do not fill "
            f"{batch_size} slots.")
        return accepted, stats
