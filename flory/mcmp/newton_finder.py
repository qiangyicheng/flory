"""Canonical phase finder with exact convex-Newton incompressibility.

.. codeauthor:: Arceniy Varlamov <arceniyvarlamov@gmail.com>
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import numpy as np
from tqdm.auto import tqdm

from ..common import Phases
from ..constraint import ConstraintBase, NoConstraint
from ..ensemble import CanonicalEnsemble, EnsembleBase
from ..entropy import (
    EntropyBase,
    IdealGasEntropy,
    IdealGasPolydispersedEntropy,
)
from ..interaction import InteractionBase
from ._finder_impl import revive_compartments_by_copy
from ._finder_newton_impl import (
    _solve_pi_convex_newton,
    multicomponent_self_consistent_metastep_newton,
)
from .finder import CoexistingPhasesFinder


class CanonicalNewtonPhasesFinder(CoexistingPhasesFinder):
    r"""Canonical phase finder using exact inner convex-Newton incompressibility.

    This finder is a drop-in subclass of :class:`CoexistingPhasesFinder` specialized
    for unconstrained canonical mixtures with :class:`~flory.entropy.IdealGasEntropy`
    or :class:`~flory.entropy.IdealGasPolydispersedEntropy` and arbitrary
    :class:`~flory.interaction.InteractionBase` interactions. Instead of updating the
    incompressibility Lagrange multiplier :math:`\xi^{(m)}` explicitly, it solves the
    strictly convex dual pressure problem at each outer step via warm-started damped
    Newton iterations with trust-region clamping, removing the :math:`O(N_\mathrm{S} L_{\max})`
    stiffness for mixtures with large molecular size disparities.
    """

    def __init__(
        self,
        interaction: InteractionBase,
        entropy: EntropyBase,
        ensemble: EnsembleBase,
        constraints: ConstraintBase | tuple[ConstraintBase] | None = None,
        *,
        num_part: int | None = None,
        rng: np.random.Generator | None = None,
        max_steps: int = 100_000,
        convergence_criterion: str = "standard",
        tolerance: float = 1e-5,
        interval: int = 200,
        progress: bool = True,
        random_std: float = 1.0,
        acceptance_Js: float = 0.05,
        acceptance_omega: float = 0.05,
        Js_step_upper_bound: float = 0.2,
        kill_threshold: float = 1e-8,
        revive_scaler: float = 1.0,
        max_revive_per_compartment: int = 0,
        newton_tol: float = 1e-12,
        max_newton_iter: int = 45,
        merge_threshold: float = 1e-3,
        args: dict[str, dict[str, Any]] | None = None,
    ):
        self._validate_supported(entropy, ensemble, constraints)
        self._extract_entropy_params(entropy)
        self._phi_means = np.ascontiguousarray(ensemble.phi_means, dtype=np.float64)
        self._newton_tol = float(newton_tol)
        self._max_newton_iter = int(max_newton_iter)
        self._merge_threshold = float(merge_threshold)
        self._pi = np.zeros(1, dtype=np.float64)
        self._vol_scale = np.ones(1, dtype=np.float64)

        super().__init__(
            interaction=interaction,
            entropy=entropy,
            ensemble=ensemble,
            constraints=constraints,
            num_part=num_part,
            rng=rng,
            max_steps=max_steps,
            convergence_criterion=convergence_criterion,
            tolerance=tolerance,
            interval=interval,
            progress=progress,
            random_std=random_std,
            acceptance_Js=acceptance_Js,
            acceptance_omega=acceptance_omega,
            Js_step_upper_bound=Js_step_upper_bound,
            kill_threshold=kill_threshold,
            revive_scaler=revive_scaler,
            max_revive_per_compartment=max_revive_per_compartment,
            args=args,
        )

    @staticmethod
    def _validate_constraints(
        constraints: ConstraintBase | tuple[ConstraintBase] | None,
    ) -> None:
        if constraints is not None:
            cons_list = (
                [constraints]
                if isinstance(constraints, ConstraintBase)
                else list(constraints)
                if isinstance(constraints, Iterable)
                else [constraints]
            )
            for cons in cons_list:
                if not isinstance(cons, NoConstraint):
                    raise NotImplementedError(
                        "CanonicalNewtonPhasesFinder does not yet support additional "
                        "constraints beyond canonical conservation and incompressibility."
                    )

    @classmethod
    def _validate_supported(
        cls,
        entropy: EntropyBase,
        ensemble: EnsembleBase,
        constraints: ConstraintBase | tuple[ConstraintBase] | None,
    ) -> None:
        if not isinstance(entropy, (IdealGasEntropy, IdealGasPolydispersedEntropy)):
            raise TypeError(
                "CanonicalNewtonPhasesFinder requires IdealGasEntropy or "
                "IdealGasPolydispersedEntropy."
            )
        if not isinstance(ensemble, CanonicalEnsemble):
            raise TypeError(
                "CanonicalNewtonPhasesFinder currently supports only CanonicalEnsemble."
            )
        cls._validate_constraints(constraints)

    def _extract_entropy_params(self, entropy: EntropyBase) -> None:
        self._sizes = np.ascontiguousarray(entropy.sizes, dtype=np.float64)
        if isinstance(entropy, IdealGasPolydispersedEntropy):
            self._comp_to_feat_idx = np.ascontiguousarray(
                np.repeat(
                    np.arange(entropy.num_feat, dtype=np.int32),
                    entropy._num_comp_per_feat,
                ),
                dtype=np.int32,
            )
        else:
            self._comp_to_feat_idx = np.ascontiguousarray(
                np.arange(entropy.num_comp, dtype=np.int32), dtype=np.int32
            )

    def set_entropy(
        self, entropy: EntropyBase, *, if_reset_revive: bool = True, **kwargs
    ) -> None:
        if not isinstance(entropy, (IdealGasEntropy, IdealGasPolydispersedEntropy)):
            raise TypeError(
                "CanonicalNewtonPhasesFinder requires IdealGasEntropy or "
                "IdealGasPolydispersedEntropy."
            )
        super().set_entropy(entropy, if_reset_revive=if_reset_revive, **kwargs)
        self._extract_entropy_params(entropy)

    def set_ensemble(
        self, ensemble: EnsembleBase, *, if_reset_revive: bool = True, **kwargs
    ) -> None:
        if not isinstance(ensemble, CanonicalEnsemble):
            raise TypeError(
                "CanonicalNewtonPhasesFinder currently supports only CanonicalEnsemble."
            )
        super().set_ensemble(ensemble, if_reset_revive=if_reset_revive, **kwargs)
        self._phi_means = np.ascontiguousarray(ensemble.phi_means, dtype=np.float64)

    def set_constraints(
        self,
        constraints: ConstraintBase | tuple[ConstraintBase] | None = None,
        *,
        if_reset_revive: bool = True,
        **kwargs,
    ) -> None:
        self._validate_constraints(constraints)
        super().set_constraints(constraints, if_reset_revive=if_reset_revive, **kwargs)

    def reinitialize_random(self):
        super().reinitialize_random()
        self._pi = np.zeros(self._num_part, dtype=np.float64)
        self._vol_scale = np.ones(self._num_part, dtype=np.float64)

    def reinitialize_from_omegas(self, omegas: np.ndarray):
        super().reinitialize_from_omegas(omegas)
        self._pi = np.zeros(self._num_part, dtype=np.float64)
        self._vol_scale = np.ones(self._num_part, dtype=np.float64)

    def reinitialize_from_phis(self, phis: np.ndarray):
        super().reinitialize_from_phis(phis)
        self._pi = np.zeros(self._num_part, dtype=np.float64)
        self._vol_scale = np.ones(self._num_part, dtype=np.float64)

    def run(
        self,
        *,
        max_steps: float | None = None,
        tolerance: float | None = None,
        interval: int | None = None,
        progress: bool | None = None,
    ) -> Phases:
        r"""Run convex-Newton canonical equilibration to find coexisting phases."""
        if max_steps is None:
            max_steps = self._max_steps
        if tolerance is None:
            tolerance = self._tolerance
        if interval is None:
            interval = self._interval
        if progress is None:
            progress = self._progress

        steps_tracker = int(np.ceil(max_steps / interval))
        steps_inner = max(1, int(np.ceil(max_steps)) // steps_tracker)
        steps = 0

        bar_max = -np.log10(tolerance)
        bar_format = "{desc:<20}: {percentage:3.0f}%|{bar}{r_bar}"
        bar_args = {
            "total": bar_max,
            "disable": not progress,
            "bar_format": bar_format,
        }
        pbar1 = tqdm(**bar_args, position=0, desc="Incompressibility")
        pbar2 = tqdm(**bar_args, position=1, desc="Field Error")
        pbar3 = tqdm(**bar_args, position=2, desc="Volume Error")

        bar_val_func = lambda a: max(
            0, min(round(-np.log10(max(a, 1e-100)), 1), bar_max)
        )

        start_time = time.time()
        max_abs_incomp = 0.0
        max_abs_omega_diff = 0.0
        max_abs_Js_diff = 0.0
        max_constraint_residue = 0.0

        for _ in range(steps_tracker):
            (
                max_abs_incomp,
                max_abs_omega_diff,
                max_abs_Js_diff,
                max_constraint_residue,
                revive_count,
                is_last_step_safe,
            ) = multicomponent_self_consistent_metastep_newton(
                self._interaction,
                self._entropy,
                omegas=self._omegas,
                pi=self._pi,
                vol_scale=self._vol_scale,
                Js=self._Js,
                phis_comp=self._phis_comp,
                phis_feat=self._phis_feat,
                phi_means=self._phi_means,
                sizes=self._sizes,
                comp_to_feat_idx=self._comp_to_feat_idx,
                steps_inner=steps_inner,
                acceptance_Js=self._acceptance_Js,
                Js_step_upper_bound=self._Js_step_upper_bound,
                acceptance_omega=self._acceptance_omega,
                kill_threshold=self._kill_threshold,
                revive_tries=self._revive_count_left,
                revive_scaler=self._revive_scaler,
                newton_tol=self._newton_tol,
                max_newton_iter=self._max_newton_iter,
                merge_threshold=self._merge_threshold,
                rng=self._rng,
            )

            steps += steps_inner
            self._revive_count_left -= revive_count

            if progress:
                pbar1.n = bar_val_func(max_abs_incomp)
                pbar2.n = bar_val_func(max_abs_omega_diff)
                pbar3.n = bar_val_func(max_abs_Js_diff)
                pbar1.refresh()
                pbar2.refresh()
                pbar3.refresh()

            if self._convergence_criterion == "standard":
                if (
                    is_last_step_safe
                    and tolerance > max_abs_incomp
                    and tolerance > max_abs_omega_diff
                    and tolerance > max_abs_Js_diff
                    and tolerance > max_constraint_residue
                ):
                    self._logger.info(
                        "Composition and volumes reached stationary state after %d steps",
                        steps,
                    )
                    break
            else:
                raise ValueError(
                    f"Undefined convergence criterion: {self._convergence_criterion}"
                )

        pbar1.close()
        pbar2.close()
        pbar3.close()

        final_Js = self._Js.copy()
        if final_Js.sum() > 0.0:
            pi_stiff = np.zeros(self._num_part, dtype=np.float64)
            max_abs_incomp = float(
                _solve_pi_convex_newton(
                    self._omegas,
                    final_Js,
                    self._phi_means,
                    self._sizes,
                    self._comp_to_feat_idx,
                    self._pi,
                    self._phis_comp,
                    pi_stiff,
                    self._max_newton_iter,
                    self._newton_tol,
                )
            )
            self._entropy.comp_to_feat(self._phis_feat, self._phis_comp)
            final_Js /= final_Js.sum()
            final_phis_comp = self._phis_comp.copy()
            revive_compartments_by_copy(
                Js=final_Js,
                targets=final_phis_comp,
                threshold=0.0,
                rng=self._rng,
            )
        else:
            final_phis_comp = self._phis_comp.copy()

        self._diagnostics = {
            "steps": steps,
            "time": time.time() - start_time,
            "max_abs_incomp": max_abs_incomp,
            "max_abs_omega_diff": max_abs_omega_diff,
            "max_abs_js_diff": max_abs_Js_diff,
            "max_constraint_residue": max_constraint_residue,
            "revive_count_left": self._revive_count_left,
        }
        return Phases(final_Js, final_phis_comp.T)
