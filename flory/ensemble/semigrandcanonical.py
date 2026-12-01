"""Module for semi-grand canonical ensemble of mixture.

.. codeauthor:: Yicheng Qiang <yicheng.qiang@ds.mpg.de>
.. codeauthor:: David Zwicker <david.zwicker@ds.mpg.de>
"""

from __future__ import annotations

import logging

import numpy as np
from numba import bool_, float64, int32
from numba.experimental import jitclass
from numpy.typing import NDArray

from ..common import convert_and_broadcast
from .base import EnsembleBase, EnsembleBaseCompiled


@jitclass(
    [
        ("_num_comp", int32),  # a scalar
        ("_is_canonical", bool_[::1]),  # a boolean array
        ("_constraint", float64[::1]),  # a C-continuous array
    ]
)
class SemiGrandCanonicalEnsembleCompiled(EnsembleBaseCompiled):
    r"""Compiled class for semi-grand canonical ensemble.

    In the semi-grand canonical ensemble, either the average volume or the original
    chemical potentials of components are fixed. Since (translational) entropy is always
    defined for each component, this class is only aware of the component-based
    description of the system.

    If the average volume is fixed, the volume fractions distribution of the components
    in compartments can be obtained by normalizing the Boltzmann factors according to
    the average volume fractions,

        .. math::
            \phi_i^{(m)} &= \frac{\bar{\phi}_i}{Q_i} p_i^{(m)} \\
            Q_i &= \sum_m p_i^{(m)} J_m .

    In the case where the chemical potential is controlled, the volume fractions
    distribution of the components in compartments can be obtained by scaling the
    Boltzmann factors according to the scaled activity,

        .. math::
            \phi_i^{(m)} &= e^{l_i \mu_i - 1} p_i^{(m)} \\

    where :math:`e^{l_i \mu_i - 1}` is the scaled activity, :math:`l_i` is the relative
    volumes of molecules and :math:`\mu_i` is the chemical potentials of the components
    by volume.
    """

    def __init__(self, is_canonical: NDArray[bool], constraint: np.ndarray):
        r"""
        Args:
            is_canonical:
                1D array with the size of :math:`N_\mathrm{C}`, determining which
                components are treated canonically. The number of components
                :math:`N_\mathrm{C}` is inferred from this array.
            constraint:
                1D array with the size of :math:`N_\mathrm{C}`, containing the total
                fractions :math:`\bar\phi_i` for canonical components or the log scaled
                activities :math:`l_i \mu_i - 1` for grand-canonical components.
        """
        self._num_comp = is_canonical.shape[0]
        self._is_canonical = is_canonical
        self._constraint = constraint  # do not affect chis

    @property
    def num_comp(self):
        return self._num_comp

    def normalize(
        self, phis_comp: np.ndarray, log_Qs: np.ndarray, masks: np.ndarray
    ) -> np.ndarray:
        r"""Scale log Boltzmann factors to component fractions.

        Args:
            phis_comp:
                Mutable component log Boltzmann factors, updated in-place to component
                fractions.
            log_Qs:
                Log single molecule partition functions of components. This parameter is
                unused for grand canonical components.
            masks:
                Masks indicating whether compartments are active.

        Returns:
            The incompressibility in each compartment.
        """
        num_part = masks.shape[0]
        incomp = -1.0 * np.ones((num_part,))
        for itr_comp in range(self._num_comp):
            c_val = self._constraint[itr_comp]
            if self._is_canonical[itr_comp]:
                # treat component as canonical
                log_q = log_Qs[itr_comp]
                for itr_part in range(num_part):
                    if masks[itr_part] > 0.0:
                        val = c_val * np.exp(phis_comp[itr_comp, itr_part] - log_q)
                        phis_comp[itr_comp, itr_part] = val
                        incomp[itr_part] += val
                    else:
                        phis_comp[itr_comp, itr_part] = 0.0
            else:
                # treat component as grand-canonical (c_val is log scaled activity)
                for itr_part in range(num_part):
                    if masks[itr_part] > 0.0:
                        val = np.exp(c_val + phis_comp[itr_comp, itr_part])
                        phis_comp[itr_comp, itr_part] = val
                        incomp[itr_part] += val
                    else:
                        phis_comp[itr_comp, itr_part] = 0.0
        for itr_part in range(num_part):
            incomp[itr_part] *= masks[itr_part]
        return incomp


class SemiGrandCanonicalEnsemble(EnsembleBase):
    r"""Semi-grand canonical ensemble where composition or potentials are fixed."""

    def __init__(
        self,
        num_comp: int,
        is_canonical: bool | NDArray[bool],
        constraint: np.ndarray,
    ):
        r"""
        Args:
            num_comp:
                Number of components :math:`N_\mathrm{C}`.
            is_canonical:
                Boolean array deciding whether a component has constrained total amount
                (``True``, treated canonical) or constrained chemical potentials
                (``False``, treated grand-canonical).
            constraint:
                Value of the constraint for each component. For canonical components
                this constraint is the mean concentration, whereas for grand-canonical
                components the constraint is the scaled activity
                :math:`e^{l_i \mu_i - 1}`.
        """
        super().__init__(num_comp)
        self._logger = logging.getLogger(self.__class__.__name__)

        shape = (num_comp,)
        self._is_canonical = convert_and_broadcast(is_canonical, shape, dtype=bool)
        self._log_scaled_activities = np.full(shape, np.nan, dtype=float)
        # using the setter here also runs the check on the total fractions
        self.constraint = convert_and_broadcast(constraint, shape)

    def _check(self):
        """Internal consistency check"""
        if self._constraint[self._is_canonical].sum() > 1.0:
            self._logger.warning(
                "The sum of canonical constraints exceeds 1. The iteration may never "
                "converge in an incompressible system."
            )

    @property
    def is_canonical(self) -> NDArray[bool]:
        r"""Boolean array marking canonical components."""
        return self._is_canonical

    @is_canonical.setter
    def is_canonical(self, is_canonical_new: NDArray[bool]):
        r"""Set constraints of components.

        Args:
            is_canonical_new:
                Updated list of components treated canonically.
        """
        shape = (self.num_comp,)
        self._is_canonical = convert_and_broadcast(is_canonical_new, shape)
        self._check()

    @property
    def constraint(self) -> np.ndarray:
        r"""The constraints of the components."""
        return self._constraint

    @constraint.setter
    def constraint(self, constraint_new: np.ndarray):
        r"""Set constraints of components.

        Args:
            constraint_new:
                Updated constraints.
        """
        shape = (self.num_comp,)
        self._constraint = convert_and_broadcast(constraint_new, shape, dtype=float)
        self._log_scaled_activities = np.full(shape, np.nan, dtype=float)
        self._check()

    def set_chemical_potential(
        self, comp_id: int, mu: float, size: float = 1.0
    ) -> None:
        r"""Set scaled constraint from chemical potentials by volume.

        Args:
            comp_id:
                Id of the component that is affected.
            mu:
                The chemical potential by volume, :math:`\mu_i`.
            size:
                The relative molecule volume :math:`l_i = \nu_i/\nu` with respect to the
                volume of a reference molecule :math:`\nu`.
        """
        if self.is_canonical[comp_id]:
            raise ValueError(f"Component {comp_id} is set to `canonical`")
        log_act = float(size * mu - 1.0)
        self._log_scaled_activities[comp_id] = log_act
        with np.errstate(over="ignore", under="ignore"):
            self.constraint[comp_id] = np.exp(log_act)

    def _compiled_impl(self) -> SemiGrandCanonicalEnsembleCompiled:
        """Implementation of creating a compiled ensemble instance.

        This method overwrites the interface
        :meth:`~flory.ensemble.base.EnsembleBase._compiled_impl` in
        :class:`~flory.ensemble.base.EnsembleBase`.

        Returns:
            : Instance of :class:`SemiGrandCanonicalEnsembleCompiled`.
        """
        compiled_constraint = self._constraint.astype(np.float64).copy()
        with np.errstate(divide="ignore", over="ignore", under="ignore"):
            for itr_comp in range(self.num_comp):
                if not self._is_canonical[itr_comp]:
                    log_act = self._log_scaled_activities[itr_comp]
                    if not np.isnan(log_act) and self._constraint[itr_comp] == np.exp(
                        log_act
                    ):
                        compiled_constraint[itr_comp] = log_act
                    else:
                        compiled_constraint[itr_comp] = np.log(
                            self._constraint[itr_comp]
                        )

        return SemiGrandCanonicalEnsembleCompiled(
            is_canonical=np.ascontiguousarray(self._is_canonical, dtype=np.bool_),
            constraint=np.ascontiguousarray(compiled_constraint, dtype=np.float64),
        )
