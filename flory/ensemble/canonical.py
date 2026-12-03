"""Module for canonical ensemble of mixture.

.. codeauthor:: Yicheng Qiang <yicheng.qiang@ds.mpg.de>
"""

from __future__ import annotations

import logging

import numpy as np
from numba import float64, int32
from numba.experimental import jitclass

from ..common import convert_and_broadcast
from .base import EnsembleBase, EnsembleBaseCompiled


@jitclass(
    [
        ("_num_comp", int32),  # a scalar
        ("_phi_means", float64[::1]),  # a C-continuous array
    ]
)
class CanonicalEnsembleCompiled(EnsembleBaseCompiled):
    r"""Compiled class for canonical ensemble.

    In canonical ensemble, the average volume fractions of the components are fixed.
    Therefore, the volume fractions distribution of the components in compartments can be
    obtained by normalizing the Boltzmann factors according to the average volume
    fractions,

        .. math::
            \phi_i^{(m)} &= \frac{\bar{\phi}_i}{Q_i} p_i^{(m)} \\
            Q_i &= \sum_m p_i^{(m)} J_m .

    **Log-space Scaling**: To improve numerical stability and precision when dealing with
    very large or very small partition functions, this class performs calculations in
    log-space. The Boltzmann factors and partition functions are represented as logarithms,
    and the normalization is computed as:

        .. math::
            \phi_i^{(m)} = \bar{\phi}_i \exp(\log p_i^{(m)} - \log Q_i)

    This avoids overflow/underflow issues inherent in direct computation with
    exponentially-weighted values, which is especially important for systems with large
    free energy differences.

    Since (translational) entropy is always defined for each component, this class is only
    aware of the component-based description of the system.
    """

    def __init__(self, phi_means: np.ndarray):
        r"""
        Args:
            phi_means:
                1D array with the size of :math:`N_\mathrm{C}`, containing the mean volume
                fractions of the components, :math:`\bar{\phi}_i`. The number of
                components :math:`N_\mathrm{C}` is inferred from this array.
        """
        self._num_comp = phi_means.shape[0]
        self._phi_means = phi_means  # do not affect chis

    @property
    def num_comp(self):
        return self._num_comp

    def normalize(
        self, phis_comp: np.ndarray, log_Qs: np.ndarray, masks: np.ndarray
    ) -> np.ndarray:
        r"""Normalize component fractions in canonical ensemble.

        Args:
            phis_comp:
                Mutable component log Boltzmann factors, updated in-place to normalized
                fractions.
            log_Qs:
                Log single molecule partition functions of components.
            masks:
                Masks indicating whether compartments are active.

        Returns:
            The incompressibility in each compartment.
        """
        num_part = masks.shape[0]
        incomp = -1.0 * np.ones((num_part,))
        for itr_comp in range(self._num_comp):
            phi_mean = self._phi_means[itr_comp]
            log_q = log_Qs[itr_comp]
            for itr_part in range(num_part):
                if masks[itr_part] > 0.0:
                    val = phi_mean * np.exp(phis_comp[itr_comp, itr_part] - log_q)
                    phis_comp[itr_comp, itr_part] = val
                    incomp[itr_part] += val
                else:
                    phis_comp[itr_comp, itr_part] = 0.0
        for itr_part in range(num_part):
            incomp[itr_part] *= masks[itr_part]
        return incomp


class CanonicalEnsemble(EnsembleBase):
    r"""Class for an canonical ensemble that the average volume fractions are conserved.

    The particular form of the conservation law reads

    .. math::
        \bar{\phi}_i = \frac{\sum_m \phi_i^{(m)} J_m }{\sum_m J_m}.
    """

    def __init__(self, num_comp: int, phi_means: np.ndarray | None = None):
        r"""
        Args:
            num_comp:
                Number of components :math:`N_\mathrm{C}`.
            phi_means:
                The average volume fractions of the components :math:`\bar{\phi}_i`. If
                omitted, an equimolar system is initialized.
        """
        super().__init__(num_comp)
        self._logger = logging.getLogger(self.__class__.__name__)

        if phi_means is None:
            self.phi_means = np.full(num_comp, 1 / num_comp)
        else:
            self.phi_means = convert_and_broadcast(phi_means, (num_comp,), dtype=float)

    @property
    def phi_means(self) -> np.ndarray:
        r"""The average volume fractions of the components :math:`\bar{\phi}_i`."""
        return self._phi_means

    @phi_means.setter
    def phi_means(self, phi_means_new: np.ndarray):
        r"""Set the average volume fractions.

        Args:
            phi_means_new:
                Updated average volume fractions :math:`\bar{\phi}_i`.
        """
        phi_means_new = np.array(phi_means_new)  # copy data
        self._phi_means = convert_and_broadcast(phi_means_new, (self.num_comp,))

        if not np.isclose(self._phi_means.sum(), 1.0):
            self._logger.warning(
                "The sum of phi_means is not 1. In incompressible system the iteration may never converge."
            )

    def _compiled_impl(self) -> CanonicalEnsembleCompiled:  # type: ignore
        """Implementation of creating a compiled ensemble instance.

        This method overwrites the interface
        :meth:`~flory.ensemble.base.EnsembleBase._compiled_impl` in
        :class:`~flory.ensemble.base.EnsembleBase`.

        Returns:
            : Instance of :class:`CanonicalEnsembleCompiled`.
        """
        return CanonicalEnsembleCompiled(self._phi_means)
