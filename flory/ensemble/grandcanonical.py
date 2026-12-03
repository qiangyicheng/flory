"""Module for grand canonical ensemble of mixture.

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
        ("_log_scaled_activity", float64[::1]),  # a C-continuous array
    ]
)
class GrandCanonicalEnsembleCompiled(EnsembleBaseCompiled):
    r"""Compiled class for grand canonical ensemble.

    In grand canonical ensemble, the original chemical potentials of the components are fixed.
    Therefore, the volume fractions distribution of the components in compartments can be
    obtained by scaling the Boltzmann factors according to the scaled activity,

        .. math::
            \phi_i^{(m)} &= e^{l_i \mu_i - 1} p_i^{(m)} = \exp\bigl((l_i \mu_i - 1) + \ln p_i^{(m)}\bigr)

    where :math:`e^{l_i \mu_i - 1}` is the scaled activity, :math:`l_i` is the relative
    volumes of molecules and :math:`\mu_i` is the chemical potentials of the components by
    volume. Since (translational) entropy is always defined for each component, this class
    is only aware of the component-based description of the system.
    """

    def __init__(self, log_scaled_activity: np.ndarray):
        r"""
        Args:
            log_scaled_activity:
                1D array with the size of :math:`N_\mathrm{C}`, containing the log scaled
                activities of the components, :math:`l_i \mu_i - 1`. The number of
                components :math:`N_\mathrm{C}` is inferred from this array.
        """
        self._num_comp = log_scaled_activity.shape[0]
        self._log_scaled_activity = log_scaled_activity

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
                unused for grand canonical normalization.
            masks:
                Masks indicating whether compartments are active.

        Returns:
            The incompressibility in each compartment.
        """
        num_part = masks.shape[0]
        incomp = -1.0 * np.ones((num_part,))
        for itr_comp in range(self._num_comp):
            log_act = self._log_scaled_activity[itr_comp]
            for itr_part in range(num_part):
                if masks[itr_part] > 0.0:
                    val = np.exp(log_act + phis_comp[itr_comp, itr_part])
                    phis_comp[itr_comp, itr_part] = val
                    incomp[itr_part] += val
                else:
                    phis_comp[itr_comp, itr_part] = 0.0
        for itr_part in range(num_part):
            incomp[itr_part] *= masks[itr_part]
        return incomp


class GrandCanonicalEnsemble(EnsembleBase):
    r"""Class for an grand canonical ensemble that the chemical potentials are fixed."""

    def __init__(
        self,
        num_comp: int,
        scaled_activity: np.ndarray,
    ):
        r"""
        Args:
            num_comp:
                Number of components :math:`N_\mathrm{C}`.
            scaled_activity:
                The scaled activities of the components :math:`e^{l_i \mu_i - 1}`.
        """
        super().__init__(num_comp)
        self._logger = logging.getLogger(self.__class__.__name__)
        self._scaled_activity = convert_and_broadcast(
            scaled_activity, (num_comp,), dtype=float
        )
        self._log_scaled_activity: np.ndarray | None = None

    @property
    def scaled_activity(self) -> np.ndarray:
        r"""The scaled activities of the components :math:`e^{l_i \mu_i - 1}`."""
        return self._scaled_activity

    @scaled_activity.setter
    def scaled_activity(self, scaled_activity_new: np.ndarray):
        r"""Set scaled activities of components.

        Args:
            scaled_activity_new:
                Updated scaled activities :math:`e^{l_i \mu_i - 1}`.
        """
        self._scaled_activity = convert_and_broadcast(
            scaled_activity_new, (self.num_comp,), dtype=float
        )
        self._log_scaled_activity = None

    @classmethod
    def from_chemical_potential(
        cls, num_comp: int, mus: np.ndarray, sizes: np.ndarray | None = None
    ):
        r"""Create grand canonical ensemble from chemical potentials by volume.

        Args:
            num_comp:
                Number of components :math:`N_\mathrm{C}`.
            mus:
                The chemical potentials by volume :math:`\mu_i`.
            sizes:
                The relative molecule volumes :math:`l_i = \nu_i/\nu` with respect to the
                volume of a reference molecule :math:`\nu`. It is treated as all-one
                vector by default.

        Returns:
            Instance of :class:`GrandCanonicalEnsemble` with activities corresponding to
            :paramref:`mus`.
        """
        mus = convert_and_broadcast(mus, (num_comp,), dtype=float)

        if sizes is None:
            sizes = np.ones_like(mus)
        else:
            sizes = convert_and_broadcast(sizes, (num_comp,), dtype=float)

        log_scaled_activity = (sizes * mus - 1.0).astype(np.float64)
        with np.errstate(over="ignore", under="ignore"):
            scaled_activity = np.exp(log_scaled_activity)
        obj = cls(num_comp, scaled_activity)
        obj._log_scaled_activity = log_scaled_activity
        return obj

    def _compiled_impl(self) -> GrandCanonicalEnsembleCompiled:
        """Implementation of creating a compiled ensemble instance.

        This method overwrites the interface
        :meth:`~flory.ensemble.base.EnsembleBase._compiled_impl` in
        :class:`~flory.ensemble.base.EnsembleBase`.

        Returns:
            : Instance of :class:`GrandCanonicalEnsembleCompiled`.
        """
        with np.errstate(divide="ignore", over="ignore", under="ignore"):
            log_scaled_activity = np.log(self._scaled_activity).astype(np.float64)
            if self._log_scaled_activity is not None:
                unchanged = self._scaled_activity == np.exp(self._log_scaled_activity)
                log_scaled_activity = np.where(
                    unchanged, self._log_scaled_activity, log_scaled_activity
                )
        return GrandCanonicalEnsembleCompiled(
            np.ascontiguousarray(log_scaled_activity, dtype=np.float64)
        )
