"""Module for a general ensemble of mixture.

.. codeauthor:: Yicheng Qiang <yicheng.qiang@ds.mpg.de>
"""

import numpy as np


class EnsembleBaseCompiled:
    r"""Abstract base class for a general compiled ensemble.

    This abstract class defines the necessary members of a compiled constraint instance.
    This abstract class does not inherit from :class:`abc.ABC`, since the
    :func:`numba.experimental.jitclass` currently does not support some members of
    :class:`abc.ABC`. A compiled class derived from :class:`EnsembleBaseCompiled` is in
    general stateless. In other words, the compiled ensemble instance never managers its
    own data. Note that the methods may change the input arrays inplace to avoid creating
    them each time.
    """

    @property
    def num_comp(self) -> int:
        r"""Number of components :math:`N_\mathrm{C}`."""
        raise NotImplementedError

    def normalize(
        self, phis_comp: np.ndarray, log_Qs: np.ndarray, masks: np.ndarray
    ) -> np.ndarray:
        r"""Normalize the volume fractions of components.

        This method converts the log Boltzmann factors stored in :paramref:`phis_comp`
        into volume fractions of all components :math:`\phi_i^{(m)}` and saves them back
        to :paramref:`phis_comp`, making use of the log single molecule partition
        functions in :paramref:`log_Qs`. The exact form of such normalization depends on
        the ensemble. This method must report the incompressibility
        :math:`\sum_i \phi_i^{(m)} - 1`. Note that this function is only aware of the
        number of components :math:`N_\mathrm{C}`. Mapping from/to features is handled
        by :mod:`~flory.entropy`.

        Args:
            phis_comp:
                Mutable. The 2D array with the size of :math:`N_\mathrm{C} \times N_\mathrm{M}`,
                containing log Boltzmann factors of the components, updated in-place to
                the resulting volume fractions.
            log_Qs:
                Constant. The 1D array with the size of :math:`N_\mathrm{C}`, containing
                log single molecule partition functions of the components.
            masks:
                Constant. The 1D array with the size of :math:`N_\mathrm{M}`, containing the masks to
                mark whether the compartment is living or not.

        Returns:
            : The incompressibility.
        """
        raise NotImplementedError


class EnsembleBase:
    """Base class for a general ensemble of mixture."""

    def __init__(self, num_comp: int):
        r"""
        Args:
            num_comp:
                Number of components :math:`N_\mathrm{C}`.
        """
        if num_comp < 1:
            raise ValueError("Component count must be at least 1")
        self._num_comp = num_comp

    @property
    def num_comp(self) -> int:
        """Component count"""
        return self._num_comp

    def _compiled_impl(self, **kwargs) -> EnsembleBaseCompiled:
        """Implementation of creating a compiled ensemble instance (Interface).

        This interface is meant to be overridden in derived classes. See :meth:`compiled`
        for more information on the compiled ensemble instance.

        Args:
            kwargs:
                Additional arguments required by concrete implementations.
        """
        raise NotImplementedError

    def compiled(self, **kwargs) -> EnsembleBaseCompiled:
        r"""Make a compiled ensemble instance for :class:`~flory.mcmp.finder.CoexistingPhasesFinder`.

        This function requires the implementation of :meth:`_compiled_impl`. The ensemble
        instance is a compiled class, which must implement a list of methods or
        properties. See :class:`EnsembleBaseCompiled` for the list and the detailed
        information. Also see :class:`~flory.ensemble.canonical.CanonicalEnsembleCompiled`
        for an example.

        Args:
            kwargs:
                The keyword arguments for :meth:`_compiled_impl`

        Returns:
            : The compiled ensemble instance.
        """
        return self._compiled_impl(**kwargs)
