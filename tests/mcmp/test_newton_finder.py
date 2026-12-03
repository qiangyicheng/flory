"""Tests for CanonicalNewtonPhasesFinder and exact convex-Newton incompressibility."""

import numpy as np
import pytest
from helpers import assert_phases_allclose

import flory
from flory.mcmp._finder_newton_impl import _solve_pi_convex_newton


def test_newton_finder_validation_errors():
    """Unsupported ensembles or extra constraints must raise clear errors."""
    num_comp = 3
    chis = np.array([[0.0, 3.5, 0.0], [3.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    phi_means = np.array([0.3, 0.3, 0.4])
    sizes = np.array([1.0, 2.0, 1.0])
    fh = flory.FloryHuggins(num_comp, chis, sizes)
    canonical = flory.CanonicalEnsemble(num_comp, phi_means)
    gc = flory.GrandCanonicalEnsemble.from_chemical_potential(
        num_comp, [0.0, 0.0, 0.0], sizes
    )
    sgc = flory.SemiGrandCanonicalEnsemble(
        num_comp, is_canonical=True, constraint=phi_means
    )
    cons_global = flory.LinearGlobalConstraint(num_comp, [-1.0, 0.0, 1.0], 0.0)
    cons_local = flory.LinearLocalConstraint(num_comp, [-1.0, 0.0, 1.0], 0.0)

    with pytest.raises(TypeError):
        flory.CanonicalNewtonPhasesFinder(fh.interaction, fh.entropy, gc)

    with pytest.raises(TypeError):
        flory.CanonicalNewtonPhasesFinder(fh.interaction, fh.entropy, sgc)

    with pytest.raises(NotImplementedError):
        flory.CanonicalNewtonPhasesFinder(
            fh.interaction, fh.entropy, canonical, cons_global
        )

    with pytest.raises(NotImplementedError):
        flory.CanonicalNewtonPhasesFinder(
            fh.interaction, fh.entropy, canonical, [cons_local]
        )

    finder = flory.CanonicalNewtonPhasesFinder(
        fh.interaction, fh.entropy, canonical, flory.NoConstraint(num_comp)
    )
    with pytest.raises(TypeError):
        finder.set_ensemble(gc)
    with pytest.raises(NotImplementedError):
        finder.set_constraints(cons_global)


def test_solve_pi_convex_newton_extreme_sizes_and_dead_compartments():
    """Inner convex-Newton solver enforces incompressibility and mass balance for L up to 1000."""
    sizes = np.array([1.0, 200.0, 1000.0, 50.0], dtype=np.float64)
    phi_means = np.array([0.65, 0.25, 0.10, 0.0], dtype=np.float64)
    comp_to_feat_idx = np.arange(4, dtype=np.int32)
    omegas = np.array(
        [
            [0.0, 0.5, -0.4, 0.1],
            [0.0, -4.0, -3.95, 1.5],
            [0.0, 8.0, 8.005, -2.0],
            [0.0, 1.0, 2.0, 3.0],
        ],
        dtype=np.float64,
    )
    Js = np.array([0.0, 1.5, 0.7, 0.8], dtype=np.float64)
    pi = np.zeros(4, dtype=np.float64)
    phis_comp = np.zeros((4, 4), dtype=np.float64)
    pi_stiff = np.zeros(4, dtype=np.float64)

    max_inc = _solve_pi_convex_newton(
        omegas,
        Js,
        phi_means,
        sizes,
        comp_to_feat_idx,
        pi,
        phis_comp,
        pi_stiff,
        60,
        1e-12,
    )
    assert np.isfinite(max_inc)
    assert max_inc < 1e-12
    assert np.all(np.isfinite(pi))
    assert np.all(np.isfinite(phis_comp))
    assert np.all(np.isfinite(pi_stiff))
    assert pi_stiff[0] == 0.0
    assert np.all(pi_stiff >= 0.0)
    assert np.all(phis_comp[:, 0] == 0.0)
    assert np.all(phis_comp[3, :] == 0.0)
    np.testing.assert_allclose(phis_comp[:, 1:].sum(axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose((phis_comp @ Js) / Js.sum(), phi_means, atol=1e-13)


def test_newton_finder_asymmetric_ternary():
    """CanonicalNewtonPhasesFinder matches the exact asymmetric ternary reference."""
    num_comp = 3
    chis = np.array([[3.27, -0.34, 0], [-0.34, -3.96, 0], [0, 0, 0]])
    phi_means = np.array([0.16, 0.55, 0.29])
    sizes = np.array([2.0, 2.0, 1.0])

    volumes_ref = np.array([0.63348903, 0.36651097])
    phis_ref = np.array(
        [[0.07578904, 0.81377563, 0.11043533], [0.30555285, 0.09408195, 0.60036519]]
    )

    fh = flory.FloryHuggins(num_comp, chis, sizes)
    ensemble = flory.CanonicalEnsemble(num_comp, phi_means)

    newton_finder = flory.CanonicalNewtonPhasesFinder(
        fh.interaction,
        fh.entropy,
        ensemble,
        num_part=12,
        tolerance=1e-7,
        progress=False,
        rng=np.random.default_rng(42),
    )
    phases_newton = newton_finder.run().get_clusters().sort().normalize()

    np.testing.assert_allclose(phases_newton.volumes, volumes_ref, rtol=1e-5)
    np.testing.assert_allclose(phases_newton.fractions, phis_ref, rtol=1e-5)
    assert fh.equilibration_error(phases_newton.fractions).max() < 1e-5
    assert fh.num_unstable_modes(phases_newton.fractions).sum() == 0
    assert newton_finder.diagnostics["max_abs_incomp"] < 1e-11
    assert newton_finder.diagnostics["max_abs_omega_diff"] < 1e-7
    assert newton_finder.diagnostics["max_abs_js_diff"] < 1e-7
    assert "time" in newton_finder.diagnostics


@pytest.mark.slow
@pytest.mark.no_cover
def test_newton_finder_consistency_with_standard():
    """CanonicalNewtonPhasesFinder agrees with CoexistingPhasesFinder on ternary and polydisperse cases."""
    num_comp = 3
    chis = np.array([[3.27, -0.34, 0], [-0.34, -3.96, 0], [0, 0, 0]])
    phi_means = np.array([0.16, 0.55, 0.29])
    sizes = np.array([2.0, 2.0, 1.0])

    fh = flory.FloryHuggins(num_comp, chis, sizes)
    ensemble = flory.CanonicalEnsemble(num_comp, phi_means)

    phases_newton = (
        flory.CanonicalNewtonPhasesFinder(
            fh.interaction,
            fh.entropy,
            ensemble,
            num_part=12,
            tolerance=1e-7,
            progress=False,
            rng=np.random.default_rng(42),
        )
        .run()
        .get_clusters()
        .sort()
        .normalize()
    )
    phases_std = (
        flory.CoexistingPhasesFinder(
            fh.interaction,
            fh.entropy,
            ensemble,
            num_part=12,
            tolerance=1e-7,
            progress=False,
            rng=np.random.default_rng(42),
        )
        .run()
        .get_clusters()
        .sort()
        .normalize()
    )
    assert_phases_allclose(phases_newton, phases_std, tol=1e-4)

    # Polydispersed block interaction consistency
    num_feat = 2
    chis_feat = [[0.0, 4.0], [4.0, 0.0]]
    phi_means_p = [0.2, 0.3, 0.2, 0.3]
    sizes_p = [1.0, 2.0, 1.0, 2.0]
    num_comp_per_feat = [2, 2]
    num_comp_p = int(np.sum(num_comp_per_feat))

    interaction = flory.FloryHugginsBlockInteraction(
        num_feat, chis_feat, num_comp_per_feat
    )
    entropy = flory.IdealGasPolydispersedEntropy(num_feat, sizes_p, num_comp_per_feat)
    ensemble_p = flory.CanonicalEnsemble(num_comp_p, phi_means_p)

    phases_poly_newton = (
        flory.CanonicalNewtonPhasesFinder(
            interaction,
            entropy,
            ensemble_p,
            num_part=12,
            tolerance=1e-6,
            progress=False,
            rng=np.random.default_rng(11),
        )
        .run()
        .get_clusters()
        .sort()
        .normalize()
    )
    phases_poly_std = (
        flory.CoexistingPhasesFinder(
            interaction,
            entropy,
            ensemble_p,
            num_part=12,
            tolerance=1e-6,
            progress=False,
            rng=np.random.default_rng(11),
        )
        .run()
        .get_clusters()
        .sort()
        .normalize()
    )
    assert_phases_allclose(phases_poly_newton, phases_poly_std, tol=1e-3)


@pytest.mark.parametrize("chi", [8.0, 10.0, 15.0])
def test_newton_finder_symmetric_strong_chi(chi: float):
    """Symmetric strong-chi mixture converges with exact chemical potential and pressure balance."""
    num_comp = 4
    size = 1.2
    chis = chi - np.identity(num_comp) * chi
    phi_means = np.ones(num_comp) / num_comp
    sizes = np.ones(num_comp) * size

    phi_l = np.exp(-size * chi)
    phi_h = 1.0 - (num_comp - 1) * phi_l
    volumes_ref = np.ones(num_comp) / num_comp
    phis_ref = phi_l + np.identity(num_comp) * (phi_h - phi_l)

    fh = flory.FloryHuggins(num_comp, chis, sizes)
    ensemble = flory.CanonicalEnsemble(num_comp, phi_means)
    finder = flory.CanonicalNewtonPhasesFinder(
        fh.interaction,
        fh.entropy,
        ensemble,
        num_part=16,
        tolerance=1e-7,
        progress=False,
        rng=np.random.default_rng(7),
    )
    phases = finder.run().get_clusters().sort().normalize()

    assert finder.diagnostics["max_abs_omega_diff"] < 1e-7
    assert finder.diagnostics["max_abs_js_diff"] < 1e-7
    np.testing.assert_allclose(phases.volumes, volumes_ref, rtol=1e-2, atol=1e-5)
    np.testing.assert_allclose(phases.fractions, phis_ref, rtol=1e-2, atol=1e-5)

    exchange_mus = fh.exchange_chemical_potentials(phases.fractions, 0)
    for mus in exchange_mus:
        np.testing.assert_allclose(mus, exchange_mus[0], rtol=1e-2, atol=1e-5)
    pressures = fh.pressure(phases.fractions, 0)
    for p in pressures:
        np.testing.assert_allclose(p, pressures[0], rtol=1e-2, atol=1e-5)
    assert fh.num_unstable_modes(phases.fractions).sum() == 0


def test_newton_finder_polydispersed():
    """Polydispersed block interaction and entropy converge to thermodynamic equilibrium."""
    num_feat = 2
    chis_feat = [[0.0, 4.0], [4.0, 0.0]]
    phi_means = [0.2, 0.3, 0.2, 0.3]
    sizes = [1.0, 2.0, 1.0, 2.0]
    num_comp_per_feat = [2, 2]
    num_comp = int(np.sum(num_comp_per_feat))

    interaction = flory.FloryHugginsBlockInteraction(
        num_feat, chis_feat, num_comp_per_feat
    )
    entropy = flory.IdealGasPolydispersedEntropy(num_feat, sizes, num_comp_per_feat)
    ensemble = flory.CanonicalEnsemble(num_comp, phi_means)

    newton_finder = flory.CanonicalNewtonPhasesFinder(
        interaction,
        entropy,
        ensemble,
        num_part=12,
        tolerance=1e-6,
        progress=False,
        rng=np.random.default_rng(11),
    )
    phases_newton = newton_finder.run().get_clusters().sort().normalize()

    assert phases_newton.num_phases == 2
    assert newton_finder.diagnostics["max_abs_incomp"] < 1e-11
    np.testing.assert_allclose(phases_newton.mean_fractions, phi_means, atol=1e-11)
    fh_equiv = flory.FloryHuggins(num_comp, interaction.chis, sizes)
    assert fh_equiv.equilibration_error(phases_newton.fractions).max() < 1e-5


def test_newton_finder_reuse_reinit_and_zero_component():
    """Test set_interaction/set_entropy/set_ensemble, reinit methods, and zero phi_mean."""
    num_comp = 3
    chis = np.array([[0.0, 3.5, 0.0], [3.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    phi_means = np.array([0.5, 0.5, 0.0])
    sizes = np.array([1.0, 2.0, 5.0])

    fh = flory.FloryHuggins(num_comp, chis, sizes)
    ensemble = flory.CanonicalEnsemble(num_comp, phi_means)
    finder = flory.CanonicalNewtonPhasesFinder(
        fh.interaction,
        fh.entropy,
        ensemble,
        num_part=8,
        tolerance=1e-6,
        progress=False,
        rng=np.random.default_rng(3),
    )

    # Reinitialize from phis and omegas
    init_phis = np.full((num_comp, 8), 1.0 / num_comp)
    init_phis[0, :4] = 0.8
    init_phis[1, :4] = 0.2
    init_phis[2, :] = 0.0
    finder.reinitialize_from_phis(init_phis)
    phases = finder.run().get_clusters().sort().normalize()
    assert phases.num_phases == 2
    np.testing.assert_allclose(phases.fractions[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(phases.mean_fractions, phi_means, atol=1e-11)

    # Update interaction, entropy, ensemble and reinitialize from omegas
    fh.sizes = np.array([1.5, 1.5, 1.0])
    finder.set_interaction(fh.interaction)
    finder.set_entropy(fh.entropy)
    finder.set_ensemble(flory.CanonicalEnsemble(num_comp, [0.4, 0.4, 0.2]))
    finder.reinitialize_from_omegas(
        np.random.default_rng(5).normal(0.0, 1.0, (num_comp, 8))
    )
    phases2 = finder.run().get_clusters().sort().normalize()
    np.testing.assert_allclose(phases2.mean_fractions, [0.4, 0.4, 0.2], atol=1e-11)
    assert fh.equilibration_error(phases2.fractions).max() < 1e-4


def _min_scaled_hessian_eig(
    phi: np.ndarray, chis: np.ndarray, sizes: np.ndarray
) -> float:
    """Minimum eigenvalue of the simplex-projected Hessian under congruent scaling.

    By Sylvester's Law of Inertia, H = diag(1/(phi*L)) + chi is positive definite on
    sum(dphi) = 0 iff I + diag(s) chi diag(s) (with s_i = sqrt(phi_i * L_i)) is
    positive definite on s^T y = 0. This avoids 1/phi overflow when phi_i << 1e-18.
    """
    s = np.sqrt(np.maximum(phi * sizes, 0.0))
    n = len(s)
    m_scaled = np.eye(n) + (s[:, None] * chis) * s[None, :]
    u = s / np.linalg.norm(s)
    proj = np.eye(n) - np.outer(u, u)
    return float(np.linalg.eigvalsh(proj @ m_scaled @ proj + np.outer(u, u)).min())


def test_newton_finder_stiff_long_chains_issue_55():
    """Issue #55 regression: M=30 long chains (L in [80, 250]) converge to exact 3-phase equilibrium."""
    rng = np.random.default_rng(730)
    M = 30
    L = rng.uniform(80.0, 250.0, size=M)
    L_full = np.concatenate(([1.0], L))

    A = rng.normal(0.0, 0.25, size=(M, 1))
    B = np.zeros((M, 3), dtype=np.float64)
    for i in range(M):
        B[i, i % 3] = rng.uniform(0.65, 0.90)
        B[i, (i + 1) % 3] = rng.uniform(0.0, 0.10)

    J = np.zeros((M + 1, M + 1), dtype=np.float64)
    J[1:, 1:] = A @ A.T - B @ B.T
    d = np.diag(J)
    chi = J - 0.5 * (d[:, None] + d[None, :])
    phi_bar = np.concatenate(([0.70], np.full(M, 0.30 / M)))

    fh = flory.FloryHuggins(M + 1, chi, L_full)
    ensemble = flory.CanonicalEnsemble(M + 1, phi_bar)
    finder = flory.CanonicalNewtonPhasesFinder(
        fh.interaction,
        fh.entropy,
        ensemble,
        num_part=8,
        max_steps=10_000,
        tolerance=1e-5,
        progress=False,
        rng=np.random.default_rng(1),
    )
    phases = finder.run().get_clusters().sort().normalize()

    assert finder.diagnostics["max_abs_incomp"] < 1e-10
    assert finder.diagnostics["max_abs_omega_diff"] < 1e-5
    assert finder.diagnostics["max_abs_js_diff"] < 1e-5
    assert phases.num_phases >= 3
    np.testing.assert_allclose(phases.fractions.sum(axis=1), 1.0, atol=1e-11)
    np.testing.assert_allclose(phases.mean_fractions, phi_bar, atol=1e-11)
    assert fh.equilibration_error(phases.fractions).max() < 1e-4
    for phi_phase in phases.fractions:
        assert _min_scaled_hessian_eig(phi_phase, chi, L_full) > 0.0


def test_newton_finder_extreme_chain_lengths_1000():
    """Mixture with solvent (L=1) and polymers up to L=1000 converges cleanly."""
    rng = np.random.default_rng(101)
    M = 9
    L = np.geomspace(10.0, 1000.0, M)
    L_full = np.concatenate(([1.0], L))

    B = np.zeros((M, 2), dtype=np.float64)
    for i in range(M):
        B[i, i % 2] = 0.8
    J = np.zeros((M + 1, M + 1), dtype=np.float64)
    J[1:, 1:] = -(B @ B.T)
    d = np.diag(J)
    chi = J - 0.5 * (d[:, None] + d[None, :])
    phi_bar = np.concatenate(([0.75], np.full(M, 0.25 / M)))

    fh = flory.FloryHuggins(M + 1, chi, L_full)
    ensemble = flory.CanonicalEnsemble(M + 1, phi_bar)
    finder = flory.CanonicalNewtonPhasesFinder(
        fh.interaction,
        fh.entropy,
        ensemble,
        num_part=8,
        max_steps=10_000,
        tolerance=1e-5,
        progress=False,
        rng=rng,
    )
    phases = finder.run().get_clusters().sort().normalize()

    assert finder.diagnostics["max_abs_incomp"] < 1e-10
    assert finder.diagnostics["max_abs_omega_diff"] < 1e-5
    assert finder.diagnostics["max_abs_js_diff"] < 1e-5
    assert phases.num_phases >= 2
    np.testing.assert_allclose(phases.fractions.sum(axis=1), 1.0, atol=1e-11)
    np.testing.assert_allclose(phases.mean_fractions, phi_bar, atol=1e-11)
    assert fh.equilibration_error(phases.fractions).max() < 1e-4
    for phi_phase in phases.fractions:
        assert _min_scaled_hessian_eig(phi_phase, chi, L_full) > 0.0


def test_newton_finder_single_phase_and_dense_goe():
    """Verify both homogeneous single-phase collapse and dense multi-phase GOE coexistence."""
    # Single-phase homogeneous mixture
    chi_hom = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.3], [0.2, 0.3, 0.0]])
    phi_hom = np.array([0.3, 0.3, 0.4])
    sizes_hom = np.array([1.0, 2.0, 1.0])
    fh_hom = flory.FloryHuggins(3, chi_hom, sizes_hom)
    f_hom = flory.CanonicalNewtonPhasesFinder(
        fh_hom.interaction,
        fh_hom.entropy,
        flory.CanonicalEnsemble(3, phi_hom),
        num_part=12,
        tolerance=1e-6,
        progress=False,
        rng=np.random.default_rng(1),
    )
    p_hom = f_hom.run().get_clusters().sort().normalize()
    assert p_hom.num_phases == 1
    np.testing.assert_allclose(p_hom.fractions[0], phi_hom, atol=1e-6)

    # Dense flat-spectrum GOE mixture (M=20, L=5)
    rng = np.random.default_rng(99)
    M = 20
    G = rng.normal(0.0, 1.5, size=(M, M))
    chi_goe = 0.5 * (G + G.T)
    np.fill_diagonal(chi_goe, 0.0)
    phi_goe = np.full(M, 1.0 / M)
    sizes_goe = np.full(M, 5.0)
    fh_goe = flory.FloryHuggins(M, chi_goe, sizes_goe)
    f_goe = flory.CanonicalNewtonPhasesFinder(
        fh_goe.interaction,
        fh_goe.entropy,
        flory.CanonicalEnsemble(M, phi_goe),
        num_part=24,
        max_steps=10_000,
        tolerance=1e-5,
        progress=False,
        rng=np.random.default_rng(1),
    )
    p_goe = f_goe.run().get_clusters().sort().normalize()
    assert f_goe.diagnostics["max_abs_incomp"] < 1e-10
    assert f_goe.diagnostics["max_abs_omega_diff"] < 1e-5
    assert f_goe.diagnostics["max_abs_js_diff"] < 1e-5
    assert p_goe.num_phases >= 5
    np.testing.assert_allclose(p_goe.mean_fractions, phi_goe, atol=1e-11)
    assert fh_goe.equilibration_error(p_goe.fractions).max() < 1e-4
    for phi_phase in p_goe.fractions:
        assert _min_scaled_hessian_eig(phi_phase, chi_goe, sizes_goe) > 0.0
