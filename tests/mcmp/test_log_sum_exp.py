"""Tests for log-sum-exp stabilization in partition and ensemble normalization."""

import numpy as np
import pytest

import flory


def test_canonical_partition_normalize_large_sizes_and_dead_compartments():
    """Large |omega * size| (> 709) must not overflow/underflow or produce NaNs."""
    sizes = np.array([1.0, 200.0, 500.0])
    phi_means = np.array([0.5, 0.3, 0.2])

    entropy = flory.IdealGasEntropy(3, sizes=sizes).compiled()
    ensemble = flory.CanonicalEnsemble(3, phi_means).compiled()

    # Exponents span +/-10,000, with compartment 0 dead (Js=0, omega=0).
    omegas = np.array(
        [
            [0.0, -2.0, 2.0, 0.5],
            [0.0, -20.0, -19.99, 25.0],
            [0.0, 20.0, 20.002, 30.0],
        ],
        dtype=np.float64,
    )
    Js = np.array([0.0, 1.2, 0.8, 1.0], dtype=np.float64)
    masks = np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    phis_comp = np.zeros_like(omegas)

    log_Qs = entropy.partition(phis_comp, omegas, Js)
    incomp = ensemble.normalize(phis_comp, log_Qs, masks)

    assert np.all(np.isfinite(log_Qs))
    assert np.all(np.isfinite(phis_comp))
    assert np.all(np.isfinite(incomp))
    assert np.all(phis_comp[:, 0] == 0.0)
    assert incomp[0] == 0.0

    # Canonical mass conservation across living compartments
    mean_fractions = (phis_comp @ Js) / Js.sum()
    np.testing.assert_allclose(mean_fractions, phi_means, rtol=1e-12, atol=1e-12)

    # Exact ratio between compartments 1 and 2 for component 1 (size 200, delta_w = 0.01)
    expected_ratio = np.exp(-200.0 * (-20.0 - (-19.99)))
    np.testing.assert_allclose(
        phis_comp[1, 1] / phis_comp[1, 2], expected_ratio, rtol=1e-12
    )


def test_polydispersed_partition_large_sizes():
    """Polydispersed entropy handles large sizes without overflow or underflow."""
    sizes = np.array([1.0, 150.0, 400.0])
    num_comp_per_feat = np.array([1, 2])
    phi_means = np.array([0.6, 0.25, 0.15])

    entropy = flory.IdealGasPolydispersedEntropy(
        2, sizes=sizes, num_comp_per_feat=num_comp_per_feat
    ).compiled()
    ensemble = flory.CanonicalEnsemble(3, phi_means).compiled()

    omegas = np.array([[0.0, 1.0, -1.0], [0.0, 10.0, 10.005]], dtype=np.float64)
    Js = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    masks = np.array([0.0, 1.0, 1.0], dtype=np.float64)
    phis_comp = np.zeros((3, 3), dtype=np.float64)

    log_Qs = entropy.partition(phis_comp, omegas, Js)
    incomp = ensemble.normalize(phis_comp, log_Qs, masks)

    assert np.all(np.isfinite(log_Qs))
    assert np.all(np.isfinite(phis_comp))
    assert np.all(np.isfinite(incomp))
    np.testing.assert_allclose((phis_comp @ Js) / Js.sum(), phi_means, rtol=1e-12)


def test_grand_and_semigrand_log_activity_cancellation():
    """Grand- and semi-grand-canonical ensembles cancel large l*mu against l*w in log space."""
    sizes = np.array([500.0, 1.0])
    mus = np.array([2.0, 0.5])  # sizes[0] * mus[0] - 1 = 999 (would overflow exp)

    # Set w_0 so (l_0 * mu_0 - 1) - l_0 * w_0 = -2.0 (completely finite phi)
    w0 = (sizes[0] * mus[0] - 1.0 + 2.0) / sizes[0]
    omegas = np.array([[0.0, w0, w0 + 0.002], [0.0, 1.0, 1.5]], dtype=np.float64)
    Js = np.array([0.0, 1.0, 1.0], dtype=np.float64)
    masks = np.array([0.0, 1.0, 1.0], dtype=np.float64)

    entropy = flory.IdealGasEntropy(2, sizes=sizes).compiled()

    gc = flory.GrandCanonicalEnsemble.from_chemical_potential(2, mus, sizes).compiled()
    phis_gc = np.zeros_like(omegas)
    log_Qs = entropy.partition(phis_gc, omegas, Js)
    incomp_gc = gc.normalize(phis_gc, log_Qs, masks)

    assert np.all(np.isfinite(phis_gc))
    assert np.all(np.isfinite(incomp_gc))
    assert phis_gc[0, 0] == 0.0
    np.testing.assert_allclose(phis_gc[0, 1], np.exp(-2.0), rtol=1e-11)
    np.testing.assert_allclose(phis_gc[0, 2], np.exp(-3.0), rtol=1e-11)

    sgc_obj = flory.SemiGrandCanonicalEnsemble(
        2, is_canonical=[False, True], constraint=[0.0, 0.4]
    )
    sgc_obj.set_chemical_potential(0, mus[0], sizes[0])
    sgc = sgc_obj.compiled()
    phis_sgc = np.zeros_like(omegas)
    log_Qs = entropy.partition(phis_sgc, omegas, Js)
    incomp_sgc = sgc.normalize(phis_sgc, log_Qs, masks)

    assert np.all(np.isfinite(phis_sgc))
    assert np.all(np.isfinite(incomp_sgc))
    np.testing.assert_allclose(phis_sgc[0, 1], np.exp(-2.0), rtol=1e-11)
    np.testing.assert_allclose(
        (phis_sgc[1] @ Js) / Js.sum(), 0.4, rtol=1e-12, atol=1e-12
    )


def test_find_coexisting_phases_large_sizes_no_crash():
    """Regression test for issue #55: large size ratios must not raise ZeroDivisionError."""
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

    phases = flory.find_coexisting_phases(
        M + 1,
        chi,
        phi_bar,
        sizes=L_full,
        num_part=8,
        max_steps=500,
        interval=500,
        acceptance_omega=0.0005,
        acceptance_Js=0.0002,
        progress=False,
        rng=np.random.default_rng(1),
    )
    assert np.all(np.isfinite(phases.volumes))
    assert np.all(np.isfinite(phases.fractions))
    np.testing.assert_allclose(phases.volumes.sum(), 1.0, atol=1e-6)
