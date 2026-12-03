"""Convex-Newton incompressibility implementation for stiff canonical mixtures.

This module provides :func:`multicomponent_self_consistent_metastep_newton`, an
alternative self-consistent iteration routine for canonical ensembles that enforces
compartment incompressibility and canonical mass conservation exactly at each outer
step by minimizing the strictly convex dual pressure potential :math:`\\mathcal{J}(\\pi)`
via warm-started damped Newton iterations with trust-region clamping.

.. codeauthor:: Arceniy Varlamov <arceniyvarlamov@gmail.com>
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from ..entropy.base import EntropyBaseCompiled
from ..interaction.base import InteractionBaseCompiled
from ._finder_impl import (
    count_valid_compartments,
    make_valid_compartment_masks,
    revive_compartments_by_random,
)


@nb.njit()
def _solve_pi_convex_newton(
    omegas: np.ndarray,
    Js: np.ndarray,
    phi_means: np.ndarray,
    sizes: np.ndarray,
    comp_to_feat_idx: np.ndarray,
    pi: np.ndarray,
    phis_comp: np.ndarray,
    pi_stiff: np.ndarray,
    max_iter: int,
    inc_tol: float,
) -> float:
    r"""Solve canonical compartment incompressibility via damped convex Newton.

    Given interaction fields :math:`w_r^{(m)}` in :paramref:`omegas` and active
    compartment volumes :math:`J_m > 0` in :paramref:`Js`, finds compartment pressures
    :math:`\pi_m` minimizing the strictly convex potential

    .. math::
        \mathcal{J}(\pi) =
            \sum_{i=1}^{N_\mathrm{C}} \frac{\bar{\phi}_i}{l_i}
            \ln\!\left(\sum_{m \text{ active}} v_m e^{l_i(\pi_m - w_{r(i)}^{(m)})}\right)
            - \sum_{m \text{ active}} v_m \pi_m,

    where :math:`v_m = J_m / \sum_k J_k`. At the unique minimizer (up to a global shift
    fixed by :math:`\pi_{m_0} = 0`), every active compartment satisfies
    :math:`\sum_i \phi_i^{(m)} = 1` while canonical mass conservation
    :math:`\sum_m v_m \phi_i^{(m)} = \bar{\phi}_i` holds identically.

    Args:
        omegas:
            Constant. 2D array ``(num_feat, num_part)`` of interaction potentials
            :math:`w_r^{(m)}`.
        Js:
            Constant. 1D array ``(num_part,)`` of relative compartment volumes
            (zero for dead compartments).
        phi_means:
            Constant. 1D array ``(num_comp,)`` of mean volume fractions
            :math:`\bar{\phi}_i`.
        sizes:
            Constant. 1D array ``(num_comp,)`` of molecular sizes :math:`l_i`.
        comp_to_feat_idx:
            Constant. 1D ``int32`` array ``(num_comp,)`` mapping component index to
            feature index.
        pi:
            Mutable. 1D array ``(num_part,)`` of warm-started compartment pressures.
        phis_comp:
            Output. 2D array ``(num_comp, num_part)`` overwritten with normalized
            component volume fractions :math:`\phi_i^{(m)}`.
        pi_stiff:
            Output. 1D array ``(num_part,)`` overwritten with the diagonal pressure-volume
            stiffness estimate :math:`\partial \pi_m / \partial \ln v_m` for each active
            compartment (zero for dead compartments).
        max_iter:
            Constant. Maximum inner Newton iterations.
        inc_tol:
            Constant. Stopping tolerance on :math:`\max_m |\sum_i \phi_i^{(m)} - 1|`.

    Returns:
        Maximum absolute incompressibility error across active compartments.
    """
    num_comp = phi_means.shape[0]
    num_part = Js.shape[0]

    act_idx = np.empty(num_part, dtype=np.int32)
    n_act = 0
    total_Js = 0.0
    for m in range(num_part):
        if Js[m] > 0.0:
            act_idx[n_act] = m
            n_act += 1
            total_Js += Js[m]

    for i in range(num_comp):
        for m in range(num_part):
            phis_comp[i, m] = 0.0

    if n_act == 0 or total_Js <= 0.0:
        for m in range(num_part):
            pi_stiff[m] = 0.0
        return 0.0

    if n_act == 1:
        for m in range(num_part):
            pi_stiff[m] = 0.0
        m0 = act_idx[0]
        pi[m0] = 0.0
        s_phi = 0.0
        for i in range(num_comp):
            phis_comp[i, m0] = phi_means[i]
            s_phi += phi_means[i]
        return abs(s_phi - 1.0)

    v = np.empty(n_act, dtype=np.float64)
    log_v = np.empty(n_act, dtype=np.float64)
    inv_total = 1.0 / total_Js
    for a in range(n_act):
        va = Js[act_idx[a]] * inv_total
        v[a] = va
        log_v[a] = math.log(va)

    # Fix gauge pi[act_idx[0]] = 0
    pi0 = pi[act_idx[0]]
    for a in range(n_act):
        pi[act_idx[a]] -= pi0

    p_ia = np.empty((num_comp, n_act), dtype=np.float64)
    grad = np.empty(n_act, dtype=np.float64)

    Jval = 0.0
    for a in range(n_act):
        grad[a] = -v[a]
        Jval -= v[a] * pi[act_idx[a]]

    for i in range(num_comp):
        pbi = phi_means[i]
        if pbi <= 0.0:
            for a in range(n_act):
                p_ia[i, a] = 0.0
            continue
        li = sizes[i]
        feat = comp_to_feat_idx[i]
        mx = -1e300
        for a in range(n_act):
            m = act_idx[a]
            arg = log_v[a] + li * (pi[m] - omegas[feat, m])
            mx = max(mx, arg)
        Z = 0.0
        for a in range(n_act):
            m = act_idx[a]
            ex = math.exp(log_v[a] + li * (pi[m] - omegas[feat, m]) - mx)
            p_ia[i, a] = ex
            Z += ex
        inv_Z = 1.0 / Z
        lse_i = mx + math.log(Z)
        Jval += (pbi / li) * lse_i
        for a in range(n_act):
            pa = p_ia[i, a] * inv_Z
            p_ia[i, a] = pa
            grad[a] += pbi * pa

    n_free = n_act - 1
    H = np.empty((n_free, n_free), dtype=np.float64)
    gsub = np.empty(n_free, dtype=np.float64)
    pi_try = np.empty(num_part, dtype=np.float64)
    p_try = np.empty((num_comp, n_act), dtype=np.float64)
    g_try = np.empty(n_act, dtype=np.float64)

    max_inc = 0.0
    max_prev_stiff = 1.0
    for a in range(n_act):
        ps = pi_stiff[act_idx[a]]
        max_prev_stiff = max(max_prev_stiff, ps)
    eff_inc_tol = inc_tol
    if max_prev_stiff > 1.0:
        scaled_tol = 1e-10 / max_prev_stiff
        eff_inc_tol = min(eff_inc_tol, scaled_tol)
        eff_inc_tol = max(eff_inc_tol, 2e-15)

    for _ in range(max_iter):
        max_inc = 0.0
        for a in range(n_act):
            err_a = abs(grad[a]) / v[a]
            max_inc = max(max_inc, err_a)
        if max_inc <= eff_inc_tol:
            break

        for r in range(n_free):
            gsub[r] = grad[r + 1]
            for s in range(n_free):
                H[r, s] = 0.0
        for i in range(num_comp):
            pbi = phi_means[i]
            if pbi <= 0.0:
                continue
            wt = sizes[i] * pbi
            for r in range(n_free):
                pr = p_ia[i, r + 1]
                if pr == 0.0:
                    continue
                wpr = wt * pr
                H[r, r] += wpr
                for s in range(r, n_free):
                    val_rs = wpr * p_ia[i, s + 1]
                    H[r, s] -= val_rs
                    if s != r:
                        H[s, r] -= val_rs
        for r in range(n_free):
            H[r, r] += 1e-15 + 1e-12 * H[r, r] + 1e-8 * abs(gsub[r])

        step = np.linalg.solve(H, gsub)
        slope = 0.0
        max_st = 0.0
        for r in range(n_free):
            sr = step[r]
            slope += gsub[r] * sr
            asr = abs(sr)
            max_st = max(max_st, asr)

        if slope <= 0.0 or (not math.isfinite(slope)) or max_st == 0.0:
            slope = 0.0
            max_st = 0.0
            for r in range(n_free):
                step[r] = gsub[r]
                slope += gsub[r] * gsub[r]
                asr = abs(gsub[r])
                max_st = max(max_st, asr)
            if slope <= 0.0:
                break

        # Trust-region clamp prevents jumping across saturated plateaus when l_i >> 1
        if max_st > 2.0:
            sc = 2.0 / max_st
            for r in range(n_free):
                step[r] *= sc
            slope *= sc

        alpha = 1.0
        accepted = False
        for _ls in range(28):
            for m in range(num_part):
                pi_try[m] = pi[m]
            for r in range(n_free):
                pi_try[act_idx[r + 1]] = pi[act_idx[r + 1]] - alpha * step[r]

            Jt = 0.0
            for a in range(n_act):
                g_try[a] = -v[a]
                Jt -= v[a] * pi_try[act_idx[a]]
            for i in range(num_comp):
                pbi = phi_means[i]
                if pbi <= 0.0:
                    for a in range(n_act):
                        p_try[i, a] = 0.0
                    continue
                li = sizes[i]
                feat = comp_to_feat_idx[i]
                mx = -1e300
                for a in range(n_act):
                    m = act_idx[a]
                    arg = log_v[a] + li * (pi_try[m] - omegas[feat, m])
                    mx = max(mx, arg)
                Z = 0.0
                for a in range(n_act):
                    m = act_idx[a]
                    ex = math.exp(log_v[a] + li * (pi_try[m] - omegas[feat, m]) - mx)
                    p_try[i, a] = ex
                    Z += ex
                inv_Z = 1.0 / Z
                lse_i = mx + math.log(Z)
                Jt += (pbi / li) * lse_i
                for a in range(n_act):
                    pa = p_try[i, a] * inv_Z
                    p_try[i, a] = pa
                    g_try[a] += pbi * pa

            if Jt <= Jval - 1e-4 * alpha * slope + 1e-14 * (1.0 + abs(Jval)):
                for m in range(num_part):
                    pi[m] = pi_try[m]
                Jval = Jt
                for a in range(n_act):
                    grad[a] = g_try[a]
                    for i in range(num_comp):
                        p_ia[i, a] = p_try[i, a]
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    for m in range(num_part):
        pi_stiff[m] = 0.0
    max_inc = 0.0
    for a in range(n_act):
        err_a = abs(grad[a]) / v[a]
        max_inc = max(max_inc, err_a)
        m = act_idx[a]
        va = v[a]
        inv_va = 1.0 / va
        h_aa = 0.0
        var_a = 0.0
        for i in range(num_comp):
            pbi = phi_means[i]
            pa = p_ia[i, a]
            phis_comp[i, m] = pa * pbi * inv_va
            if pbi > 0.0:
                h_aa += sizes[i] * pbi * pa * (1.0 - pa)
                diff_pv = pa - va
                var_a += pbi * diff_pv * diff_pv
        if h_aa > 1e-30:
            pi_stiff[m] = var_a / h_aa
        elif var_a > 0.0:
            pi_stiff[m] = 1e12
    return max_inc


@nb.njit()
def multicomponent_self_consistent_metastep_newton(
    interaction: InteractionBaseCompiled,
    entropy: EntropyBaseCompiled,
    *,
    omegas: np.ndarray,
    pi: np.ndarray,
    vol_scale: np.ndarray,
    Js: np.ndarray,
    phis_comp: np.ndarray,
    phis_feat: np.ndarray,
    phi_means: np.ndarray,
    sizes: np.ndarray,
    comp_to_feat_idx: np.ndarray,
    steps_inner: int,
    acceptance_Js: float,
    Js_step_upper_bound: float,
    acceptance_omega: float,
    kill_threshold: float,
    revive_tries: int,
    revive_scaler: float,
    newton_tol: float,
    max_newton_iter: int,
    merge_threshold: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, int, bool]:
    r"""Self-consistent canonical metastep with exact convex-Newton incompressibility.

    At each outer iteration, compartment pressures :math:`\pi_m` are solved via
    :func:`_solve_pi_convex_newton` so both canonical mass conservation and
    incompressibility hold to :paramref:`newton_tol` regardless of molecular size
    disparities :math:`l_i`. Interaction fields :math:`w_r^{(m)}` and compartment
    volumes :math:`J_m` are then updated explicitly using the exact osmotic pressure
    differences.

    Returns:
        ``(max_abs_incomp, max_abs_omega_diff, max_abs_Js_diff, 0.0, revive_count, is_last_step_safe)``
    """
    num_feat, num_part = omegas.shape

    n_valid_phase = 0
    revive_count = 0
    max_abs_incomp = 0.0
    max_abs_omega_diff = 0.0
    max_abs_Js_diff = 0.0
    eff_kill = max(kill_threshold, 1e-12)
    pi_stiff = np.zeros(num_part, dtype=np.float64)
    d_vol = np.zeros(num_part, dtype=np.float64)
    prev_Js_diff = np.zeros(num_part, dtype=np.float64)

    for itr_step in range(steps_inner):
        topology_changed = itr_step == 0
        if revive_count < revive_tries:
            n_valid_phase = count_valid_compartments(Js, eff_kill)
            if n_valid_phase != num_part:
                revived = revive_compartments_by_random(
                    Js, omegas, eff_kill, rng, revive_scaler
                )
                revive_count += revived
                if revived > 0:
                    topology_changed = True
                    for m in range(num_part):
                        vol_scale[m] = 1.0
                        prev_Js_diff[m] = 0.0

        # Periodically merge duplicate compartments once revives are exhausted
        # so the active Newton Hessian shrinks from num_part to K.
        if (
            merge_threshold > 0.0
            and revive_count >= revive_tries
            and itr_step > 15
            and (itr_step % 25 == 0)
        ):
            for c in range(num_part):
                if Js[c] <= eff_kill:
                    continue
                for d in range(c + 1, num_part):
                    if Js[d] <= eff_kill:
                        continue
                    diff_w = 0.0
                    for r in range(num_feat):
                        dr = abs(omegas[r, c] - omegas[r, d])
                        diff_w = max(diff_w, dr)
                    if diff_w < merge_threshold:
                        tot_j = Js[c] + Js[d]
                        inv_tot = 1.0 / tot_j
                        for r in range(num_feat):
                            omegas[r, c] = (
                                Js[c] * omegas[r, c] + Js[d] * omegas[r, d]
                            ) * inv_tot
                            omegas[r, d] = 0.0
                        pi[c] = (Js[c] * pi[c] + Js[d] * pi[d]) * inv_tot
                        pi[d] = 0.0
                        Js[c] = tot_j
                        Js[d] = 0.0
                        vol_scale[c] = 1.0
                        vol_scale[d] = 1.0
                        prev_Js_diff[c] = 0.0
                        prev_Js_diff[d] = 0.0
                        topology_changed = True

        masks = make_valid_compartment_masks(Js, eff_kill)
        n_valid_phase = int(masks.sum())
        Js *= masks
        if n_valid_phase == 0:
            break

        # Exact warm-started convex-Newton incompressibility solve
        inner_it = (
            max_newton_iter if (topology_changed or max_abs_incomp > 1e-6) else 10
        )
        max_abs_incomp = _solve_pi_convex_newton(
            omegas,
            Js,
            phi_means,
            sizes,
            comp_to_feat_idx,
            pi,
            phis_comp,
            pi_stiff,
            inner_it,
            newton_tol,
        )
        entropy.comp_to_feat(phis_feat, phis_comp)

        # Interaction potentials w_new = d f_int / d phi
        omega_new = interaction.potential(phis_feat)

        # Exact grand-potential density (negative osmotic pressure) per compartment:
        # Omega^(m) = f_int^(m) - sum_i phi_i^(m)/l_i - sum_r (w_r^(m) - pi_m) phi_r^(m)
        local_energy = interaction.volume_derivative(
            omega_new, phis_feat
        ) + entropy.volume_derivative(phis_comp)
        for itr_feat in range(num_feat):
            for m in range(num_part):
                if masks[m] > 0.0:
                    local_energy[m] -= (omegas[itr_feat, m] - pi[m]) * phis_feat[
                        itr_feat, m
                    ]

        # Volume-weighted mean osmotic potential across living compartments
        total_Js = Js.sum()
        local_energy_mean = (local_energy * Js).sum() / total_Js
        Js_diff = (local_energy_mean - local_energy) * masks
        max_abs_Js_diff = np.abs(Js_diff).max()

        # Field residuals (gauge-fixed to pure interaction fields since pi handles pressure)
        max_abs_omega_diff = 0.0
        for itr_feat in range(num_feat):
            for m in range(num_part):
                if masks[m] > 0.0:
                    dw = omega_new[itr_feat, m] - omegas[itr_feat, m]
                    adw = abs(dw)
                    max_abs_omega_diff = max(max_abs_omega_diff, adw)
                    omega_new[itr_feat, m] = dw
                else:
                    omega_new[itr_feat, m] = 0.0

        # Curvature-preconditioned + adaptive volume step:
        # 1) pi_stiff[m] caps the effective step at ~1/(3*pi_stiff[m]) when
        #    d(pi_m)/d(ln v_m) is large (strongly segregated phases);
        # 2) vol_scale[m] bisects on sign-flips of Js_diff[m] (sharp V-valleys) and
        #    gently accelerates on sustained same-sign drifts (flat O(1/L) valleys).
        sum_jd = 0.0
        sum_jde = 0.0
        for m in range(num_part):
            if masks[m] > 0.0:
                cur_j = Js_diff[m]
                prev_j = prev_Js_diff[m]
                if prev_j != 0.0:
                    if cur_j * prev_j < 0.0:
                        vs = vol_scale[m] * 0.5
                        vs = max(vs, 1e-12)
                        vol_scale[m] = vs
                    elif cur_j * prev_j > 0.0:
                        vs = vol_scale[m] * 1.05
                        vs = min(vs, 50.0)
                        vol_scale[m] = vs
                prev_Js_diff[m] = cur_j
                eff_aj = vol_scale[m] * acceptance_Js
                dm = eff_aj / (1.0 + 3.0 * eff_aj * pi_stiff[m])
                d_vol[m] = dm
                jd = Js[m] * dm
                sum_jd += jd
                sum_jde += jd * local_energy[m]
            else:
                d_vol[m] = 0.0
                prev_Js_diff[m] = 0.0
        g_bar_d = sum_jde / sum_jd if sum_jd > 0.0 else local_energy_mean

        max_delta_j = 0.0
        for m in range(num_part):
            if masks[m] > 0.0:
                ad = abs(d_vol[m] * (g_bar_d - local_energy[m]))
                max_delta_j = max(max_delta_j, ad)

        # Scale factor matching flory's Js_step_upper_bound convention
        Js_max_change = max(max_delta_j, Js_step_upper_bound)
        additional_factor = Js_step_upper_bound / Js_max_change

        # Multiplicative volume update preserves strict positivity and smooth extinction
        sum_Js = 0.0
        for m in range(num_part):
            if masks[m] > 0.0:
                delta_j = additional_factor * d_vol[m] * (g_bar_d - local_energy[m])
                if delta_j > 0.5:
                    delta_j = 0.5
                elif delta_j < -0.5:
                    delta_j = -0.5
                Js[m] *= math.exp(delta_j)
                if Js[m] <= eff_kill:
                    Js[m] = 0.0
                else:
                    sum_Js += Js[m]
            else:
                Js[m] = 0.0

        n_alive = count_valid_compartments(Js, eff_kill)
        if n_alive > 0 and sum_Js > 0.0:
            renorm = n_alive / sum_Js
            for m in range(num_part):
                Js[m] *= renorm

        # Update interaction fields
        step_w = additional_factor * acceptance_omega
        for itr_feat in range(num_feat):
            for m in range(num_part):
                if Js[m] > eff_kill:
                    omegas[itr_feat, m] += step_w * omega_new[itr_feat, m]
                else:
                    omegas[itr_feat, m] = 0.0
                    pi[m] = 0.0

    n_valid_phase_last = count_valid_compartments(Js, eff_kill)
    return (
        max_abs_incomp,
        max_abs_omega_diff,
        max_abs_Js_diff,
        0.0,
        revive_count,
        n_valid_phase == n_valid_phase_last,
    )
