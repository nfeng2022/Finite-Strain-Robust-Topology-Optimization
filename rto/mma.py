"""Method of Moving Asymptotes (MMA) optimizer.

Faithful NumPy port of Krister Svanberg's ``mmasub.m`` and ``subsolv.m`` (2007/2008).

In each topology optimization iteration, MMA approximates the nonlinear objective
f_0(x) and inequality constraints f_i(x) <= 0 with a strictly convex, separable
rational approximation built around lower/upper moving asymptotes (low, upp),
then solves that subproblem to global optimality via a primal-dual interior-point
Newton method.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


# =============================================================================
# === MMA PERSISTENT STATE CONTAINER ===
# =============================================================================


@dataclass
class MMAState:
    """Persistent state for MMA across optimization iterations."""

    xold1: np.ndarray  # Design vector from iteration k-1
    xold2: np.ndarray  # Design vector from iteration k-2 (used to detect oscillation)
    low: np.ndarray    # Lower moving asymptotes L_j for each design variable
    upp: np.ndarray    # Upper moving asymptotes U_j for each design variable


# =============================================================================
# === PRIMAL-DUAL INTERIOR-POINT SUBPROBLEM SOLVER (subsolv.m) ===
# =============================================================================


def subsolv(
    m: int,
    n: int,
    epsimin: float,
    low: np.ndarray,
    upp: np.ndarray,
    alfa: np.ndarray,
    beta: np.ndarray,
    p0: np.ndarray,
    q0: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    a0: float,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Solve the convex separable MMA subproblem via primal-dual Newton interior-point method.

    Minimizes:
        sum_j [ p0_j / (upp_j - x_j) + q0_j / (x_j - low_j) ] + a0*z + sum_i (c_i*y_i + 0.5*d_i*y_i^2)
    subject to:
        sum_j [ P_ij / (upp_j - x_j) + Q_ij / (x_j - low_j) ] - a_i*z - y_i <= b_i,
        alfa_j <= x_j <= beta_j,  y_i >= 0,  z >= 0.
    """
    # --- Sub-step 1: Initialize strictly interior primal (x, y, z, s) and dual (lam, xsi, eta, mu, zet) variables ---
    een = np.ones(n, dtype=np.float64)
    eem = np.ones(m, dtype=np.float64)
    epsi = 1.0  # Barrier / complementarity parameter (decreased geometrically down to epsimin)

    x = 0.5 * (alfa + beta)
    y = eem.copy()
    z = 1.0
    lam = eem.copy()
    xsi = np.maximum(een / (x - alfa), een)
    eta = np.maximum(een / (beta - x), een)
    mu = np.maximum(eem, 0.5 * c)
    zet = 1.0
    s = eem.copy()

    # --- Sub-step 2: Outer barrier continuation loop (reduce epsi -> 0.1 * epsi until <= epsimin) ---
    while epsi > epsimin:
        epsvecn = epsi * een
        epsvecm = epsi * eem

        # Evaluate perturbed KKT stationarity, primal feasibility, and complementarity residuals
        ux1 = upp - x
        xl1 = x - low
        ux2 = ux1 * ux1
        xl2 = xl1 * xl1
        uxinv1 = 1.0 / ux1
        xlinv1 = 1.0 / xl1

        plam = p0 + P.T @ lam
        qlam = q0 + Q.T @ lam
        gvec = P @ uxinv1 + Q @ xlinv1
        dpsidx = plam / ux2 - qlam / xl2

        rex = dpsidx - xsi + eta
        rey = c + d * y - mu - lam
        rez = a0 - zet - float(np.dot(a, lam))
        relam = gvec - a * z - y + s - b
        rexsi = xsi * (x - alfa) - epsvecn
        reeta = eta * (beta - x) - epsvecn
        remu = mu * y - epsvecm
        rezet = zet * z - epsi
        res = lam * s - epsvecm

        residu = np.concatenate([rex, rey, [rez], relam, rexsi, reeta, remu, [rezet], res])
        residunorm = float(np.linalg.norm(residu))
        residumax = float(np.max(np.abs(residu)))

        # --- Sub-step 3: Inner damped Newton loop to drive KKT residual below 0.9 * epsi ---
        ittt = 0
        while residumax > 0.9 * epsi and ittt < 200:
            ittt += 1
            # Compute rational-function derivatives and diagonal Hessian blocks
            ux1 = upp - x
            xl1 = x - low
            ux2 = ux1 * ux1
            xl2 = xl1 * xl1
            ux3 = ux1 * ux2
            xl3 = xl1 * xl2
            uxinv1 = 1.0 / ux1
            xlinv1 = 1.0 / xl1
            uxinv2 = 1.0 / ux2
            xlinv2 = 1.0 / xl2

            plam = p0 + P.T @ lam
            qlam = q0 + Q.T @ lam
            gvec = P @ uxinv1 + Q @ xlinv1
            GG = P * uxinv2[None, :] - Q * xlinv2[None, :]
            dpsidx = plam / ux2 - qlam / xl2

            # Reduced KKT right-hand sides after eliminating slack/bound multipliers
            delx = dpsidx - epsvecn / (x - alfa) + epsvecn / (beta - x)
            dely = c + d * y - lam - epsvecm / y
            delz = a0 - float(np.dot(a, lam)) - epsi / z
            dellam = gvec - a * z - y - b + epsvecm / lam

            diagx = 2.0 * (plam / ux3 + qlam / xl3) + xsi / (x - alfa) + eta / (beta - x)
            diagxinv = 1.0 / diagx
            diagy = d + mu / y
            diagyinv = 1.0 / diagy
            diaglam = s / lam
            diaglamyi = diaglam + diagyinv

            # Solve condensed symmetric Newton system in the smaller space: (m+1) if m < n else (n+1)
            if m < n:
                blam = dellam + dely / diagy - GG @ (delx * diagxinv)
                bb = np.concatenate([blam, [delz]])
                Alam = np.diag(diaglamyi) + (GG * diagxinv[None, :]) @ GG.T
                AA = np.empty((m + 1, m + 1), dtype=np.float64)
                AA[:m, :m] = Alam
                AA[:m, m] = a
                AA[m, :m] = a
                AA[m, m] = -zet / z
                solut = np.linalg.solve(AA, bb)
                dlam = solut[:m]
                dz = float(solut[m])
                dx = -delx * diagxinv - (GG.T @ dlam) * diagxinv
            else:
                diaglamyiinv = 1.0 / diaglamyi
                dellamyi = dellam + dely / diagy
                Axx = np.diag(diagx) + (GG.T * diaglamyiinv[None, :]) @ GG
                azz = zet / z + float(np.dot(a, a * diaglamyiinv))
                axz = -(GG.T @ (a * diaglamyiinv))
                bx = delx + GG.T @ (dellamyi * diaglamyiinv)
                bz = delz - float(np.dot(a, dellamyi * diaglamyiinv))
                AA = np.empty((n + 1, n + 1), dtype=np.float64)
                AA[:n, :n] = Axx
                AA[:n, n] = axz
                AA[n, :n] = axz
                AA[n, n] = azz
                bb = np.concatenate([-bx, [-bz]])
                solut = np.linalg.solve(AA, bb)
                dx = solut[:n]
                dz = float(solut[n])
                dlam = (GG @ dx) * diaglamyiinv - dz * (a * diaglamyiinv) + dellamyi * diaglamyiinv

            # Back-substitute remaining primal/dual Newton directions
            dy = -dely / diagy + dlam / diagy
            dxsi = -xsi + epsvecn / (x - alfa) - (xsi * dx) / (x - alfa)
            deta = -eta + epsvecn / (beta - x) + (eta * dx) / (beta - x)
            dmu = -mu + epsvecm / y - (mu * dy) / y
            dzet = -zet + epsi / z - zet * dz / z
            ds = -s + epsvecm / lam - (s * dlam) / lam

            # Fraction-to-the-boundary rule: compute largest step steg <= 1 keeping all variables strictly positive
            xx = np.concatenate([y, [z], lam, xsi, eta, mu, [zet], s])
            dxx = np.concatenate([dy, [dz], dlam, dxsi, deta, dmu, [dzet], ds])

            stmxx = float(np.max(-1.01 * dxx / xx))
            stmalfa = float(np.max(-1.01 * dx / (x - alfa)))
            stmbeta = float(np.max(1.01 * dx / (beta - x)))
            stminv = max(stmalfa, stmbeta, stmxx, 1.0)
            steg = 1.0 / stminv

            # Backtracking line search: halve steg until the KKT residual norm strictly decreases
            xold = x.copy()
            yold = y.copy()
            zold = z
            lamold = lam.copy()
            xsiold = xsi.copy()
            etaold = eta.copy()
            muold = mu.copy()
            zetold = zet
            sold = s.copy()

            itto = 0
            resinew = 2.0 * residunorm
            while resinew > residunorm and itto < 50:
                itto += 1
                x = xold + steg * dx
                y = yold + steg * dy
                z = zold + steg * dz
                lam = lamold + steg * dlam
                xsi = xsiold + steg * dxsi
                eta = etaold + steg * deta
                mu = muold + steg * dmu
                zet = zetold + steg * dzet
                s = sold + steg * ds

                ux1 = upp - x
                xl1 = x - low
                ux2 = ux1 * ux1
                xl2 = xl1 * xl1
                uxinv1 = 1.0 / ux1
                xlinv1 = 1.0 / xl1
                plam = p0 + P.T @ lam
                qlam = q0 + Q.T @ lam
                gvec = P @ uxinv1 + Q @ xlinv1
                dpsidx = plam / ux2 - qlam / xl2

                rex = dpsidx - xsi + eta
                rey = c + d * y - mu - lam
                rez = a0 - zet - float(np.dot(a, lam))
                relam = gvec - a * z - y + s - b
                rexsi = xsi * (x - alfa) - epsvecn
                reeta = eta * (beta - x) - epsvecn
                remu = mu * y - epsvecm
                rezet = zet * z - epsi
                res = lam * s - epsvecm

                residu = np.concatenate([rex, rey, [rez], relam, rexsi, reeta, remu, [rezet], res])
                resinew = float(np.linalg.norm(residu))
                steg *= 0.5

            residunorm = resinew
            residumax = float(np.max(np.abs(residu)))
            steg *= 2.0

        # Tighten interior-point barrier parameter by one decade
        epsi *= 0.1

    return x, y, z, lam


# =============================================================================
# === MMA OUTER APPROXIMATION GENERATOR (mmasub.m) ===
# =============================================================================


def mmasub(
    m: int,
    n: int,
    iteration: int,
    xval: np.ndarray,
    xmin: np.ndarray,
    xmax: np.ndarray,
    xold1: np.ndarray,
    xold2: np.ndarray,
    f0val: float,
    df0dx: np.ndarray,
    fval: np.ndarray,
    dfdx: np.ndarray,
    low: np.ndarray,
    upp: np.ndarray,
    a0: float = 1.0,
    a: np.ndarray | None = None,
    c: np.ndarray | None = None,
    d: np.ndarray | None = None,
    move: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform one MMA iteration and return (xmma, low, upp).

    Steps:
      1. Update lower/upper moving asymptotes (low, upp) using oscillation history.
      2. Compute tightened subproblem box bounds (alfa, beta) respecting ``move``.
      3. Construct convex separable rational coefficients (p0, q0, P, Q, b).
      4. Solve the subproblem via ``subsolv`` and return the new design vector ``xmma``.
    """
    # --- Sub-step 1: Standard Svanberg MMA algorithmic constants & default penalty vectors ---
    epsimin = 1e-7   # Interior-point stopping tolerance
    raa0 = 1e-5      # Minimal curvature regularization parameter
    albefa = 0.1     # Safety margin keeping box bounds [alfa, beta] strictly inside (low, upp)
    asyinit = 0.5    # Initial asymptote distance factor (iterations 1 & 2)
    asyincr = 1.2    # Asymptote expansion factor for monotone variables
    asydecr = 0.7    # Asymptote contraction factor for oscillating variables

    if a is None:
        a = np.zeros(m, dtype=np.float64)
    if c is None:
        c = np.full(m, 1000.0, dtype=np.float64)
    if d is None:
        d = np.zeros(m, dtype=np.float64)

    fval = np.atleast_1d(np.asarray(fval, dtype=np.float64))
    dfdx = np.atleast_2d(np.asarray(dfdx, dtype=np.float64))
    df0dx = np.asarray(df0dx, dtype=np.float64).ravel()

    # --- Sub-step 2: Update lower and upper moving asymptotes (low, upp) ---
    # Iterations 1-2 use symmetric initial asymptotes; iterations >= 3 expand asymptotes when
    # consecutive steps have the same sign (zzz > 0) and contract them on oscillation (zzz < 0).
    if iteration < 2.5:
        low = xval - asyinit * (xmax - xmin)
        upp = xval + asyinit * (xmax - xmin)
    else:
        zzz = (xval - xold1) * (xold1 - xold2)
        factor = np.ones(n, dtype=np.float64)
        factor[zzz > 0.0] = asyincr
        factor[zzz < 0.0] = asydecr
        low = xval - factor * (xold1 - low)
        upp = xval + factor * (upp - xold1)
        xmami_raw = xmax - xmin
        low = np.clip(low, xval - 10.0 * xmami_raw, xval - 0.01 * xmami_raw)
        upp = np.clip(upp, xval + 0.01 * xmami_raw, xval + 10.0 * xmami_raw)

    # --- Sub-step 3: Compute subproblem move-limit box bounds [alfa, beta] ---
    alfa = np.maximum(np.maximum(low + albefa * (xval - low), xval - move * (xmax - xmin)), xmin)
    beta = np.minimum(np.minimum(upp - albefa * (upp - xval), xval + move * (xmax - xmin)), xmax)

    # --- Sub-step 4: Build convex separable rational approximation coefficients (p0, q0, P, Q, b) ---
    xmami = np.maximum(xmax - xmin, 1e-5)
    xmamiinv = 1.0 / xmami
    ux1 = upp - xval
    ux2 = ux1 * ux1
    xl1 = xval - low
    xl2 = xl1 * xl1
    uxinv = 1.0 / ux1
    xlinv = 1.0 / xl1

    # Objective approximation coefficients p0, q0
    p0 = np.maximum(df0dx, 0.0)
    q0 = np.maximum(-df0dx, 0.0)
    pq0 = 0.001 * (p0 + q0) + raa0 * xmamiinv
    p0 = (p0 + pq0) * ux2
    q0 = (q0 + pq0) * xl2

    # Constraint approximation matrices P, Q and right-hand side vector b
    P = np.maximum(dfdx, 0.0)
    Q = np.maximum(-dfdx, 0.0)
    PQ = 0.001 * (P + Q) + raa0 * np.ones((m, 1)) @ xmamiinv[None, :]
    P = (P + PQ) * ux2[None, :]
    Q = (Q + PQ) * xl2[None, :]
    b = P @ uxinv + Q @ xlinv - fval

    # --- Sub-step 5: Solve convex MMA subproblem via interior-point method ---
    xmma, _, _, _ = subsolv(
        m, n, epsimin, low, upp, alfa, beta, p0, q0, P, Q, a0, a, b, c, d
    )
    return xmma, low, upp
