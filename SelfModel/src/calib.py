"""Classical kinematic calibration (H9): Levenberg-Marquardt on DH parameters from a starting model.

The parameters are exactly those of ChainSelfModel (per joint a, alpha, d, offset; tool point; base pose as
axis-angle + translation), so a calibrated URDF and a learned chain live in the same model class and differ only in
where the fit starts: the nominal URDF (classical calibration) or the robot's own learned chain.
"""
import numpy as np
import torch

from arms import Arm, ChainSelfModel


def theta_from_arm(arm: Arm) -> torch.Tensor:
    """Nominal URDF -> flat parameter vector (float64); base pose = identity."""
    return torch.tensor(np.concatenate([arm.a, arm.alpha, arm.d, arm.offset, arm.tool, np.zeros(3), np.zeros(3)]),
                        dtype=torch.float64)


def theta_from_chain(model: ChainSelfModel) -> torch.Tensor:
    """Best restart of a learned chain -> flat parameter vector (float64)."""
    b = model.best
    return torch.cat([p[b].detach().double() for p in
                      (model.a, model.alpha, model.d, model.off, model.tool, model.w, model.t)])


def _rodrigues(w: torch.Tensor) -> torch.Tensor:
    """Axis-angle (3,) -> rotation (3,3), written without in-place ops so forward-mode AD can trace it."""
    th = w.norm().clamp_min(1e-12)
    k = w / th
    z = torch.zeros((), dtype=w.dtype)
    K = torch.stack([torch.stack([z, -k[2], k[1]]), torch.stack([k[2], z, -k[0]]), torch.stack([-k[1], k[0], z])])
    return torch.eye(3, dtype=w.dtype) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def fk_theta(theta: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """q (N,n) -> tool positions (N,3) for one parameter vector (same equations as ChainSelfModel)."""
    n = q.shape[1]
    a, al, d, off = theta[:n], theta[n:2 * n], theta[2 * n:3 * n], theta[3 * n:4 * n]
    tool, w, t = theta[4 * n:4 * n + 3], theta[4 * n + 3:4 * n + 6], theta[4 * n + 6:4 * n + 9]
    N = q.shape[0]
    base = torch.cat([torch.cat([_rodrigues(w), t[:, None]], 1),
                      torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=theta.dtype)], 0)
    T = base.expand(N, 4, 4)
    for i in range(n):
        th = q[:, i] + off[i]
        ct, st = torch.cos(th), torch.sin(th)
        ca, sa = torch.cos(al[i]), torch.sin(al[i])
        z, o = torch.zeros_like(ct), torch.ones_like(ct)
        A = torch.stack([
            torch.stack([ct, -st * ca, st * sa, a[i] * ct], -1),
            torch.stack([st, ct * ca, -ct * sa, a[i] * st], -1),
            torch.stack([z, sa * o, ca * o, d[i] * o], -1),
            torch.stack([z, z, z, o], -1)], -2)
        T = T @ A
    return (T @ torch.cat([tool, torch.ones(1, dtype=theta.dtype)]))[:, :3]


def lm_fit(theta0: torch.Tensor, q: torch.Tensor, x: torch.Tensor, iters: int = 100, mu: float = 1e-3, tol: float = 1e-9):
    """Levenberg-Marquardt with Marquardt (diagonal) scaling on the position residuals.
    Returns (theta, rmse_m, iterations used)."""
    q, x = q.double(), x.double()
    th = theta0.clone()

    def resid(v):
        return (fk_theta(v, q) - x).reshape(-1)

    r = resid(th)
    cost = float(r @ r)
    it = 0
    for it in range(1, iters + 1):
        J = torch.func.jacfwd(resid)(th)        # (3N, P): one forward pass per parameter
        A, g = J.T @ J, J.T @ r
        D = torch.diag(torch.diag(A) + 1e-9 * float(torch.diag(A).max()))
        improved = False
        while mu < 1e10:
            step = torch.linalg.solve(A + mu * D, -g)
            r_new = resid(th + step)
            c_new = float(r_new @ r_new)
            if c_new < cost:
                rel = (cost - c_new) / max(cost, 1e-30)
                th, r, cost, mu, improved = th + step, r_new, c_new, max(mu / 10, 1e-12), True
                break
            mu *= 10
        if not improved or rel < tol:
            break
    return th, (cost / len(x)) ** 0.5, it


def chain_from_theta(theta: torch.Tensor, n: int) -> ChainSelfModel:
    """Flat parameters -> a one-restart ChainSelfModel (float32), usable wherever a learned chain is."""
    m = ChainSelfModel(n, R=1)
    parts = torch.split(theta.float(), [n, n, n, n, 3, 3, 3])
    with torch.no_grad():
        for p, v in zip((m.a, m.alpha, m.d, m.off, m.tool, m.w, m.t), parts):
            p.copy_(v[None])
    m.best = 0
    return m.eval()


def calibrate(theta0: torch.Tensor, q: torch.Tensor, x: torch.Tensor, **kw) -> ChainSelfModel:
    th, rmse, its = lm_fit(theta0, q, x, **kw)
    m = chain_from_theta(th, q.shape[1])
    m.train_rmse, m.lm_iters = rmse, its
    return m
