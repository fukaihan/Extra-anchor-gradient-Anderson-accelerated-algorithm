import numpy as np
from common import Recorder, initialize, validate


def moving_anchor_FBFS(init, F, eta, maxit=1000, *,
                       rho=None, mu=0.5, r=10.0, gamma=None, tol=1e-8):
    r"""    Use the existing signed convention rho <= 0, so delta=-rho >= 0.
    Parameters satisfy
        0 < mu < 1, r >= 1/mu,
        2*delta < eta < 1/L,
        0 < gamma < (1-mu)*(eta-2*delta).
    The strict eta upper bound follows common.validate. 

    Obtain an initial graph pair through the shared initialization:
        x_0 = J_{eta*A}(init-eta*F(init)),
        c_0 = (init-eta*F(init)-x_0)/eta in A(x_0),
        v_0 = x_0.
    
    At each k >= 0:
        tau_k = 1/[mu*(k+r)], eta_hat_k = eta*(1-tau_k),
        beta_k = -gamma*tau_k + 2*delta*(1-tau_k),
        w_k = F(x_k)+c_k,
        base = x_k+tau_k*(v_k-x_k),
        y_k = base-(eta_hat_k-beta_k)*w_k,
        q_k = base-eta*F(y_k)+beta_k*w_k,
        x_{k+1} = J_{eta*A}(q_k),
        c_{k+1} = (q_k-x_{k+1})/eta,
        v_{k+1} = v_k-gamma*w_k.
    """
    eta, tol = float(eta), float(tol)
    
    init = validate(init, F, eta, maxit, tol)

    rho = float(F.rho if rho is None else rho)
    if not np.isfinite(rho) or rho > 0:
        raise ValueError("Use the signed convention rho <= 0")
    delta = -rho
    if eta <= 2.0 * delta:
        raise ValueError("Moving-anchor FBFS requires eta > -2*rho")

    mu, r = float(mu), float(r)
    if not np.isfinite(mu) or not 0.0 < mu < 1.0:
        raise ValueError("Moving-anchor FBFS requires 0 < mu < 1")
    if not np.isfinite(r) or r < 1.0 / mu:
        raise ValueError("Moving-anchor FBFS requires r >= 1/mu")
        
    gamma_bound = (1.0 - mu) * (eta - 2.0 * delta)
    gamma = 0.5 * gamma_bound if gamma is None else float(gamma)
    if not np.isfinite(gamma) or not 0.0 < gamma < gamma_bound:
        raise ValueError(
            "Moving-anchor FBFS requires 0 < gamma < "
            "(1-mu)*(eta+2*rho)"
        )

    x, c, _ = initialize(init, F, eta)
    v = x.copy()
    initial_anchor = v.copy()
    rec = Recorder("Moving-anchor FBFS", F, x, tol)

    if not np.isfinite(rec.initial_residual_sq):
        rec.status = "nonfinite"
    elif rec.initial_residual_sq <= tol ** 2:
        rec.status = "converged"
    else:
        for k in range(maxit):
            tau = 1.0 / (mu * (k + r))
            eta_hat = eta * (1.0 - tau)
            beta = -gamma * tau + 2.0 * delta * (1.0 - tau)

            w = F.F(x) + c
            base = x + tau * (v - x)
            y = base - (eta_hat - beta) * w
            q = base - eta * F.F(y) + beta * w
            x = F.resolvent(q, eta)
            c = (q - x) / eta
            v = v - gamma * w

            if rec.add(x, c, accepted=True):
                break

    return rec.result(
        x, c, rho=rho, delta=delta, eta=eta, mu=mu, r=r, gamma=gamma,
        initial_anchor=initial_anchor, v_final=v.copy(),
        resolvent_calls=1 + len(rec.values), F_calls=1 + 2 * len(rec.values),
    )
