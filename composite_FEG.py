import numpy as np
from common import Recorder, validate


def Composite_FEG(init, F, eta, maxit=1000, *,
                                         rho=None, anchor=None, tol=1e-8):
    """
    z_{k+1/2} = z_k + 1/(k+1) .* (v-z_k) - (k(eta+2rho))/(k+1) .* (F(z_k)+c_k)
    z_{k+1} = J_{eta A}[z_k + 1/(k+1)(v-z_k) -etaF(z_{k+1/2}) - 2 k rho/(k+1) .* (F(z_k)+c_k)]
    c_{k+1} = 1/eta .* [z_k + 1/(k+1) .* (v-z_k) -eta F(z_{k+1/2}) -2 k rho /(k+1) .* (F(z_k)+c_k)-z_{k+1}]
    """
    init = validate(init, F, eta, maxit, tol)
    
    rho = F.rho if rho is None else float(rho)
    if not (-1.0 / (2.0 * F.L) < rho <= 0.0):
        raise ValueError("AS theorem requires -1/(2L_F) < rho <= 0")
    if eta <= max(0.0, -2.0 * rho):
        raise ValueError("AS requires step > max(0,-2*rho)")

    fixed_anchor = init.copy() if anchor is None else np.asarray(anchor, dtype=float)
    if fixed_anchor.ndim == 0:
        fixed_anchor = np.full(F.dim, float(fixed_anchor))
    if fixed_anchor.shape != (F.dim,) or not np.all(np.isfinite(fixed_anchor)):
        raise ValueError("anchor must be a finite scalar or a vector of length F.dim")
    fixed_anchor = fixed_anchor.copy()
    
    z = init.copy()
    c = np.zeros_like(z)
    rec = Recorder("AS-YangCai-2022", F, z, tol)

    for k in range(maxit):
        anchor_weight = 1.0 / (k + 1)
        fraction = k / (k + 1)
        residual = F.F(z) + c
        base = z + anchor_weight * (fixed_anchor - z)

        z_half = base - fraction * (eta + 2.0 * rho) * residual
        q = base - eta * F.F(z_half) - 2.0 * rho * fraction * residual
        z = F.resolvent(q, eta)
        c = (q - z) / eta

        if rec.add(z, c, accepted=True):
            break

    return rec.result(z, c, rho=rho, anchor=fixed_anchor.copy(),
                      resolvent_calls=len(rec.values))
