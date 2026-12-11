import numpy as np
from common import Recorder, validate


def inexact_Halpern(init, F, eta, maxit=1000, *, rho=None, tol=1e-8):
    """
    Use the existing signed convention rho <= 0, so delta=-rho >= 0.
    beta_k=1/(k+2), alpha=1-rho/eta(rho>0)
    
    FBF(z_0, N, A, B_in, L):
        tau=1/2L
        z_{t+1/2}=J_{tau .* A}(z_t-tau.*(B_in(z_t)-z_0))
        z_{t+1}=z_{t+1/2}+tau.*(B_in(z_t)-z_0)-tau.*(B_in(z_{t+1/2})-z_0)
        
    Inexact Halpern:
        \tilde{J}_{F+A}(x_k) = FBF(x_k, N_k, eta.*A, I+eta.*F,1+eta.*L),
            where N_k=[4/(1-eta.*L).*(1+eta.*L) log(98 \sqrt{k+2} log(k+2))]
        x_{k+1} = beta_k x_0 + (1-beta_k)((1-alpha)x_k+alpha.*\tilde{J}_{F+A}(x_k))
    """
    eta = float(eta)
    tol = float(tol)

    x = validate(init, F, eta, maxit, tol)
    rho = float(F.rho if rho is None else rho)
    
    if not np.isfinite(rho) or rho > 0:
        raise ValueError("Use the signed convention rho <= 0")
    delta = -rho
    if not delta < eta:
        raise ValueError("Inexact Halpern requires -rho < eta < 1/L_F")
    if not callable(getattr(F, "A", None)):
        raise TypeError("The benchmark requires A(x) for outer graph diagnostics")

    anchor = x.copy()
    relaxation = 1.0 - delta / eta
    eta_L = eta * F.L
    tau = 1.0 / (2.0 * (1.0 + eta_L))
    schedule_factor = 4.0 * (1.0 + eta_L) / (1.0 - eta_L)
    
    rec = Recorder("Inexact-Halpern", F, x, tol)
    c = np.asarray(F.A(x), dtype=float)

    F_calls = 0
    resolvent_calls = 0

    if rec.initial_residual_sq <= tol ** 2:
        rec.status = "converged"
    else:
        for k in range(maxit):
            N_k = int(np.ceil(schedule_factor * np.log(
                98.0 * np.sqrt(k + 2.0) * np.log(k + 2.0) )))
            z = x.copy()
            completed = 0
            
            for _ in range(N_k):
                B_z = z + eta * F.F(z) - x
                F_calls += 1
                p = F.resolvent(z - tau * B_z, tau * eta)
                resolvent_calls += 1
                B_p = p + eta * F.F(p) - x
                F_calls += 1
                z = p + tau * (B_z - B_p)
                completed += 1
                
                if not np.all(np.isfinite(z)):
                    break

            beta = 1.0 / (k + 2.0)
            x = beta * anchor + (1.0 - beta) * (
                (1.0 - relaxation) * x + relaxation * z
            )
            c = np.asarray(F.A(x), dtype=float)
            if rec.add(x, c):
                break

    
    return rec.result(
        x, c, rho=rho, delta=delta, eta=eta,
        relaxation=relaxation, inner_step=tau, anchor=anchor,
        outer_iterations=len(rec.values),
        F_calls=F_calls, resolvent_calls=resolvent_calls,
    )
