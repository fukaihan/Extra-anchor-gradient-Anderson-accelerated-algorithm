from collections import deque
import numpy as np
from common import Recorder, initialize, validate


def geag_aa(init, F, eps_f, theta, maxit=1000, *, m=3, eta0=100.0,
            tol=1e-8, rcond=1e-12):

    # Initialization
    init = validate(init, F, theta, maxit, tol)       
    x, c, v = initialize(init, F, theta)
    
    rec = Recorder("G-EAG-AA", F, x, tol)
    history = deque(maxlen=int(m) + 1)   #最多保存m+1个变量
    D_values, thresholds = [], []
    candidate_failures = 0
    resolvent_calls = 1

    for k in range(maxit):
        
        eps, eps_plus = float(eps_f(k)), float(eps_f(k + 1))
        if not np.all(np.isfinite([eps, eps_plus])) or min(eps, eps_plus) < 0:
            raise ValueError("eps_f must be nonnegative and finite")
        t_plus = theta * eps_plus
        lam = theta / (1.0 + t_plus)      
        b = t_plus / (1.0 + t_plus)

        # Step1 : Extra-anchor-gradient part
        y = x - theta * eps * (x - v) - theta * (F.F(x) + c)
        q_bar = (x + t_plus * v - theta * F.F(y)) / (1.0 + t_plus)
        resolvent_calls += 1
        x_bar = F.resolvent(q_bar, lam)
        c_bar = (q_bar - x_bar) / lam
        omega_bar = x_bar + lam * c_bar - b * v
        
        # Step2 : Anderson accelerated(m) part
        v_bar = (v + x_bar) / 2.0
        r = v_bar - v

        history.append((x_bar - x, c_bar - c, r,
                        x_bar.copy(), c_bar.copy(), v.copy(), v_bar.copy()))
        R = np.column_stack([
            np.concatenate((h[0] + lam * h[1], h[2])) for h in history
        ])
        
        accepted = False
        D = np.inf
        threshold = eta0 / (k + 2) ** 2

        try:
            if not np.all(np.isfinite(R)):
                raise FloatingPointError("nonfinite AA residuals")
                
            m_k = min(m, k)
            
            if m_k == 0:
                gamma = np.empty(0)
                weights = np.ones(1)
                
            else:
                delta_R = np.diff(R, axis=1)
                gamma = np.linalg.lstsq(delta_R, R[:, -1], rcond=rcond)[0]
                weights = np.concatenate((gamma[:1], np.diff(gamma),
                                          [1.0 - gamma[-1]]))
                
            if not np.all(np.isfinite(weights)):
                raise FloatingPointError("nonfinite AA weights")

            omega_outputs = np.column_stack([
                h[3] + lam * h[4] - b * h[5] for h in history
            ])
            v_outputs = np.column_stack([h[6] for h in history])
            omega_tilde = (omega_outputs[:, -1]
                         - np.diff(omega_outputs, axis=1) @ gamma)
            v_tilde = v_outputs[:, -1] - np.diff(v_outputs, axis=1) @ gamma

            # Step3 : Safeguard part.
            D_sq = ((1.0 + t_plus) ** 2 * np.sum((omega_tilde - omega_bar) ** 2)
                    + np.sum((v_tilde - v) ** 2) / (k + 2))
            D = float(np.sqrt(D_sq))

            if np.isfinite(D) and D <= threshold:
                q_tilde = omega_tilde + b * v_tilde
                resolvent_calls += 1
                x_tilde = F.resolvent(q_tilde, lam)
                c_tilde = (q_tilde - x_tilde) / lam
                
                if not (np.all(np.isfinite(x_tilde)) and np.all(np.isfinite(c_tilde))):
                    raise FloatingPointError("nonfinite AA candidate")
                    
                x, c, v = x_tilde, c_tilde, v_tilde
                accepted = True
                
        except (np.linalg.LinAlgError, FloatingPointError):
            candidate_failures += 1

        if not accepted:
            x, c = x_bar, c_bar

        D_values.append(D)
        thresholds.append(threshold)
        
        if rec.add(x, c, accepted=accepted):
            break

    return rec.result(
        x, c, v_final=v, D=np.asarray(D_values), threshold=np.asarray(thresholds),
        candidate_failures=candidate_failures,
        resolvent_calls=resolvent_calls
    )
