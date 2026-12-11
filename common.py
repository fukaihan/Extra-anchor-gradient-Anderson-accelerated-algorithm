from dataclasses import dataclass, field
import numpy as np


@dataclass
class RunResult:
    method: str
    iterations: np.ndarray
    residual_sq: np.ndarray
    x_final: np.ndarray
    c_final: np.ndarray
    status: str
    initial_residual_sq: float
    accepted: np.ndarray
    diagnostics: dict = field(default_factory=dict)
    # 对某个字段有特殊要求时可以用field()来声明

    @property
    # 语法糖，引用的时候不需要加()，使其看起来像一个属性
    def residual(self):
        return np.sqrt(self.residual_sq)


def validate(init, F, theta, maxit, tol):
    
    init = np.asarray(init, dtype=float) #把init转化为float类型
    
    if init.shape != (F.dim,) or not np.all(np.isfinite(init)):
        raise ValueError("init must be a finite vector of length M.dim")
        
    if not (0.0 < theta < 1.0 / F.L):
        raise ValueError("Require 0 < step < 1/L_F")
        
    if not isinstance(maxit, (int, np.integer)) or maxit < 1:
        raise ValueError("maxit must be a positive integer")
        
    return init.copy()


def initialize(init, F, theta):
    """
    The initialization part of G-EAG type algorithms
    """
    v = np.asarray(init, dtype=float).copy()
    q = v - theta * F.F(v)
    x = F.resolvent(q, theta) # x_0 = J_{thetaA}(v - theta.*F(v))
    c = (q - x) / theta #c_0
    
    return x, c, v


class Recorder:

    def __init__(self, method, F, x0, tol):
        self.method = method
        self.F = F
        self.tol = tol
        self.initial_residual_sq = F.tangent_residual_sq(x0)
        self.values, self.flags = [], []
        self.status = "maxit"
        self.max_graph_error = 0.0

    def add(self, x, c, accepted=False):
        
        with np.errstate(over="ignore", invalid="ignore"):
            res_sq = self.F.tangent_residual_sq(x)
        self.values.append(res_sq)
        self.flags.append(bool(accepted))
        
        if not np.isfinite(res_sq):
            self.status = "nonfinite"
            return True
        
        self.max_graph_error = max(self.max_graph_error, self.F.graph_error(x, c))
        
        if res_sq <= self.tol ** 2:
            self.status = "converged"
            return True
        
        return False

    def result(self, x, c, **diagnostics):
        # **diagnostics会自动收集所有额外关键字参数成dict
        diagnostics["max_graph_error"] = self.max_graph_error
        return RunResult(
            self.method, 
            np.arange(1, len(self.values) + 1),
            np.asarray(self.values), 
            np.asarray(x).copy(), 
            np.asarray(c).copy(),
            self.status, 
            self.initial_residual_sq, 
            np.asarray(self.flags),
            diagnostics,
        )
