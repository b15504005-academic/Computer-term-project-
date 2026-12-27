from typing import Callable, Tuple
import numpy as np
from scipy.integrate import solve_ivp


def rk4_step(
    f: Callable, t: float, y: np.ndarray, h: float, *args
) -> np.ndarray:
  """單步四階龍格-庫塔法 (RK4) 更新公式"""
  k1 = f(t, y, *args)
  k2 = f(t + 0.5 * h, y + 0.5 * h * k1, *args)
  k3 = f(t + 0.5 * h, y + 0.5 * h * k2, *args)
  k4 = f(t + h, y + h * k3, *args)
  return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_rk4(
    f: Callable, y0: np.ndarray, t_span: Tuple[float, float], dt: float, *args
) -> Tuple[np.ndarray, np.ndarray]:
  """執行完整時間區間的 RK4 積分"""
  t_start, t_end = t_span
  num_steps = int(np.round((t_end - t_start) / dt))
  t_values = np.linspace(t_start, t_end, num_steps + 1)
  h = t_values[1] - t_values[0]

  y_history = np.zeros((len(t_values), len(y0)), dtype=float)
  y_history[0] = y0

  for i in range(num_steps):
    y_history[i + 1] = rk4_step(f, t_values[i], y_history[i], h, *args)

  return t_values, y_history


def verify_solver_accuracy(
    f: Callable,
    y0: np.ndarray,
    t_values: np.ndarray,
    y_rk4: np.ndarray,
    *args,
) -> dict:
  """與 SciPy solve_ivp (RK45 高精度模式) 進行誤差比對，並檢核質量守恆。"""
  sol = solve_ivp(
      fun=lambda t, y: f(t, y, *args),
      t_span=(t_values[0], t_values[-1]),
      y0=y0,
      t_eval=t_values,
      method="RK45",
      rtol=1e-10,
      atol=1e-12,
  )
  y_scipy = sol.y.T  # 轉置為 (時間點數, 物種數)

  max_abs_error = float(np.max(np.abs(y_rk4 - y_scipy)))
  initial_mass = float(np.sum(y0))
  final_mass = float(np.sum(y_rk4[-1]))
  mass_drift = abs(final_mass - initial_mass)

  return {
      "max_error_vs_scipy": max_abs_error,
      "initial_total_conc": initial_mass,
      "final_total_conc": final_mass,
      "mass_conservation_error": mass_drift,
  }