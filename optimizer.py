import numpy as np
from scipy.optimize import curve_fit
from solver import integrate_rk4
from kinetics import ode_consecutive


def generate_synthetic_experiment(
    true_k1: float,
    true_k2: float,
    y0: np.ndarray,
    t_exp: np.ndarray,
    noise_std: float = 0.02,
    seed: int = 42,
) -> np.ndarray:
  """生成帶有高斯量測雜訊的模擬實驗數據（供測試與 Demo 展示用）"""
  rng = np.random.default_rng(seed)
  t_fine, y_fine = integrate_rk4(
      ode_consecutive, y0, (t_exp[0], t_exp[-1]), 0.02, true_k1, true_k2
  )
  # 內插取出對應實驗採樣時間點的濃度
  y_clean = np.column_stack(
      [np.interp(t_exp, t_fine, y_fine[:, i]) for i in range(y_fine.shape[1])]
  )
  noise = rng.normal(0.0, noise_std, size=y_clean.shape)
  y_noisy = np.clip(y_clean + noise, 0.0, None)  # 濃度不可為負值
  return y_noisy


def fit_consecutive_kinetics(
    t_exp: np.ndarray,
    y_exp: np.ndarray,
    y0: np.ndarray,
    initial_guess: tuple[float, float] = (0.1, 0.1),
) -> dict:
  """使用非線性最小平方法 (Levenberg-Marquardt / TRF) 從實驗濃度數據擬合 k1 與 k2。"""
  dt_sim = min(0.05, float(np.min(np.diff(t_exp))) / 2.0)

  def model_wrapper(t_points, k1_fit, k2_fit):
    t_sim, y_sim = integrate_rk4(
        ode_consecutive, y0, (t_points[0], t_points[-1]), dt_sim, k1_fit, k2_fit
    )
    y_interp = np.column_stack(
        [np.interp(t_points, t_sim, y_sim[:, i]) for i in range(3)]
    )
    return y_interp.ravel()  # 攤平為一維向量以同時擬合 A, B, C 三條曲線

  popt, pcov = curve_fit(
      model_wrapper,
      t_exp,
      y_exp.ravel(),
      p0=initial_guess,
      bounds=(0.0, np.inf),
  )

  k1_est, k2_est = float(popt[0]), float(popt[1])
  perr = np.sqrt(np.diag(pcov))  # 參數估計標準誤差 (1 sigma)

  # 計算擬合曲線與 R^2 決定係數
  t_fit, y_fit = integrate_rk4(
      ode_consecutive, y0, (t_exp[0], t_exp[-1]), dt_sim, k1_est, k2_est
  )
  y_pred_at_exp = np.column_stack(
      [np.interp(t_exp, t_fit, y_fit[:, i]) for i in range(3)]
  )

  ss_res = float(np.sum((y_exp - y_pred_at_exp) ** 2))
  ss_tot = float(np.sum((y_exp - np.mean(y_exp)) ** 2))
  r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

  return {
      "k1_est": k1_est,
      "k2_est": k2_est,
      "k1_std_err": float(perr[0]),
      "k2_std_err": float(perr[1]),
      "r_squared": r_squared,
      "t_fit": t_fit,
      "y_fit": y_fit,
  }