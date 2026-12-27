from kinetics import arrhenius_k, ode_consecutive
from solver import integrate_rk4, verify_solver_accuracy
import matplotlib.pyplot as plt
import numpy as np
from plots import (
    analyze_consecutive_metrics,
    plot_concentration_profile,
)


def run_phase1_demo():
  # 1. 設定操作條件 (溫度 325 K)
  T = 325.0
  k1 = arrhenius_k(A=1.2e8, Ea=52000.0, T=T)
  k2 = arrhenius_k(A=6.0e7, Ea=54500.0, T=T)

  # 2. 初始條件與模擬時間設定
  y0 = np.array([1.0, 0.0, 0.0])  # [A0, B0, C0]
  t_span = (0.0, 25.0)
  dt = 0.05

  # 3. 執行手寫 RK4 積分
  t_values, y_rk4 = integrate_rk4(ode_consecutive, y0, t_span, dt, k1, k2)

  # 4. 進行數值精度與質量守恆驗證
  validation = verify_solver_accuracy(
      ode_consecutive, y0, t_values, y_rk4, k1, k2
  )
  metrics = analyze_consecutive_metrics(t_values, y_rk4)

  print("=== 第一階段：數值求解器驗證報告 ===")
  print(f"反應溫度 T = {T} K | k1 = {k1:.4f} 1/s, k2 = {k2:.4f} 1/s")
  print(
      "與 SciPy (RK45) 最大絕對誤差 :"
      f" {validation['max_error_vs_scipy']:.2e} M"
  )
  print(
      "質量守恆總濃度漂移誤差      :"
      f" {validation['mass_conservation_error']:.2e} M"
  )
  print(
      f"中間產物 [B] 峰值           : {metrics['b_max']:.4f} M (發生於 t ="
      f" {metrics['t_max']:.2f} s)"
  )
  print(f"反應物 [A] 半衰期 t_1/2     : {metrics['t_half']} s")

  # 5. 繪製並顯示結果圖表
  fig = plot_concentration_profile(
      t_values=t_values,
      y_history=y_rk4,
      species_names=["A (Reactant)", "B (Intermediate)", "C (Product)"],
      title=f"Consecutive Reaction Kinetics Simulation (T = {T} K)",
      highlight_peak_idx=1,
  )
  plt.show()


if __name__ == "__main__":
  run_phase1_demo()