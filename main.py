import matplotlib.pyplot as plt
import numpy as np

#(RK4) 單步求解器
def rk4_step(f, t, y, h, *args):
  k1 = f(t, y, *args)
  k2 = f(t + 0.5 * h, y + 0.5 * h * k1, *args)
  k3 = f(t + 0.5 * h, y + 0.5 * h * k2, *args)
  k4 = f(t + h, y + h * k3, *args)
  return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

#Arrhenius 方程式：依溫度 T (K) 與活化能 Ea (J/mol) 計算速率常數 k
def calc_rate_constant(A, Ea, T):
  R = 8.314  # 理想氣體常數 J/(mol*K)
  return A * np.exp(-Ea / (R * T))

#連續反應微分方程組：A <-> B -> C
def consecutive_ode(t, y, k1, k2):
  conc_A, conc_B, conc_C = y
  dAdt = -k1 * conc_A
  dBdt = k1 * conc_A - k2 * conc_B
  dCdt = k2 * conc_B
  return np.array([dAdt, dBdt, dCdt])


#主程式執行區塊
if __name__ == "__main__":
  T = 320.0                                       #反應溫度 
  k1 = calc_rate_constant(A=1e8, Ea=52000, T=T)   #反應常數1
  k2 = calc_rate_constant(A=5e7, Ea=54000, T=T)   #反應常數2
  y0 = np.array([1.0, 0.0, 0.0])      # 初始濃度
  t_values = np.linspace(0, 30, 301)  # 模擬 0 到 30 秒(可將間隔從301調為更大數字)
  dt = t_values[1] - t_values[0]      # dt 變更小理論會變準

  y_history = np.zeros((len(t_values), 3))  #創造用來儲存反應過程的空陣列
  y_history[0] = y0                         #第一組即為初始條件

  for i in range(len(t_values) - 1):
    y_history[i + 1] = rk4_step(consecutive_ode, t_values[i], y_history[i], dt, k1, k2)

  # 找出中間產物 B 的最高濃度點
  max_idx = np.argmax(y_history[:, 1])
  t_max = t_values[max_idx]
  b_max = y_history[max_idx, 1]

  # 繪製濃度變化曲線圖
  plt.figure(figsize=(8, 5))
  plt.plot(t_values, y_history[:, 0], label="[A] Reactant", linewidth=2)
  plt.plot(t_values, y_history[:, 1], label="[B] Intermediate", linewidth=2)
  plt.plot(t_values, y_history[:, 2], label="[C] Product", linewidth=2)
  plt.scatter([t_max], [b_max], color="red", zorder=5)
  plt.annotate(
      f"Max [B] = {b_max:.3f} M\nat t = {t_max:.1f} s",
      xy=(t_max, b_max),
      xytext=(t_max + 3, b_max - 0.05),
      arrowprops=dict(arrowstyle="->", color="red"),
  )

  plt.title(f"Consecutive Reaction Kinetics (T = {T} K)")
  plt.xlabel("Time (s)")
  plt.ylabel("Concentration (M)")
  plt.legend()
  plt.grid(True, linestyle="--", alpha=0.6)
  plt.tight_layout()
  plt.show()