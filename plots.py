import matplotlib.pyplot as plt
import numpy as np

# 設定 Matplotlib 使用 Windows 內建的微軟正黑體顯示中文，並修正負號顯示
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def analyze_consecutive_metrics(
    t_values: np.ndarray, y_history: np.ndarray
) -> dict:
  """計算連續反應 A -> B -> C 的關鍵工程指標"""
  A, B, C = y_history[:, 0], y_history[:, 1], y_history[:, 2]
  A0 = A[0]

  # 1. 中間產物 B 的最大濃度與發生時間 t_max
  max_b_idx = int(np.argmax(B))
  t_max = float(t_values[max_b_idx])
  b_max = float(B[max_b_idx])

  # 2. 反應物 A 消耗一半的時間 (半衰期 t_1/2)
  half_idx = np.where(A <= 0.5 * A0)[0]
  t_half = float(t_values[half_idx[0]]) if len(half_idx) > 0 else None

  # 3. 結束時的目標產物 B 相對於副產物 C 的選擇性 (Selectivity)
  selectivity_end = float(B[-1] / C[-1]) if C[-1] > 1e-9 else float("inf")

  return {
      "t_max": t_max,
      "b_max": b_max,
      "t_half": t_half,
      "final_selectivity_B_to_C": selectivity_end,
  }


def plot_concentration_profile(
    t_values: np.ndarray,
    y_history: np.ndarray,
    species_names: list[str],
    title: str,
    highlight_peak_idx: int | None = None,
):
  """繪製濃度-時間變化圖，並可選擇標註特定物種的最高點"""
  fig, ax = plt.subplots(figsize=(5.5, 3.0), dpi=90)

  for idx, name in enumerate(species_names):
    ax.plot(t_values, y_history[:, idx], label=f"[{name}]", linewidth=2.0)

  # 若有指定要標註最高點的物種（例如中間產物 B）
  if highlight_peak_idx is not None:
    peak_i = int(np.argmax(y_history[:, highlight_peak_idx]))
    t_peak = t_values[peak_i]
    y_peak = y_history[peak_i, highlight_peak_idx]
    target_name = species_names[highlight_peak_idx]

    ax.scatter([t_peak], [y_peak], color="crimson", zorder=5, s=40)
    ax.annotate(
        f"Max [{target_name}] = {y_peak:.3f} M\n@ t = {t_peak:.2f} s",
        xy=(t_peak, y_peak),
        xytext=(t_peak + 0.1 * t_values[-1], y_peak * 0.85),
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="crimson", alpha=0.8),
    )

  ax.set_title(title, fontsize=11, fontweight="bold")
  ax.set_xlabel("Time (s)", fontsize=9.5)
  ax.set_ylabel("Concentration (M)", fontsize=9.5)
  ax.legend(frameon=True, fontsize=8.5)
  ax.grid(True, linestyle="--", alpha=0.5)
  fig.tight_layout()
  return fig


def plot_temperature_comparison(
    t_values: np.ndarray,
    y_history_1: np.ndarray,
    y_history_2: np.ndarray,
    species_names: list[str],
    label_T1: str,
    label_T2: str,
    title: str,
):
  """在同一張圖上疊加兩個不同溫度的濃度變化曲線（實線 vs 虛線）"""
  fig, ax = plt.subplots(figsize=(5.5, 3.0), dpi=90)
  colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # 藍、橘、綠分別對應 A, B, C

  for idx, name in enumerate(species_names):
    c = colors[idx % len(colors)]
    # 溫度 1：實線
    ax.plot(
        t_values,
        y_history_1[:, idx],
        color=c,
        linestyle="-",
        linewidth=2.0,
        label=f"[{name}] @ {label_T1}",
    )
    # 溫度 2：虛線
    ax.plot(
        t_values,
        y_history_2[:, idx],
        color=c,
        linestyle="--",
        linewidth=2.0,
        alpha=0.85,
        label=f"[{name}] @ {label_T2}",
    )

  ax.set_title(title, fontsize=11, fontweight="bold")
  ax.set_xlabel("Time (s)", fontsize=9.5)
  ax.set_ylabel("Concentration (M)", fontsize=9.5)
  ax.legend(frameon=True, fontsize=7.5, ncol=2)
  ax.grid(True, linestyle="--", alpha=0.5)
  fig.tight_layout()
  return fig


def plot_non_isothermal_profile(
    t_values: np.ndarray, y_history: np.ndarray, T_limit_C: float = 120.0
):
  """繪製非等溫反應器的雙 Y 軸圖表：左軸為物種濃度 (M)，右軸為反應器溫度 (°C)"""
  fig, ax1 = plt.subplots(figsize=(5.5, 3.0), dpi=90)

  species = ["A (Reactant)", "B (Intermediate)", "C (Product)"]
  colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

  for idx, name in enumerate(species):
    ax1.plot(
        t_values,
        y_history[:, idx],
        color=colors[idx],
        linewidth=2.0,
        label=f"[{name}]",
    )

  ax1.set_xlabel("Time (s)", fontsize=9.5)
  ax1.set_ylabel("Concentration (M)", fontsize=9.5, color="#1f77b4")
  ax1.grid(True, linestyle="--", alpha=0.5)

  # 建立右側溫度座標軸 (K 轉 °C)
  ax2 = ax1.twinx()
  T_celsius_curve = y_history[:, 3] - 273.15
  ax2.plot(
      t_values,
      T_celsius_curve,
      color="crimson",
      linestyle="-.",
      linewidth=2.2,
      label="Reactor Temp (°C)",
  )
  ax2.axhline(
      T_limit_C,
      color="darkred",
      linestyle=":",
      linewidth=1.5,
      label=f"Safety Limit ({T_limit_C:.0f}°C)",
  )
  ax2.set_ylabel("Reactor Temperature (°C)", fontsize=9.5, color="crimson")

  # 合併左右兩軸圖例
  lines1, labels1 = ax1.get_legend_handles_labels()
  lines2, labels2 = ax2.get_legend_handles_labels()
  ax1.legend(
      lines1 + lines2,
      labels1 + labels2,
      loc="upper right",
      fontsize=7.5,
      frameon=True,
  )

  plt.title(
      "Non-Isothermal Batch Reactor: Concentration & Thermal Runaway Profile",
      fontsize=10.5,
      fontweight="bold",
  )
  fig.tight_layout()
  return fig


def plot_parameter_fitting(
    t_exp: np.ndarray,
    y_exp: np.ndarray,
    t_fit: np.ndarray,
    y_fit: np.ndarray,
    r_squared: float,
):
  """繪製實驗數據散點與 RK4 最佳擬合曲線對照圖"""
  fig, ax = plt.subplots(figsize=(5.5, 3.0), dpi=90)
  species = ["A", "B", "C"]
  colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

  for i in range(3):
    ax.scatter(
        t_exp,
        y_exp[:, i],
        color=colors[i],
        alpha=0.75,
        s=30,
        label=f"[{species[i]}] Exp Data",
    )
    ax.plot(
        t_fit,
        y_fit[:, i],
        color=colors[i],
        linewidth=2.0,
        label=f"[{species[i]}] RK4 Fit",
    )

  ax.set_title(
      f"Kinetic Parameter Estimation (Nonlinear Least Squares, R² = {r_squared:.4f})",
      fontsize=10.5,
      fontweight="bold",
  )
  ax.set_xlabel("Time (s)", fontsize=9.5)
  ax.set_ylabel("Concentration (M)", fontsize=9.5)
  ax.legend(ncol=2, fontsize=8, frameon=True)
  ax.grid(True, linestyle="--", alpha=0.5)
  fig.tight_layout()
  return fig