import matplotlib.pyplot as plt
import numpy as np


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
  fig, ax = plt.subplots(figsize=(8, 5))

  for idx, name in enumerate(species_names):
    ax.plot(t_values, y_history[:, idx], label=f"[{name}]", linewidth=2.2)

  # 若有指定要標註最高點的物種（例如中間產物 B）
  if highlight_peak_idx is not None:
    peak_i = int(np.argmax(y_history[:, highlight_peak_idx]))
    t_peak = t_values[peak_i]
    y_peak = y_history[peak_i, highlight_peak_idx]
    target_name = species_names[highlight_peak_idx]

    ax.scatter([t_peak], [y_peak], color="crimson", zorder=5, s=45)
    ax.annotate(
        f"Max [{target_name}] = {y_peak:.3f} M\n@ t = {t_peak:.2f} s",
        xy=(t_peak, y_peak),
        xytext=(t_peak + 0.1 * t_values[-1], y_peak * 0.9),
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2),
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="crimson", alpha=0.8),
    )

  ax.set_title(title, fontsize=13, fontweight="bold")
  ax.set_xlabel("Time (s)", fontsize=11)
  ax.set_ylabel("Concentration (M)", fontsize=11)
  ax.legend(frameon=True, fontsize=10)
  ax.grid(True, linestyle="--", alpha=0.5)
  fig.tight_layout()
  return fig