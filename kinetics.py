import numpy as np

R_GAS = 8.314  # 理想氣體常數 J/(mol*K)


def arrhenius_k(A: float, Ea: float, T: float) -> float:
  """根據 Arrhenius 方程式計算特定溫度 T (K) 下的反應速率常數 k。

  Args:
      A: 頻率因子 (1/s 或依級數而定)
      Ea: 活化能 (J/mol)
      T: 絕對溫度 (K)
  """
  if T <= 0:
    raise ValueError("絕對溫度 T 必須大於 0 K")
  return A * np.exp(-Ea / (R_GAS * T))


def ode_consecutive(t: float, y: np.ndarray, k1: float, k2: float) -> np.ndarray:
  """連續反應: A -> B -> C"""
  A, B, C = y
  dAdt = -k1 * A
  dBdt = k1 * A - k2 * B
  dCdt = k2 * B
  return np.array([dAdt, dBdt, dCdt], dtype=float)


def ode_reversible(t: float, y: np.ndarray, k_f: float, k_r: float) -> np.ndarray:
  """一級可逆反應: A <-> B"""
  A, B = y
  dAdt = -k_f * A + k_r * B
  dBdt = k_f * A - k_r * B
  return np.array([dAdt, dBdt], dtype=float)


def ode_parallel(t: float, y: np.ndarray, k1: float, k2: float) -> np.ndarray:
  """平行競爭反應: A -> B (主產物), A -> C (副產物)"""
  A, B, C = y
  dAdt = -(k1 + k2) * A
  dBdt = k1 * A
  dCdt = k2 * A
  return np.array([dAdt, dBdt, dCdt], dtype=float)