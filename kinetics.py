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
def ode_non_isothermal_consecutive(
    t: float,
    y: np.ndarray,
    A1: float,
    Ea1: float,
    A2: float,
    Ea2: float,
    dH1: float,
    dH2: float,
    rho_Cp: float,
    UA_V: float,
    T_coolant: float,
) -> np.ndarray:
  """非等溫連續反應 (A -> B -> C) 質量與能量聯立微分方程組。

  狀態向量 y = [A, B, C, T]，其中 T 為反應器即時絕對溫度 (K)。
  dT/dt = [ (-dH1)*r1 + (-dH2)*r2 - (UA/V)*(T - T_coolant) ] / (rho * Cp)
  """
  A, B, C, T = y
  # 限制溫度下限避免數值發散
  T_safe = max(T, 1.0)
  k1 = arrhenius_k(A1, Ea1, T_safe)
  k2 = arrhenius_k(A2, Ea2, T_safe)

  r1 = k1 * A
  r2 = k2 * B

  dAdt = -r1
  dBdt = r1 - r2
  dCdt = r2

  # 反應放熱項 + 冷卻夾套移除熱量項
  heat_gen = (-dH1) * r1 + (-dH2) * r2
  heat_rem = UA_V * (T_safe - T_coolant)
  dTdt = (heat_gen - heat_rem) / rho_Cp

  return np.array([dAdt, dBdt, dCdt, dTdt], dtype=float)