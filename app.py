from kinetics import (
    arrhenius_k,
    ode_consecutive,
    ode_non_isothermal_consecutive,
    ode_parallel,
    ode_reversible,
)
import numpy as np
from optimizer import fit_consecutive_kinetics, generate_synthetic_experiment
import pandas as pd
from plots import (
    analyze_consecutive_metrics,
    plot_concentration_profile,
    plot_non_isothermal_profile,
    plot_parameter_fitting,
    plot_temperature_comparison,
)
from solver import integrate_rk4, verify_solver_accuracy
import streamlit as st

st.set_page_config(
    page_title="化學反應動力學與製程最佳化模擬器", page_icon="🧪", layout="wide"
)

st.title("🧪 互動式化學反應動力學與製程最佳化模擬器")
st.markdown(
    "整合 **自研 RK4 數值求解器**、**非等溫熱失控分析** 與 **非線性實驗數據參數擬合**"
)

# 建立三個功能分頁
tab1, tab2, tab3 = st.tabs([
    "📈 1. 等溫反應器動態模擬",
    "🔥 2. 非等溫熱力學耦合 (熱失控模擬)",
    "🎯 3. 實驗數據參數擬合 (Curve Fitting)",
])

# ==============================================================================
# TAB 1: 等溫反應器動態模擬 (保留第二階段完整功能)
# ==============================================================================
with tab1:
  col_ctrl, col_main = st.columns([1, 2.6])

  with col_ctrl:
    st.subheader("⚙️ 等溫操作參數")
    reaction_type = st.selectbox(
        "選擇反應機制",
        [
            "連續反應 (A → B → C)",
            "一級可逆反應 (A ⇌ B)",
            "平行競爭反應 (A → B 主產物, A → C 副產物)",
        ],
    )
    T_celsius = st.slider("主反應溫度 T₁ (°C)", 0.0, 150.0, 52.0, 1.0)
    T_kelvin = T_celsius + 273.15

    enable_compare = st.checkbox("🔀 開啟雙溫度疊圖比較", value=False)
    if enable_compare:
      T2_celsius = st.slider("對照組溫度 T₂ (°C)", 0.0, 150.0, 75.0, 1.0)
      T2_kelvin = T2_celsius + 273.15

    t_end = st.slider("模擬總時間 (s)", 5.0, 120.0, 25.0, 5.0)
    dt = st.select_slider(
        "RK4 步長 dt (s)", [0.01, 0.02, 0.05, 0.1, 0.2], value=0.05
    )

    st.divider()
    A1 = st.number_input("頻率因子 A₁ (1/s)", value=1.2e8, format="%.2e")
    Ea1_kJ = st.slider("活化能 Ea₁ (kJ/mol)", 20.0, 100.0, 52.0, 0.5)
    A2 = st.number_input("頻率因子 A₂ (1/s)", value=6.0e7, format="%.2e")
    Ea2_kJ = st.slider("活化能 Ea₂ (kJ/mol)", 20.0, 100.0, 54.5, 0.5)

    A0 = st.number_input("初始濃度 [A]₀ (M)", 0.1, 10.0, 1.0, 0.1)
    B0 = st.number_input("初始濃度 [B]₀ (M)", 0.0, 10.0, 0.0, 0.1)

  with col_main:
    k1 = arrhenius_k(A1, Ea1_kJ * 1000.0, T_kelvin)
    k2 = arrhenius_k(A2, Ea2_kJ * 1000.0, T_kelvin)

    if reaction_type == "連續反應 (A → B → C)":
      y0 = np.array([A0, B0, 0.0])
      ode_func = ode_consecutive
      species = ["A (Reactant)", "B (Intermediate)", "C (Product)"]
      peak_idx = 1
    elif reaction_type == "一級可逆反應 (A ⇌ B)":
      y0 = np.array([A0, B0])
      ode_func = ode_reversible
      species = ["A (Reactant)", "B (Product)"]
      peak_idx = None
    else:
      y0 = np.array([A0, B0, 0.0])
      ode_func = ode_parallel
      species = ["A (Reactant)", "B (Desired)", "C (Byproduct)"]
      peak_idx = None

    t_values, y_rk4 = integrate_rk4(ode_func, y0, (0.0, t_end), dt, k1, k2)
    validation = verify_solver_accuracy(ode_func, y0, t_values, y_rk4, k1, k2)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("T₁ 速率常數 k₁", f"{k1:.4f} 1/s")
    m2.metric("T₁ 速率常數 k₂", f"{k2:.4f} 1/s")
    m3.metric("SciPy 最大誤差", f"{validation['max_error_vs_scipy']:.2e} M")
    m4.metric("質量守恆漂移", f"{validation['mass_conservation_error']:.2e} M")

    if enable_compare:
      k1_T2 = arrhenius_k(A1, Ea1_kJ * 1000.0, T2_kelvin)
      k2_T2 = arrhenius_k(A2, Ea2_kJ * 1000.0, T2_kelvin)
      _, y_rk4_T2 = integrate_rk4(ode_func, y0, (0.0, t_end), dt, k1_T2, k2_T2)
      fig1 = plot_temperature_comparison(
          t_values,
          y_rk4,
          y_rk4_T2,
          species,
          f"{T_celsius:.0f}°C",
          f"{T2_celsius:.0f}°C",
          f"溫度效應對照：{T_celsius:.0f}°C (實線) vs {T2_celsius:.0f}°C (虛線)",
      )
    else:
      fig1 = plot_concentration_profile(
          t_values,
          y_rk4,
          species,
          f"{reaction_type} @ T = {T_celsius:.1f} °C ({T_kelvin:.2f} K)",
          highlight_peak_idx=peak_idx,
      )
    st.pyplot(fig1)

# ==============================================================================
# TAB 2: 非等溫批次反應器 (能量平衡與熱失控分析)
# ==============================================================================
with tab2:
  st.markdown(
      "模擬放熱連續反應 ($A \\rightarrow B \\rightarrow C$) 在冷卻夾套移除熱量不足時，反應器溫度飆升引發的**熱失控 (Thermal Runaway)** 現象。"
  )
  col_t2_ctrl, col_t2_main = st.columns([1, 2.6])

  with col_t2_ctrl:
    st.subheader("🌡️ 熱力學與冷卻參數")
    T_init_C = st.slider("反應器初始溫度 T₀ (°C)", 20.0, 80.0, 45.0, 1.0)
    T_cool_C = st.slider("冷卻水夾套溫度 T_cool (°C)", 10.0, 60.0, 35.0, 1.0)
    UA_V = st.slider(
        "冷卻熱傳係數 UA/V (J / L·s·K)",
        min_value=10.0,
        max_value=500.0,
        value=120.0,
        step=10.0,
        help="數值越低代表冷卻能力越差，越容易發生熱失控！",
    )
    dH1_kJ = st.slider(
        "主反應焓變 ΔH₁ (kJ/mol)", -250.0, 0.0, -140.0, 5.0, help="負值代表放熱反應"
    )
    dH2_kJ = st.slider("副反應焓變 ΔH₂ (kJ/mol)", -250.0, 0.0, -90.0, 5.0)
    T_limit_C = st.number_input("安全操作上限溫度 (°C)", value=110.0, step=5.0)
    A0_noniso = st.number_input(
        "初始反應物濃度 [A]₀ (M)", 0.5, 5.0, 2.0, 0.1, key="a0_noniso"
    )

  with col_t2_main:
    y0_noniso = np.array([A0_noniso, 0.0, 0.0, T_init_C + 273.15])
    rho_Cp = 4184.0  # 水溶液體積熱容量 J/(L*K)

    t_noniso, y_noniso = integrate_rk4(
        ode_non_isothermal_consecutive,
        y0_noniso,
        (0.0, 30.0),
        0.02,
        1.2e8,
        52000.0,
        6.0e7,
        54500.0,
        dH1_kJ * 1000.0,
        dH2_kJ * 1000.0,
        rho_Cp,
        UA_V,
        T_cool_C + 273.15,
    )

    T_curve_C = y_noniso[:, 3] - 273.15
    T_peak_C = float(np.max(T_curve_C))
    t_peak_T = float(t_noniso[np.argmax(T_curve_C)])
    B_peak_noniso = float(np.max(y_noniso[:, 1]))

    k1_c, k2_c, k3_c = st.columns(3)
    k1_c.metric(
        "反應器最高溫度 T_max",
        f"{T_peak_C:.1f} °C",
        delta=f"{T_peak_C - T_init_C:+.1f} °C",
        delta_color="inverse",
    )
    k2_c.metric("最高溫發生時間", f"{t_peak_T:.2f} s")
    k3_c.metric("中間產物 [B] 峰值", f"{B_peak_noniso:.4f} M")

    if T_peak_C >= T_limit_C:
      st.error(
          f"⚠️ **熱失控警報 (Thermal Runaway Warning)**：反應器最高溫度達 **{T_peak_C:.1f} °C**，已超過安全上限 ({T_limit_C:.0f} °C)！請提高冷卻係數 `UA/V` 或降低進料濃度 `[A]₀`。"
      )
    else:
      st.success(
          f"✅ **操作安全**：反應器最高溫度 **{T_peak_C:.1f} °C** 維持在安全限制 ({T_limit_C:.0f} °C) 以內。"
      )

    fig2 = plot_non_isothermal_profile(t_noniso, y_noniso, T_limit_C=T_limit_C)
    st.pyplot(fig2)

# ==============================================================================
# TAB 3: 實驗數據參數擬合 (Nonlinear Least Squares Parameter Estimation)
# ==============================================================================
with tab3:
  st.markdown(
      "針對連續反應 ($A \\rightarrow B \\rightarrow C$)，透過**非線性最小平方法**將 RK4 微分方程組擬合至實驗量測數據，自動反推未知的速率常數 $k_1, k_2$。"
  )
  col_t3_ctrl, col_t3_main = st.columns([1, 2.6])

  with col_t3_ctrl:
    st.subheader("🔬 實驗數據來源設定")
    data_mode = st.radio(
        "選擇數據來源", ["生成模擬實驗數據 (含隨機雜訊)", "上傳自訂實驗 CSV 檔"]
    )

    if data_mode == "生成模擬實驗數據 (含隨機雜訊)":
      true_k1 = st.slider("真實設定 k₁ (1/s)", 0.05, 1.0, 0.35, 0.05)
      true_k2 = st.slider("真實設定 k₂ (1/s)", 0.05, 1.0, 0.15, 0.05)
      noise_lvl = st.slider("實驗儀器量測雜訊標準差 (M)", 0.00, 0.08, 0.025, 0.005)
      n_samples = st.slider("實驗採樣點數", 10, 40, 20, 2)

      t_exp = np.linspace(0.0, 20.0, n_samples)
      y0_exp = np.array([1.0, 0.0, 0.0])
      y_exp = generate_synthetic_experiment(
          true_k1, true_k2, y0_exp, t_exp, noise_std=noise_lvl
      )
    else:
      st.info("CSV 需包含四個欄位：`Time`, `A`, `B`, `C`")
      uploaded_file = st.file_uploader("選擇 CSV 檔案", type=["csv"])
      if uploaded_file is not None:
        df_up = pd.read_csv(uploaded_file)
        t_exp = df_up["Time"].to_numpy(dtype=float)
        y_exp = df_up[["A", "B", "C"]].to_numpy(dtype=float)
        y0_exp = y_exp[0]
      else:
        t_exp = None

  with col_t3_main:
    if t_exp is not None:
      fit_res = fit_consecutive_kinetics(t_exp, y_exp, y0_exp)

      f1, f2, f3 = st.columns(3)
      f1.metric(
          "擬合估計 k₁",
          f"{fit_res['k1_est']:.4f} ± {fit_res['k1_std_err']:.4f} 1/s",
      )
      f2.metric(
          "擬合估計 k₂",
          f"{fit_res['k2_est']:.4f} ± {fit_res['k2_std_err']:.4f} 1/s",
      )
      f3.metric("擬合優度 R²", f"{fit_res['r_squared']:.5f}")

      fig3 = plot_parameter_fitting(
          t_exp, y_exp, fit_res["t_fit"], fit_res["y_fit"], fit_res["r_squared"]
      )
      st.pyplot(fig3)