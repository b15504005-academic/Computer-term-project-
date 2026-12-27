import streamlit as st
import numpy as np
import pandas as pd

# 直接匯入你第一階段建立的三個核心模組
from kinetics import arrhenius_k, ode_consecutive, ode_reversible, ode_parallel
from solver import integrate_rk4, verify_solver_accuracy
from plots import analyze_consecutive_metrics, plot_concentration_profile

# 設定網頁標題與寬版版面
st.set_page_config(
    page_title="化學反應動力學與製程模擬器",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 互動式化學反應動力學與製程最佳化模擬器")
st.markdown("結合 **Arrhenius 溫度效應** 與 **自研四階龍格-庫塔法 (RK4)** 之動態模擬平台")

# ==========================================
# 左側邊欄：操作條件與動力學參數控制面板
# ==========================================
st.sidebar.header("⚙️ 反應器操作參數設定")

# 1. 選擇反應機制
reaction_type = st.sidebar.selectbox(
    "選擇反應機制",
    [
        "連續反應 (A → B → C)",
        "一級可逆反應 (A ⇌ B)",
        "平行競爭反應 (A → B 主產物, A → C 副產物)"
    ]
)

# 2. 操作溫度與時間設定
T_celsius = st.sidebar.slider("反應溫度 T (°C)", min_value=0.0, max_value=150.0, value=52.0, step=1.0)
T_kelvin = T_celsius + 273.15
st.sidebar.caption(f"換算絕對溫度：**{T_kelvin:.2f} K**")

t_end = st.sidebar.slider("模擬總時間 (s)", min_value=5.0, max_value=120.0, value=25.0, step=5.0)
dt = st.sidebar.select_slider("RK4 積分步長 dt (s)", options=[0.01, 0.02, 0.05, 0.1, 0.2], value=0.05)

st.sidebar.divider()
st.sidebar.subheader("🔬 Arrhenius 動力學參數")

# 步驟 1 參數 (k1 或 k_f)
A1 = st.sidebar.number_input("頻率因子 A₁ (1/s)", value=1.2e8, format="%.2e")
Ea1_kJ = st.sidebar.slider("活化能 Ea₁ (kJ/mol)", min_value=20.0, max_value=100.0, value=52.0, step=0.5)

# 步驟 2 參數 (k2 或 k_r)
A2 = st.sidebar.number_input("頻率因子 A₂ (1/s)", value=6.0e7, format="%.2e")
Ea2_kJ = st.sidebar.slider("活化能 Ea₂ (kJ/mol)", min_value=20.0, max_value=100.0, value=54.5, step=0.5)

# 計算當前溫度下的速率常數 k (注意 kJ/mol 需乘 1000 轉成 J/mol)
k1 = arrhenius_k(A=A1, Ea=Ea1_kJ * 1000.0, T=T_kelvin)
k2 = arrhenius_k(A=A2, Ea=Ea2_kJ * 1000.0, T=T_kelvin)

st.sidebar.divider()
st.sidebar.subheader("💧 初始物種濃度 (M)")
A0 = st.sidebar.number_input("初始反應物 [A]₀ (M)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
B0 = st.sidebar.number_input("初始物種 [B]₀ (M)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)

# ==========================================
# 主畫面：執行數值積分與視覺化呈現
# ==========================================
if reaction_type == "連續反應 (A → B → C)":
    C0 = st.sidebar.number_input("初始產物 [C]₀ (M)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
    y0 = np.array([A0, B0, C0])
    ode_func = ode_consecutive
    species = ["A (Reactant)", "B (Intermediate)", "C (Product)"]
    peak_idx = 1  # 標註中間產物 B 的最高點
    k_labels = (f"k₁ = {k1:.4f} 1/s", f"k₂ = {k2:.4f} 1/s")

elif reaction_type == "一級可逆反應 (A ⇌ B)":
    y0 = np.array([A0, B0])
    ode_func = ode_reversible
    species = ["A (Reactant)", "B (Product)"]
    peak_idx = None
    k_labels = (f"正反應 k_f = {k1:.4f} 1/s", f"逆反應 k_r = {k2:.4f} 1/s")

else:
    C0 = st.sidebar.number_input("初始副產物 [C]₀ (M)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
    y0 = np.array([A0, B0, C0])
    ode_func = ode_parallel
    species = ["A (Reactant)", "B (Desired)", "C (Byproduct)"]
    peak_idx = None
    k_labels = (f"主反應 k₁ = {k1:.4f} 1/s", f"副反應 k₂ = {k2:.4f} 1/s")

# 執行手寫 RK4 積分與 SciPy 精度比對
t_values, y_rk4 = integrate_rk4(ode_func, y0, (0.0, t_end), dt, k1, k2)
validation = verify_solver_accuracy(ode_func, y0, t_values, y_rk4, k1, k2)

# 上方 KPI 數據卡片列
col1, col2, col3, col4 = st.columns(4)
col1.metric("速率常數 1", k_labels[0].split(" = ")[1], help=k_labels[0])
col2.metric("速率常數 2", k_labels[1].split(" = ")[1], help=k_labels[1])
col3.metric("與 SciPy 最大誤差", f"{validation['max_error_vs_scipy']:.2e} M")
col4.metric("質量守恆漂移", f"{validation['mass_conservation_error']:.2e} M")

# 如果是連續反應，額外顯示中間產物 B 的最佳採收時間與選擇性
if reaction_type == "連續反應 (A → B → C)":
    metrics = analyze_consecutive_metrics(t_values, y_rk4)
    st.info(
        f"📌 **製程最佳化提示**：中間產物 **[B]** 將於 **t = {metrics['t_max']:.2f} s** 達到最高濃度 "
        f"**{metrics['b_max']:.4f} M**；反應物 [A] 半衰期為 **{metrics['t_half']} s**。"
    )

# 繪製動態濃度曲線圖
fig = plot_concentration_profile(
    t_values=t_values,
    y_history=y_rk4,
    species_names=species,
    title=f"{reaction_type} @ T = {T_celsius:.1f} °C ({T_kelvin:.2f} K)",
    highlight_peak_idx=peak_idx
)
st.pyplot(fig)

# 下方展開區：檢視數據表與匯出 CSV
with st.expander("📊 檢視時間序列濃度數據表 & 匯出 CSV"):
    df_result = pd.DataFrame(y_rk4, columns=species)
    df_result.insert(0, "Time (s)", np.round(t_values, 4))
    st.dataframe(df_result, use_container_width=True)

    csv_data = df_result.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ 下載模擬數據 (CSV)",
        data=csv_data,
        file_name=f"kinetics_sim_{int(T_kelvin)}K.csv",
        mime="text/csv"
    )