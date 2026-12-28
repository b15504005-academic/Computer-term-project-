# 🧪 互動式化學反應動力學與製程最佳化模擬器
Interactive Chemical Reaction Kinetics & Process Optimization Simulator

此次「計算機程式」期末專題(Term project)。以本學期所學習到的 Python 開發，結合**自研四階龍格-庫塔法（RK4）數值求解器**、**Arrhenius 溫度效應**、**非等溫熱力學耦合（熱失控模擬）**與**非線性實驗數據參數擬合**，並透過 Streamlit 建構即時互動網頁平台。

## 1.程式功能與目的

在化學工業與材料製程中，許多高價值化學品屬於連續反應( A->B->C )的中間產物 B。若反應時間過短，反應物轉化率不足；若反應時間過長或溫度過高，目標產物 B 又會進一步降解反應成副產物 C，甚至因放熱反應累積引發危險的**熱失控（Thermal Runaway）**。
我設想出來的程式想要解決上述製程設計與安全評估難題，提供四大核心功能：
1. **多機制等溫反應器動態模擬**： 支援連續反應、一級可逆反應與平行競爭反應之濃度時間序列模擬，並自動計算中間產物最大採收時間（t-max）與半衰期。
2. **雙溫度效應疊圖對照**： 可於同一圖表即時比較兩組不同操作溫度（實線 vs. 虛線）對反應速率與產物選擇性的影響。
3. **非等溫批次反應器熱失控分析**： 耦合質量平衡與能量平衡微分方程組，評估冷卻夾套熱傳能力不足時的溫度飆升風險。
4. **實驗數據反推參數擬合（Parameter Estimation）**： 匯入帶有量測雜訊的實驗濃度數據，透過非線性最小平方法自動擬合未知速率常數 k1,k2 並評估擬合優度R^2。

## 2.主要原理與理論依據

主要運用了普通化學、反應工程與工程數學（數值方法）的五個核心公式

### (1) Arrhenius 溫度效應方程式
反應速率常數 k 隨絕對溫度 T 的變化遵循 Arrhenius 定律：

k(T) = A* exp(-Ea/(R*T))
其中:
* k：反應速率常數（1/s）
* A：頻率因子 / 指前因子（1/s）
* Ea：反應活化能（J/mol）
* R：理想氣體常數（8.314J/(mol*K)）
* T：絕對溫度（K）

### (2) 等溫耦合常微分方程組（Coupled ODEs）
針對三種常見一級反應動力學模型，建立物種濃度隨時間變化的微分方程組：
* **連續反應（A -> B -> C）**：
  d[A]/dt = -k1*[A]
  d[B]/dt = k1*[A]-k2*[B]
  d[C]/dt = k2*[B]
* **一級可逆反應（A <-> B）**：
  d[A]/dt = -kf*[A] + kr*[B]
  d[B]/dt = kf*[A] - kr*[B]
* **平行競爭反應（A -> B simultaneously A -> C）：**
  d[A]/dt = -(k1 + k2)*[A]
  d[B]/dt = k1*[A]
  d[C]/dt = k2*[A]

### (3) 非等溫批次反應器能量平衡（Thermal Runaway 模型）
在非等溫放熱反應中，反應器溫度 T(t) 成為第四個狀態變數，需將質量平衡與能量守恆聯立求解：

dT/dt = [ (-ΔH1)*k1*[A] + (-ΔH2)*k2*[B] - (UA/V)*(T - T_coolant) ] / (rho *Cp)

* ΔH1, ΔH2：主反應與副反應莫耳反應焓（J/mol，放熱反應為負值）
* UA/V：單位體積冷卻熱傳係數(J/(L·s·K))
* T_coolant：冷卻水溫度（K）
* rho * Cp：溶液的體積熱容量（預設為水溶液 4184 J/(L·K)）

### (4) 四階龍格-庫塔法（4th-Order Runge-Kutta Method, RK4）
對於 dy/dt = f(t, y) 的微分方程，給定時間步長 h = dt，每次往前推一步時，會在區間內取四個點的斜率做加權平均（中間兩點權重佔 2 倍）（局部截斷誤差為 O(h^5)，全域誤差為 O(h^4)）：
k1 = f(t_n, y_n)
k2 = f(t_n + 0.5*h, y_n + 0.5*h*k1)
k3 = f(t_n + 0.5*h, y_n + 0.5*h*k2)
k4 = f(t_n + h, y_n + h*k3)
y_(n+1) = y_n + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)

### (5) 非線性最小平方法參數擬合（Nonlinear Least Squares）
當我們有實驗量測到的濃度 y_exp 時，透過調整 k1, k2，
讓模型算出的濃度 y_sim 與實驗數據之間的「誤差平方總和」越小越好，
並用決定係數 R^2 判斷準確度（越接近 1 代表越準）：
誤差平方總和 = sum( (y_exp - y_sim)^2 )
R^2 = 1 - [ sum( (y_exp - y_sim)^2 ) / sum( (y_exp - y_exp_avg)^2 ) ]

## 3. 安裝與使用方式

### 執行環境與必要套件
* **Python 版本：** Python 3.10 以上
* **必要套件：** `numpy`、`scipy`、`matplotlib`、`pandas`、`streamlit`

### 安裝步驟
1. 複製本儲存庫至本機：
   ```bash
   git clone [https://github.com/b15504005-academic/Computer-term-project-.git](https://github.com/b15504005-academic/Computer-term-project-.git)
   cd Computer-term-project-
   ```
2. 安裝所需相依套件：
   ```bash
   pip install -r requirements.txt
   ```

### 執行方式
在終端機中輸入以下指令啟動網頁介面：
```bash
streamlit run app.py
```
執行後瀏覽器會自動打開 `http://localhost:8501`。點選上方三個分頁即可切換功能，拖拉左側滑桿就能即時看到曲線變化，也能在下方表格下載 CSV 數據檔。

## 4. 成果展示
<img width="1243" height="546" alt="image 雙溫度比較" src="https://github.com/user-attachments/assets/c838383b-81b0-4abf-b862-ef63997687f2" />
<img width="1053" height="505" alt="image 過熱崩潰" src="https://github.com/user-attachments/assets/4a33d740-2f12-4f9f-aa17-5e5157e9ab9e" />
<img width="1257" height="567" alt="image 實驗模擬" src="https://github.com/user-attachments/assets/9d322433-9772-4c33-a240-ccd3c245ebd5" />

## 5. 程式架構說明（理論與模組對應）

本專案依照功能將程式拆成數個獨立的 `.py` 檔案，讓物理公式、數值計算與網頁介面各自獨立、方便維護：

| 檔案名稱 | 主要函式 | 對應的理論原理與實作功能 |
| :--- | :--- | :--- |
| **`kinetics.py`** | `arrhenius_k()`<br>`ode_consecutive()`<br>`ode_reversible()`<br>`ode_parallel()`<br>`ode_non_isothermal_consecutive()` | 實作 **Arrhenius 公式** 與四種反應的 **微分方程組（ODEs）**。所有微分方程都統一輸入 `(t, y, *args)` 的格式，讓等溫濃度模型與非等溫熱失控模型（`[A, B, C, T]`）都能共用同一個求解器。 |
| **`solver.py`** | `rk4_step()`<br>`integrate_rk4()`<br>`verify_solver_accuracy()` | 實作手寫的 **RK4 四階龍格-庫塔法** 單步與全時域積分；並用 `scipy.integrate.solve_ivp` 驗證數值誤差與質量守恆。 |
| **`optimizer.py`** | `generate_synthetic_experiment()`<br>`fit_consecutive_kinetics()` | 負責產生模擬實驗數據，並呼叫 `scipy.optimize.curve_fit` 執行 **最小平方法參數擬合**，反推 k1, k2 的最佳數值、誤差範圍與 R^2。 |
| **`plots.py`** | `analyze_consecutive_metrics()`<br>`plot_concentration_profile()`<br>`plot_temperature_comparison()`<br>`plot_non_isothermal_profile()`<br>`plot_parameter_fitting()` | 負責找出中間產物最高點（t_max）與半衰期，並使用 `Matplotlib` 畫出濃度變化圖、雙溫度疊圖、雙 Y 軸溫度飆升圖與擬合散點圖。 |
| **`app.py`** | Streamlit 網頁主程式 | 整合上述所有模組，建立三個功能分頁（Tabs）、左側參數滑桿、上方 KPI 指標卡片、熱失控警告提示與 CSV 數據下載按鈕。 |

---

## 6. 參考資料來源

1. **教科書參考：**
   * Fogler, H. S. (2020). *Elements of Chemical Reaction Engineering* (6th ed.). Prentice Hall.（反應速率定律、非等溫反應器設計與熱失控分析）
   * Chapra, S. C., & Canale, R. P. (2021). *Numerical Methods for Engineers* (8th ed.). McGraw-Hill.（四階龍格-庫塔法 RK4 公式推導與誤差分析）
2. **官方套件文件：**
   * SciPy 官方文件（`scipy.integrate.solve_ivp` 與 `scipy.optimize.curve_fit`）：https://docs.scipy.org/doc/scipy/
   * NumPy 官方文件：https://numpy.org/doc/
   * Streamlit 官方文件：https://docs.streamlit.io/
   * Matplotlib 官方文件：https://matplotlib.org/stable/
3. **Github 已知程式使用**
   * 此Term project並未使用Github上已存在之程式