import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import cantera as ct

# ----------------------------------------------------------
# 目标"准声点"：我们只积分到 Ma^2 = TARGET_MA2，而不是硬顶到 1
# ----------------------------------------------------------
TARGET_MA2 = 0.9999999   # 纯气相爆轰推荐取 0.9999


def compute_post_shock_gas_state(model, rho1, p1, u1, T1=None, Y1_dict=None,
                                 use_iteration=True, tol=1e-7, max_iter=30):
    """
    冻结正激波关系，固定 gamma。
    """
    gamma = model.gamma
    if gamma is None:
        gamma = 1.3

    gas = model.gas

    # 构建组分数组
    if Y1_dict is not None:
        Y1 = np.zeros(model.ns)
        for name, val in Y1_dict.items():
            if name in model.species_index:
                Y1[model.species_index[name]] = val
        s = Y1.sum()
        if s > 0.0:
            Y1 /= s
        else:
            raise ValueError("组分质量分数之和必须 > 0")
    else:
        if T1 is None:
            raise ValueError("如果未提供 Y1_dict，必须提供 T1")
        Y1 = gas.Y

    W = gas.molecular_weights
    inv_MW_mix = np.sum(Y1 / W)
    MW_mix = 1.0 / inv_MW_mix
    R_univ = ct.gas_constant
    R_g = R_univ / MW_mix

    if T1 is None:
        T1 = p1 / (rho1 * R_g)

    gamma_prev = gamma
    a1 = np.sqrt(gamma_prev * p1 / rho1)
    M1 = u1 / a1

    if M1 <= 1.0:
        raise ValueError(
            f"预激波马赫数 M1={M1:.3f} <= 1，不能形成正常激波，请检查波速/前缘状态。"
        )

    p2_p1 = 1.0 + 2.0 * gamma_prev / (gamma_prev + 1.0) * (M1**2 - 1.0)
    rho2_rho1 = ((gamma_prev + 1.0) * M1**2) / (2.0 + (gamma_prev - 1.0) * M1**2)

    p2 = p2_p1 * p1
    rho2 = rho2_rho1 * rho1
    u2 = (rho1 * u1) / rho2

    if not use_iteration:
        return rho2, p2, u2

    # 温度范围限制
    T_min = 100.0   # 最小温度 [K]
    T_max = 5000.0  # 最大温度 [K]

    for iter_count in range(max_iter):
        T2 = p2 / (rho2 * R_g)

        # 确保温度在合理范围内
        if T2 < T_min or T2 > T_max:
            import warnings
            warnings.warn(
                f"compute_post_shock_gas_state: 计算得到的温度 T2={T2:.1f}K 超出合理范围 "
                f"[{T_min:.1f}, {T_max:.1f}]K，已限制到范围内"
            )
            T2 = max(T_min, min(T2, T_max))
            # 根据限制后的温度重新计算密度（保持压强不变）
            rho2 = p2 / (R_g * T2)
            u2 = (rho1 * u1) / rho2

        gamma_new = gamma  # 固定

        gamma_rel_change = 0.0

        p2_p1_new = 1.0 + 2.0 * gamma_new / (gamma_new + 1.0) * (M1**2 - 1.0)
        rho2_rho1_new = ((gamma_new + 1.0) * M1**2) / (2.0 + (gamma_new - 1.0) * M1**2)

        p2_new = p2_p1_new * p1
        rho2_new = rho2_rho1_new * rho1
        u2_new = (rho1 * u1) / rho2_new

        p2_rel_change = abs(p2_new - p2) / (p2 + 1e-30)
        rho2_rel_change = abs(rho2_new - rho2) / (rho2 + 1e-30)
        T2_new = p2_new / (rho2_new * R_g)

        # 确保新温度在合理范围内
        T2_new = max(T_min, min(T2_new, T_max))

        T2_rel_change = abs(T2_new - T2) / (T2 + 1e-30)

        p2 = p2_new
        rho2 = rho2_new
        u2 = u2_new
        gamma_prev = gamma_new

        max_rel_change = max(gamma_rel_change, p2_rel_change,
                             rho2_rel_change, T2_rel_change)
        if max_rel_change < tol:
            break

    if iter_count == max_iter - 1:
        import warnings
        warnings.warn(
            f"compute_post_shock_gas_state: 迭代未收敛（{max_iter} 次迭代后，"
            f"最大相对变化 = {max_rel_change:.2e}）"
        )

    return rho2, p2, u2


def make_initial_state(model, rho_c0, p0, u_c0,
                       N_p0, m_p0, u_p0, T_p0,
                       Y0_dict):
    """
    根据原始变量构建初始状态向量 y0。

    状态向量：
      0:  rho_c
      1:  p
      2:  u_c
      3:  N_p
      4:  m_p
      5:  u_p
      6:  h_p = c_eff * T_p   （固体“焓变量”，c_eff 由 Y_Al / Y_Al2O3 后算）
      7..7+ns-1: F_i = rho_c * u_c * Y_i
      7+ns:   Y_Al
      7+ns+1: Y_Al2O3
      7+ns+2: λ_i  （诱导步反应进度）
      7+ns+3: λ_r  （放热步反应进度）
    """
    ns = model.ns
    Y0 = np.zeros(ns)
    for name, val in Y0_dict.items():
        if name not in model.species_index:
            raise KeyError(f"物种 '{name}' 不在机理中: {model.species_names}")
        Y0[model.species_index[name]] = val

    s = Y0.sum()
    if s <= 0.0:
        raise ValueError("初始质量分数之和必须 > 0")
    Y0 /= s

    F0 = rho_c0 * u_c0 * Y0

    Y_Al0 = getattr(model, "Y_Al0", 1.0)
    Y_Al2O30 = getattr(model, "Y_Al2O30", 0.0)

    # 初始固相内部质量分数归一化，用于混合比热
    Y_sum0 = Y_Al0 + Y_Al2O30
    if Y_sum0 > 1e-12:
        Y_Al0_n = Y_Al0 / Y_sum0
        Y_Al2O30_n = Y_Al2O30 / Y_sum0
    else:
        Y_Al0_n = 1.0
        Y_Al2O30_n = 0.0

    # 初始混合比热 c_eff0(Y_Al, Y_Al2O3)
    c_eff0 = Y_Al0_n * model.c_Al + Y_Al2O30_n * model.c_Al2O3

    # 初始固体焓变量：h_p0 = c_eff0 * T_p0
    h_p0 = c_eff0 * T_p0

    # 比原来多了两个进度变量 λ_i, λ_r
    y0 = np.empty(7 + ns + 2 + 2)
    y0[0] = rho_c0
    y0[1] = p0
    y0[2] = u_c0
    y0[3] = N_p0
    y0[4] = m_p0
    y0[5] = u_p0
    y0[6] = h_p0
    y0[7:7 + ns] = F0
    y0[7 + ns] = Y_Al0
    y0[7 + ns + 1] = Y_Al2O30
    # 两步反应进度初始都为 0（刚过激波，尚未反应）
    y0[7 + ns + 2] = 0.0  # λ_i
    y0[7 + ns + 3] = 0.0  # λ_r
    return y0


def make_post_shock_initial_state(
    model,
    rho1, p1, u1,
    N_p1, m_p1, u_p1, T_p1,
    Y1_dict,
    T1=None,
    verbose=False,
):
    """
    冻结激波后状态 + 颗粒状态平移 + 初始化 λ_i, λ_r = 0
    """
    if T1 is None:
        gas = model.gas
        Y1 = np.zeros(model.ns)
        for name, val in Y1_dict.items():
            if name in model.species_index:
                Y1[model.species_index[name]] = val
        s = Y1.sum()
        if s > 0.0:
            Y1 /= s
        W = gas.molecular_weights
        inv_MW_mix = np.sum(Y1 / W)
        MW_mix = 1.0 / inv_MW_mix
        R_univ = ct.gas_constant
        R_g = R_univ / MW_mix
        T1 = p1 / (rho1 * R_g)

    rho2, p2, u2 = compute_post_shock_gas_state(model, rho1, p1, u1,
                                                T1=T1, Y1_dict=Y1_dict)

    if verbose:
        gas = model.gas
        Y1 = np.zeros(model.ns)
        for name, val in Y1_dict.items():
            if name in model.species_index:
                Y1[model.species_index[name]] = val
        s = Y1.sum()
        if s > 0.0:
            Y1 /= s
        W = gas.molecular_weights
        inv_MW_mix = np.sum(Y1 / W)
        MW_mix = 1.0 / inv_MW_mix
        R_univ = ct.gas_constant
        R_g = R_univ / MW_mix
        T2 = p2 / (rho2 * R_g)

        # 确保温度在合理范围内
        T2 = max(100.0, min(T2, 5000.0))

        a1 = np.sqrt(model.gamma if hasattr(model, 'gamma') and model.gamma else 1.4 * R_g * T1)
        M1 = u1 / a1
        print(f"  激波诊断: M1={M1:.3f}, T1={T1:.1f}K -> T2={T2:.1f}K, "
              f"p2/p1={p2/p1:.2f}, rho2/rho1={rho2/rho1:.2f}")

    N_p2 = N_p1
    m_p2 = m_p1
    u_p2 = u_p1
    T_p2 = T_p1
    Y2_dict = dict(Y1_dict)

    y0 = make_initial_state(model, rho2, p2, u2,
                            N_p2, m_p2, u_p2, T_p2,
                            Y2_dict)
    return y0


class DFDModel:
    def __init__(
        self,
        mech="h2o2.yaml",
        gamma=1.3,  # 固定比热比
        # ====== 壁面摩擦 / 热损失参数 ======
        lambda_w=0.0,        # [1/m] 壁面摩擦/换热系数，0 则关闭
        T0_wall=300.0,       # [K] 壁面参考温度
        u_CJ_for_wall=None,  # [m/s] 壁面项使用的波速（需在射击得到后设置）
        # ====== 气相 H2/air 两步反应进度模型参数（基准） ======
        Q_gas=None,       # [J/kg_gas] 若为 None，则由氢气热值和当量比自动计算
        q_H2_LHV=1.2e8,   # [J/kg_H2] 氢气低热值，用来生成 Q_gas(φ)
        tau_i0=1.0e-6,    # [s] 诱导期参考时间尺度（Arrhenius 后备）
        Ea_i=50e3,        # [J/mol] 诱导期有效活化能（Arrhenius 后备）
        tau_r0=1e-6,      # [s] 放热期参考时间尺度（Arrhenius 后备）
        Ea_r=80e3,        # [J/mol] 放热期有效活化能（Arrhenius 后备）
        # ====== NEW: Zaev & Kirillov IPM 选项 / 参数 ======
        use_zaev_induction=False,    # 是否启用 Zaev 型 t_ind 查表模型
        use_zaev_heat_release=True,  # 是否启用 H2/air Zaev t_hr 经验式
        # 诱导时间表格 (t_ind) 相关参数（表本身需你用详细机理离线生成）
        T_ind_min=900.0,    # Zaev 建议：T < 900K 视为无诱导进展
        T_ind_max=2500.0,   # T > 2500K 用高温近似 t_ind = A_ind / (α P)
        A_ind=1.1085e10,    # [Pa·s] 或相应单位常数（需要和 P 单位自洽）
        alpha_ind=1.0,      # 无量纲比例系数
        T_ind_grid=None,    # 1D 数组 [K]，升序
        P_ind_grid=None,    # 1D 数组 [Pa]，升序
        t_ind_table=None,   # 2D 数组 [s]，shape=(len(T_grid), len(P_grid))
        # 诱导 Arrhenius 后备时的压力指数 τ_i ∝ (p_ref/p)^n_i
        n_i_pressure=0.0,
        p_ref_gas=ct.one_atm,
        # 放热期特征时间 Zaev H2/air 经验式参数
        hr_model="zaev_h2_air",
        hr_prefactor=1.0e-5,          # 公式前面的 10^-5 [s]
        hr_T_ref=1100.0,              # [K]
        hr_T_exponent_const=0.64,     # T 指数中的常数 0.64
        hr_T_exponent_P_coeff=0.055,  # T 指数中的 P 系数 0.055
        hr_P_exponent=1.5,            # P^-1.5
        hr_ER_exponent=0.6,           # ER^-0.6
        T_hr_valid_min=1100.0,
        T_hr_valid_max=2100.0,
        P_hr_valid_min_atm=1.0,
        P_hr_valid_max_atm=50.0,
        # ====== 颗粒 / 表面反应参数 ======
        rho_p=2700.0,     # [kg/m^3]
        MW_p=27.0,        # [kg/kmol]
        nu_O2=3,
        nu_p=2,
        K_p=4e6,
        k0=1200,          # [1/s]
        Ea=71.1e3,        # [J/mol] 这里用的是气相 R_univ
        mu0=1.8e-5,
        Tc0=300.0,
        omega_mu=0.7,
        c_p_solid=888.89,  # 视作 Al 的 cp 默认值
        c_Al2O3=None,      # 若为 None，则默认与 c_p_solid 相同
        q_surf=3e7,       # [J/kg_gas_condensed_to_solid]
        d_p0=None,
        T_ignition=None,
        # 固相内部两种组分的性质
        MW_Al=27.0,
        MW_Al2O3=102.0,
        nu_Al=4,
        nu_Al2O3=2,
        rho_Al=2700.0,
        rho_Al2O3=4000.0,
        # 初始固相内部质量分数
        Y_Al0=1.0,
        Y_Al2O30=0.0,
    ):
        if gamma is None:
            gamma = 1.3
        self.gamma = gamma
        self.lambda_w = lambda_w
        self.T0_wall = T0_wall
        self.u_CJ_for_wall = u_CJ_for_wall

        # 两步进度模型参数（基准）
        # 气相总放热 Q_gas：若用户未显式给出，则在
        # compute_upstream_from_user_params() 中根据氢气热值和当量比自动计算
        self.q_H2_LHV = q_H2_LHV
        self._Q_gas_user_fixed = (Q_gas is not None)
        self.Q_gas = Q_gas if Q_gas is not None else 0.0

        self.tau_i0 = tau_i0
        self.Ea_i = Ea_i
        self.tau_r0 = tau_r0
        self.Ea_r = Ea_r
        self.T_ref_gas = 300.0  # 参考温度

        # ==== NEW: Zaev & Kirillov IPM 相关开关与参数 ====
        self.use_zaev_induction = use_zaev_induction
        self.use_zaev_heat_release = use_zaev_heat_release

        self.T_ind_min = T_ind_min
        self.T_ind_max = T_ind_max
        self.A_ind = A_ind
        self.alpha_ind = alpha_ind
        self.T_ind_grid = T_ind_grid
        self.P_ind_grid = P_ind_grid
        self.t_ind_table = t_ind_table
        self.n_i_pressure = n_i_pressure
        self.p_ref_gas = p_ref_gas

        self.hr_model = hr_model
        self.hr_prefactor = hr_prefactor
        self.hr_T_ref = hr_T_ref
        self.hr_T_exponent_const = hr_T_exponent_const
        self.hr_T_exponent_P_coeff = hr_T_exponent_P_coeff
        self.hr_P_exponent = hr_P_exponent
        self.hr_ER_exponent = hr_ER_exponent
        self.T_hr_valid_min = T_hr_valid_min
        self.T_hr_valid_max = T_hr_valid_max
        self.P_hr_valid_min_atm = P_hr_valid_min_atm
        self.P_hr_valid_max_atm = P_hr_valid_max_atm

        # 颗粒 / 表面反应参数
        self.rho_p = rho_p
        self.MW_p = MW_p
        self.nu_O2 = nu_O2
        self.nu_p = nu_p
        self.K_p = K_p
        self.k0 = k0
        self.Ea = Ea
        self.mu0 = mu0
        self.Tc0 = Tc0
        self.omega_mu = omega_mu
        # 旧的 c_p_solid 保留，但真正用的是 c_Al / c_Al2O3
        self.c_p_solid = c_p_solid
        self.c_Al = c_p_solid
        self.c_Al2O3 = c_Al2O3 if (c_Al2O3 is not None) else c_p_solid

        self.q = q_surf
        self.d_p0 = d_p0
        self.T_ignition = T_ignition

        self.MW_Al = MW_Al
        self.MW_Al2O3 = MW_Al2O3
        self.nu_Al = nu_Al
        self.nu_Al2O3 = nu_Al2O3
        self.rho_Al = rho_Al
        self.rho_Al2O3 = rho_Al2O3
        self.Y_Al0 = Y_Al0
        self.Y_Al2O30 = Y_Al2O30

        # Cantera 对象：只拿物性（分子量等），不再用基元反应
        self.gas = ct.Solution(mech)
        self.ns = self.gas.n_species
        self.species_names = self.gas.species_names
        self.species_index = {s: i for i, s in enumerate(self.species_names)}

        if "O2" not in self.species_index:
            raise RuntimeError("机理文件中不包含物种 'O2'")
        self.i_O2 = self.species_index["O2"]
        self.i_H2 = self.species_index.get("H2", None)
        self.i_H2O = self.species_index.get("H2O", None)
        self.i_N2 = self.species_index.get("N2", None)

        # 记录上游 H2/O2/N2 质量分数，用于进度模型的计量关系
        self.Y_H2_0 = None
        self.Y_O2_0 = None
        self.Y_H2O_0 = 0.0
        self.Y_N2_0 = None

        # 上游等效比（由 compute_upstream_from_user_params 设置）
        self.phi_H2 = None

        # 冻结生成焓（这里保留，但不再用来驱动反应放热）
        T_ref = 298.15
        p_ref = ct.one_atm
        self.gas.TP = T_ref, p_ref
        h0_molar = self.gas.standard_enthalpies_RT * ct.gas_constant * T_ref
        W = self.gas.molecular_weights
        self.h0_mass = h0_molar / W  # 目前未直接使用

    # ------------------------------------------------------------------
    # Zaev & Kirillov: 诱导期特征时间 t_ind(T,p)
    # ------------------------------------------------------------------
    def t_ind(self, T, p):
        """
        返回给定局部温度 T [K]、压力 p [Pa] 下的诱导时间 t_ind [s]。

        优先：
        1) 若 use_zaev_induction=True 且提供了 t_ind_table，则用 Zaev 的查表+Arrhenius 插值；
        2) 否则退回原来的 Arrhenius τ_i0/Ea_i（可选简单压力指数）。
        """
        R_univ = ct.gas_constant

        # Zaev 查表模型
        if (self.use_zaev_induction and
                (self.T_ind_grid is not None) and
                (self.P_ind_grid is not None) and
                (self.t_ind_table is not None)):
            # T < T_ind_min: 视作 t_ind^{-1}=0
            if T < self.T_ind_min:
                return 1e9  # 数值上给一个极大时间，dλ_i/dt≈0

            # T > T_ind_max: 用高温近似 t_ind = A_ind / (α·P)
            if T > self.T_ind_max:
                return self.A_ind / (self.alpha_ind * (p + 1e-30))

            T_grid = np.asarray(self.T_ind_grid)
            P_grid = np.asarray(self.P_ind_grid)
            table = np.asarray(self.t_ind_table)

            # clip 到表格范围内
            T_star = float(np.clip(T, T_grid[0], T_grid[-1]))
            P_star = float(np.clip(p, P_grid[0], P_grid[-1]))

            # 找到 T1 < T* < T2
            i_T_hi = int(np.searchsorted(T_grid, T_star))
            if i_T_hi == 0:
                i_T_lo, i_T_hi = 0, 1
            elif i_T_hi >= len(T_grid):
                i_T_hi = len(T_grid) - 1
                i_T_lo = i_T_hi - 1
            else:
                i_T_lo = i_T_hi - 1
            T1 = float(T_grid[i_T_lo])
            T2 = float(T_grid[i_T_hi])

            # 找到 P1 < P* < P2
            i_P_hi = int(np.searchsorted(P_grid, P_star))
            if i_P_hi == 0:
                i_P_lo, i_P_hi = 0, 1
            elif i_P_hi >= len(P_grid):
                i_P_hi = len(P_grid) - 1
                i_P_lo = i_P_hi - 1
            else:
                i_P_lo = i_P_hi - 1
            P1 = float(P_grid[i_P_lo])
            P2 = float(P_grid[i_P_hi])

            t11 = float(table[i_T_lo, i_P_lo])
            t12 = float(table[i_T_lo, i_P_hi])
            t21 = float(table[i_T_hi, i_P_lo])
            t22 = float(table[i_T_hi, i_P_hi])

            # Zaev 文中的 Arrhenius-like 双线性插值
            tau = (1.0 / T_star - 1.0 / T1) / ((1.0 / T2 - 1.0 / T1) + 1e-30)
            pi = (np.log(P_star) - np.log(P1)) / ((np.log(P2) - np.log(P1)) + 1e-30)

            ln_t = (
                np.log(t11) * (1.0 - tau) * (1.0 - pi) +
                np.log(t21) * tau * (1.0 - pi) +
                np.log(t12) * (1.0 - tau) * pi +
                np.log(t22) * tau * pi
            )
            return max(float(np.exp(ln_t)), 1e-20)

        # Arrhenius 后备：τ_i(T, p) = τ_i0 exp(Ea_i/R (1/T - 1/T_ref)) (p_ref/p)^n_i
        T_ref = self.T_ref_gas
        arg = self.Ea_i / (R_univ + 1e-30) * (1.0 / (T + 1e-30) - 1.0 / T_ref)
        arg = float(np.clip(arg, -100.0, 100.0))
        tau = self.tau_i0 * np.exp(arg)

        if self.n_i_pressure != 0.0:
            tau *= (self.p_ref_gas / (p + 1e-30)) ** self.n_i_pressure

        return max(float(tau), 1e-20)

    # ------------------------------------------------------------------
    # Zaev & Kirillov: 放热期特征时间 t_hr(T,p,phi)
    # ------------------------------------------------------------------
    def t_hr(self, T, p):
        """
        返回给定局部温度 T [K]、压力 p [Pa] 下的放热特征时间 t_hr [s]。

        默认使用 Zaev & Kirillov 给出的 H2/air 经验式：
          t_hr = 1e-5 * (T/1100)^{0.64 - 0.055 P_atm} * P_atm^{-1.5} * ER^{-0.6}

        若 use_zaev_heat_release=False 或 hr_model != 'zaev_h2_air'，
        则退回 Arrhenius τ_r0/Ea_r。
        """
        R_univ = ct.gas_constant

        if self.use_zaev_heat_release and self.hr_model == "zaev_h2_air":
            # p -> atm
            P_atm = float(p / (ct.one_atm + 1e-30))
            # 限制在经验式有效区间
            P_atm_clamped = float(np.clip(P_atm,
                                          self.P_hr_valid_min_atm,
                                          self.P_hr_valid_max_atm))
            T_clamped = float(np.clip(T,
                                      self.T_hr_valid_min,
                                      self.T_hr_valid_max))

            ER = self.phi_H2 if (self.phi_H2 is not None) else 1.0
            ER = max(float(ER), 1e-6)

            exp_T = self.hr_T_exponent_const - self.hr_T_exponent_P_coeff * P_atm_clamped

            t_hr_val = (
                self.hr_prefactor *
                (T_clamped / self.hr_T_ref) ** exp_T *
                (P_atm_clamped ** (-self.hr_P_exponent)) *
                (ER ** (-self.hr_ER_exponent))
            )
            return max(float(t_hr_val), 1e-20)

        # Arrhenius 后备
        T_ref = self.T_ref_gas
        arg = self.Ea_r / (R_univ + 1e-30) * (1.0 / (T + 1e-30) - 1.0 / T_ref)
        arg = float(np.clip(arg, -100.0, 100.0))
        tau = self.tau_r0 * np.exp(arg)
        return max(float(tau), 1e-20)

    # ------------------------------------------------------------------
    # 从状态 y 计算所有中间量
    # ------------------------------------------------------------------
    def _aux_from_state(self, y):
        gas = self.gas
        ns = self.ns

        rho_c = y[0]
        p = y[1]
        u_c = y[2]
        N_p = y[3]
        m_p = y[4]
        u_p = y[5]
        h_p = y[6]      # 固体“焓变量” h_p = c_eff * T_p
        F = y[7:7 + ns]
        Y_Al = y[7 + ns]
        Y_Al2O3 = y[7 + ns + 1]
        lam_i = y[7 + ns + 2]
        lam_r = y[7 + ns + 3]

        if abs(u_c) < 1e-20:
            u_c = np.sign(u_c) * 1e-20 if u_c != 0.0 else 1e-20

        mass_flux = rho_c * u_c
        Y = F / (mass_flux + 1e-30)

        W = gas.molecular_weights
        inv_MW_mix = np.sum(Y / W)
        MW_mix = 1.0 / (inv_MW_mix + 1e-30)
        R_univ = ct.gas_constant
        R_g = R_univ / MW_mix

        T_c = p / (rho_c * R_g + 1e-30)

        # 仅为保持接口统一，这里设置 TPY，但已不再用基元反应
        gas.TPY = T_c, p, Y

        gamma = self.gamma
        C_p_c = gamma / (gamma - 1.0) * R_g
        C_v_c = R_g / (gamma - 1.0)

        # ---------- 颗粒几何/传热/拖曳 ----------
        den_rho_eff = 0.0
        den_rho_eff += Y_Al / self.rho_Al
        den_rho_eff += Y_Al2O3 / self.rho_Al2O3
        if den_rho_eff <= 0.0:
            rho_p_eff = self.rho_p
        else:
            rho_p_eff = 1.0 / den_rho_eff

        if m_p > 0.0:
            d_p = (6.0 * m_p / (np.pi * rho_p_eff)) ** (1.0 / 3.0)
        else:
            d_p = 0.0

        # ---- 固相比热：由当前固相组成后算 c_eff(Y_Al, Y_Al2O3) ----
        Y_solid_sum = Y_Al + Y_Al2O3
        if Y_solid_sum > 1e-12:
            Y_Al_n = Y_Al / Y_solid_sum
            Y_Al2O3_n = Y_Al2O3 / Y_solid_sum
        else:
            Y_Al_n = 1.0
            Y_Al2O3_n = 0.0

        c_solid_eff = Y_Al_n * self.c_Al + Y_Al2O3_n * self.c_Al2O3

        # 从 h_p = c_eff * T_p 反算颗粒温度 T_p
        if c_solid_eff > 0.0:
            T_p = h_p / (c_solid_eff + 1e-30)
        else:
            T_p = 300.0  # 防御性默认值
            c_solid_eff = self.c_Al

        mu = self.mu0 * (T_c / self.Tc0) ** self.omega_mu
        Pr = 4.0 * gamma / (9.0 * gamma - 5.0)
        lambda_c = mu * C_p_c / (Pr + 1e-30)
        h_sens = C_p_c * T_c   # = γ/(γ-1) * p/ρ_c

        delta_u = u_c - u_p
        abs_du = abs(delta_u) + 1e-30
        Re_p = rho_c * abs_du * d_p / (mu + 1e-30)
        Ma_p = abs_du / np.sqrt(gamma * R_g * T_c + 1e-30)

        C_d = (1.0 + np.exp(-0.43 / (Ma_p ** 4.67))) * (
            0.38 + 24.0 / (Re_p + 1e-30) + 4.0 / np.sqrt(Re_p + 1e-30)
        )

        Nu_p = (
            2.0 * np.exp(-Ma_p) / (1.0 + 17.0 * Ma_p / (Re_p + 1e-30))
            + 0.459 * (Re_p + 1e-30) ** 0.55 * Pr ** 0.33
            * (1.0 + 0.5 * np.exp(-17.0 * Ma_p / (Re_p + 1e-30))) / 1.5
        )

        i_O2 = self.i_O2
        W_O2 = W[i_O2]
        C_O2 = rho_c * Y[i_O2] / (W_O2 + 1e-30)  # [kmol/m^3]

        C_tot = p / (R_univ * T_c + 1e-30)

        if self.d_p0 is None:
            d_p0 = d_p
        else:
            d_p0 = self.d_p0

        k_d = (
            (self.nu_O2 * W_O2) / (self.nu_p * self.MW_p)
            * (self.rho_p * d_p) / (2.0 * C_tot * self.K_p * d_p0 ** 2 + 1e-30)
            * (1.0 + 0.276 * np.sqrt(Re_p + 1e-30) * Pr ** (1.0 / 3.0))
        )

        # 表面反应 Arrhenius：用固相温度 T_p（这里的 Ea 按 mol 用 R_univ）
        k_s = self.k0 * np.exp(-self.Ea / (R_univ * (T_p + 1e-30)))

        if self.T_ignition is not None and T_p < self.T_ignition:
            M = 0.0
        else:
            M = N_p * np.pi * d_p ** 2 * (k_d * k_s / (k_d + k_s + 1e-30)) * C_O2 * Y_Al

        D = -N_p * (np.pi * d_p ** 2 / 4.0) * C_d * rho_c * abs_du * delta_u / 2.0
        H = N_p * np.pi * d_p * Nu_p * lambda_c * (T_c - T_p)

        # ========== 气相两步反应进度模型（H2/air，全局） ==========
        # 使用 Zaev/Sichel-IPM 风格的温度、压力依赖特征时间
        tau_i = self.t_ind(T_c, p)
        tau_r = self.t_hr(T_c, p)

        tau_i = max(tau_i, 1e-20)
        tau_r = max(tau_r, 1e-20)

        # Dλ/Dt
        dlam_i_dt = (1.0 - lam_i) / tau_i
        dlam_r_dt = lam_i * (1.0 - lam_r) / tau_r

        # 壁面摩擦与热损失
        u_CJ_eff = self.u_CJ_for_wall if (self.u_CJ_for_wall is not None) else u_c
        delta_u_wall = u_CJ_eff - u_c
        tau_w = self.lambda_w * rho_c * delta_u_wall * abs(delta_u_wall)
        gamma_over_gamma_minus_one = C_p_c / (R_g + 1e-30)
        q_w = self.lambda_w * rho_c * abs(delta_u_wall) * gamma_over_gamma_minus_one * R_g * (T_c - self.T0_wall)

        # 气相放热：q_gas > 0 表示放热
        q_gas = rho_c * self.Q_gas * dlam_r_dt  # [W/m^3]

        # ========== 气相物种源项：仅通过进度模型 & 铝反应 ==========
        Fdot_species = np.zeros_like(Y)  # [kg/(m^3·s)]

        # 1) 纯气相 H2/O2 -> H2O，全局只通过 λ_r 控制
        if (self.Y_H2_0 is not None and
                self.i_H2 is not None and
                self.i_H2O is not None):
            W_H2 = W[self.i_H2]
            # H2 质量分数随 λ_r 的定义：Y_H2 = Y_H2_0 (1 - λ_r)
            dY_H2_dt = -self.Y_H2_0 * dlam_r_dt
            omega_H2 = rho_c * dY_H2_dt

            # O2 按计量消耗：2 H2 + O2 -> 2 H2O
            factor = (W_O2 / (2.0 * W_H2)) * self.Y_H2_0
            dY_O2_dt_gas = -factor * dlam_r_dt
            omega_O2_gas = rho_c * dY_O2_dt_gas

            # 质量守恒要求：ω_H2O = - (ω_H2 + ω_O2_gas)
            omega_H2O = -(omega_H2 + omega_O2_gas)

            Fdot_species[self.i_H2] += omega_H2
            Fdot_species[i_O2] += omega_O2_gas
            Fdot_species[self.i_H2O] += omega_H2O

        # 2) 铝表面反应对 O2 的消耗：-M
        surf_mass = np.zeros_like(Fdot_species)
        surf_mass[i_O2] -= M
        Fdot_species += surf_mass

        # ---------- 反应焓源项：只用全局 q_gas ----------
        h_term = -q_gas  # 注意 rhs 里有 "- h_term"，因此这里取负号

        # 声速 / Ma
        a_c = np.sqrt(gamma * R_g * T_c + 1e-30)
        Ma = u_c / (a_c + 1e-30)

        aux = dict(
            rho_c=rho_c,
            p=p,
            u_c=u_c,
            N_p=N_p,
            m_p=m_p,
            u_p=u_p,
            T_p=T_p,
            Y=Y,
            W=W,
            R_g=R_g,
            T_c=T_c,
            C_p_c=C_p_c,
            C_v_c=C_v_c,
            gamma=gamma,
            h_sens=h_sens,
            M=M,
            D=D,
            H=H,
            tau_w=tau_w,
            Fdot_species=Fdot_species,
            h_term=h_term,
            q_w=q_w,
            Ma=Ma,
            d_p=d_p,
            rho_p_eff=rho_p_eff,
            Y_Al=Y_Al,
            Y_Al2O3=Y_Al2O3,
            lam_i=lam_i,
            lam_r=lam_r,
            dlam_i_dt=dlam_i_dt,
            dlam_r_dt=dlam_r_dt,
            q_gas=q_gas,
            h_p=h_p,
            c_solid_eff=c_solid_eff,
        )
        return aux

    # ------------------------------------------------------------------
    # 主 RHS
    # ------------------------------------------------------------------
    def rhs(self, x, y):
        aux = self._aux_from_state(y)

        rho_c = aux["rho_c"]
        p = aux["p"]
        u_c = aux["u_c"]
        N_p = aux["N_p"]
        m_p = aux["m_p"]
        u_p = aux["u_p"]
        T_p = aux["T_p"]
        M = aux["M"]
        D = aux["D"]
        H = aux["H"]
        Fdot_species = aux["Fdot_species"]
        h_term = aux["h_term"]
        Ma = aux["Ma"]
        Y_Al = aux["Y_Al"]
        Y_Al2O3 = aux["Y_Al2O3"]
        W = aux["W"]
        h_sens = aux["h_sens"]
        gamma = aux["gamma"]
        C_p_c = aux["C_p_c"]
        R_g = aux["R_g"]
        tau_w = aux["tau_w"]
        q_w = aux["q_w"]
        dlam_i_dt = aux["dlam_i_dt"]
        dlam_r_dt = aux["dlam_r_dt"]
        h_p = aux["h_p"]
        tau_w = aux["tau_w"]
        q_w = aux["q_w"]

        # du_c/dx 分子
        gamma_over_gamma_minus_one = C_p_c / (R_g + 1e-30)
        num = (
            + self.q * M
            + D * (u_p - u_c)
            - H
            - gamma_over_gamma_minus_one * u_c * D
            - h_term           # 注意 h_term = -q_gas，这里是 +q_gas
            - h_sens * M
            - gamma_over_gamma_minus_one * u_c * tau_w
            + tau_w * ((self.u_CJ_for_wall if self.u_CJ_for_wall is not None else 0.0) - u_c)
            - q_w
        )

        one_minus_Ma2 = 1.0 - Ma**2
        eps_Ma2 = 1.0e-4
        if abs(one_minus_Ma2) < eps_Ma2:
            one_minus_Ma2 = np.sign(one_minus_Ma2) * eps_Ma2

        denom = gamma_over_gamma_minus_one * p * one_minus_Ma2

        du_c_dx = num / (denom + 1e-30)

        # 气相质量守恒
        d_rho_c_dx = -(M + rho_c * du_c_dx) / (u_c + 1e-30)
        # 动量（含壁面切向力）
        d_p_dx = D - rho_c * u_c * du_c_dx + tau_w

        if N_p == 0.0 or m_p == 0.0 or u_p == 0.0:
            du_p_dx = 0.0
            d_N_p_dx = 0.0
            d_m_p_dx = 0.0
            d_h_p_dx = 0.0
            dY_Al_dx = 0.0
            dY_Al2O3_dx = 0.0
        else:
            du_p_dx = (M * (u_c - u_p) - D) / (m_p * N_p * u_p + 1e-30)
            d_N_p_dx = -N_p * du_p_dx / (u_p + 1e-30)
            d_m_p_dx = M / (N_p * u_p + 1e-30)

            # 固相能量方程：以 h_p = c_eff T_p 为自变量
            # 对应公式：
            # d(cT_p)/dx = [0.5 u_c^2 M - u_p u_c M + 0.5 u_p^2 M
            #              + D u_c + H - (cT_p) M + γ/(γ-1) p/ρ M] / (N_p m_p u_p)
            num_hp = (
                0.5 * u_c**2 * M
                - u_p * u_c * M
                + 0.5 * u_p**2 * M
                + D * u_c
                + H
                - h_p * M
                + h_sens * M
            )
            d_h_p_dx = num_hp / (N_p * m_p * u_p + 1e-30)

            i_O2 = self.i_O2
            MW_O2 = W[i_O2]

            coeff_Al = (self.nu_Al * self.MW_Al) / (self.nu_O2 * MW_O2)
            coeff_Al2O3 = (self.nu_Al2O3 * self.MW_Al2O3) / (self.nu_O2 * MW_O2)

            dY_Al_dx = (-coeff_Al * M - Y_Al * M) / (N_p * m_p * u_p + 1e-30)
            dY_Al2O3_dx = (coeff_Al2O3 * M - Y_Al2O3 * M) / (N_p * m_p * u_p + 1e-30)

        dF_dx = Fdot_species

        # 两步进度变量的空间导数：Dλ/Dt = u_c dλ/dx
        dlam_i_dx = dlam_i_dt / (u_c + 1e-30)
        dlam_r_dx = dlam_r_dt / (u_c + 1e-30)

        dydx = np.empty_like(y)
        dydx[0] = d_rho_c_dx
        dydx[1] = d_p_dx
        dydx[2] = du_c_dx
        dydx[3] = d_N_p_dx
        dydx[4] = d_m_p_dx
        dydx[5] = du_p_dx
        dydx[6] = d_h_p_dx

        ns = self.ns
        dydx[7:7 + ns] = dF_dx
        dydx[7 + ns] = dY_Al_dx
        dydx[7 + ns + 1] = dY_Al2O3_dx
        dydx[7 + ns + 2] = dlam_i_dx
        dydx[7 + ns + 3] = dlam_r_dx

        return dydx

    def compute_q_plus_minus(self, y):
        aux = self._aux_from_state(y)
        u_c = aux["u_c"]
        u_p = aux["u_p"]
        M = aux["M"]
        D = aux["D"]
        H = aux["H"]
        h_term = aux["h_term"]
        h_sens = aux["h_sens"]
        C_p_c = aux["C_p_c"]
        R_g = aux["R_g"]
        tau_w = aux["tau_w"]
        q_w = aux["q_w"]

        gamma_over_gamma_minus_one = C_p_c / (R_g + 1e-30)

        # 正项：固相放热 q*M 和 D(u_p - u_c) > 0 的部分
        q_plus = abs(self.q * M)
        D_term = D * (u_p - u_c)
        if D_term > 0:
            q_plus += D_term
        wall_term = tau_w * ((self.u_CJ_for_wall if self.u_CJ_for_wall is not None else 0.0) - u_c)
        if wall_term > 0:
            q_plus += wall_term

        # 负项：H, γ/(γ-1)u_c D, h_term, h_sens*M，以及 D(u_p - u_c)<0 的部分
        q_minus = (
            abs(H)
            + abs(gamma_over_gamma_minus_one * u_c * D)
            + abs(h_term)         # 这里 |h_term| = q_gas
            + abs(h_sens * M)
            + abs(gamma_over_gamma_minus_one * u_c * tau_w)
            + abs(q_w)
        )
        if D_term < 0:
            q_minus += abs(D_term)
        if wall_term < 0:
            q_minus += abs(wall_term)

        return q_plus, q_minus

    def sonic_residual(self, y, relative=False, q_plus_max=None, q_minus_max=None):
        aux = self._aux_from_state(y)
        u_c = aux["u_c"]
        u_p = aux["u_p"]
        M = aux["M"]
        D = aux["D"]
        H = aux["H"]
        h_term = aux["h_term"]
        h_sens = aux["h_sens"]
        C_p_c = aux["C_p_c"]
        R_g = aux["R_g"]
        tau_w = aux["tau_w"]
        q_w = aux["q_w"]

        gamma_over_gamma_minus_one = C_p_c / (R_g + 1e-30)
        num = (
            + self.q * M
            + D * (u_p - u_c)
            - H
            - gamma_over_gamma_minus_one * u_c * D
            - h_term       # = + q_gas
            - h_sens * M
            - gamma_over_gamma_minus_one * u_c * tau_w
            + tau_w * ((self.u_CJ_for_wall if self.u_CJ_for_wall is not None else 0.0) - u_c)
            - q_w
        )

        if relative:
            if q_plus_max is not None and q_minus_max is not None:
                q_max = max(q_plus_max, q_minus_max)
            else:
                q_plus, q_minus = self.compute_q_plus_minus(y)
                q_max = max(q_plus, q_minus)

            if q_max > 1e-30:
                return num / q_max
            else:
                return num
        else:
            return num

    def mach2_minus_target(self, y, target_Ma2=1.0):
        aux = self._aux_from_state(y)
        Ma = aux["Ma"]
        return Ma**2 - target_Ma2

    def mach2_minus_one(self, y):
        return self.mach2_minus_target(y, target_Ma2=1.0)


# ----------------------------------------------------------------------
# 诊断激波关系
# ----------------------------------------------------------------------
def diagnose_shock_calculation(model, rho1, p1, u1, T1, Y1_dict):
    gas = model.gas

    Y1 = np.zeros(model.ns)
    for name, val in Y1_dict.items():
        if name in model.species_index:
            Y1[model.species_index[name]] = val
    s = Y1.sum()
    if s > 0.0:
        Y1 /= s

    W = gas.molecular_weights
    inv_MW_mix = np.sum(Y1 / W)
    MW_mix = 1.0 / inv_MW_mix
    R_univ = ct.gas_constant
    R_g = R_univ / MW_mix

    gas.TPY = T1, p1, Y1
    gamma1 = gas.cp_mass / (gas.cv_mass + 1e-30)
    a1 = np.sqrt(gamma1 * R_g * T1)
    M1 = u1 / a1

    rho2, p2, u2 = compute_post_shock_gas_state(model, rho1, p1, u1,
                                                T1=T1, Y1_dict=Y1_dict)
    T2 = p2 / (rho2 * R_g)

    # 确保温度在合理范围内，避免 Cantera 报错
    T2 = max(100.0, min(T2, 5000.0))

    try:
        gas.TPY = T2, p2, Y1
        gamma2 = gas.cp_mass / (gas.cv_mass + 1e-30)
        a2 = np.sqrt(gamma2 * R_g * T2)
        M2 = u2 / a2

        h1 = gas.enthalpy_mass
        gas.TPY = T2, p2, Y1
        h2 = gas.enthalpy_mass
    except Exception as e:
        import warnings
        warnings.warn(
            f"diagnose_shock_calculation: 在 T2={T2:.1f}K, p2={p2:.2e}Pa 时设置 Cantera 状态失败: {e}。"
            f"使用固定 gamma 估算。"
        )
        # 使用固定 gamma 作为后备
        gamma2 = gamma1
        a2 = np.sqrt(gamma2 * R_g * T2)
        M2 = u2 / a2
        h1 = 0.0  # 无法计算，设为0
        h2 = 0.0
    energy_lhs = h2 - h1
    energy_rhs = 0.5 * (u1**2 - u2**2)
    energy_error = abs(energy_lhs - energy_rhs) / (abs(energy_rhs) + 1e-30)

    return {
        'M1': M1,
        'M2': M2,
        'T1': T1,
        'T2': T2,
        'p2_p1': p2 / p1,
        'rho2_rho1': rho2 / rho1,
        'gamma1': gamma1,
        'gamma2': gamma2,
        'energy_error': energy_error,
        'a1': a1,
        'a2': a2,
    }


# ----------------------------------------------------------------------
# 计算 CJ 速度（可选，仅检验）
# ----------------------------------------------------------------------
def compute_CJ_velocity_cantera(model, Y1_dict, p1=1.0e5, T1=300.0):
    gas = model.gas

    Y1 = np.zeros(model.ns)
    for name, val in Y1_dict.items():
        if name in model.species_index:
            Y1[model.species_index[name]] = val
    s = Y1.sum()
    if s > 0.0:
        Y1 /= s
    else:
        return None

    gas.TPY = T1, p1, Y1

    try:
        u_CJ = gas.cjspeed()
        if u_CJ > 0:
            return u_CJ
    except (AttributeError, TypeError):
        pass
    except Exception as e:
        print(f"  方法1 (cjspeed) 失败: {e}")

    try:
        from cantera import Reactor  # noqa
    except Exception:
        pass

    try:
        cp = gas.cp_mass
        cv = gas.cv_mass
        gamma = cp / (cv + 1e-30)
        W = gas.molecular_weights
        inv_MW_mix = np.sum(Y1 / W)
        MW_mix = 1.0 / inv_MW_mix
        R_univ = ct.gas_constant
        R_g = R_univ / MW_mix
        a1 = np.sqrt(gamma * R_g * T1)
        print(f"  警告：无法使用 Cantera 直接计算 CJ 速度")
        print(f"  波前声速: {a1:.2f} m/s, gamma: {gamma:.3f}")
        print(f"  建议参考值：H2/air (phi=1.0) 约 1970 m/s")
        return None
    except Exception as e:
        print(f"  方法3 (理论估算) 失败: {e}")
        return None


# ----------------------------------------------------------------------
# 由"粒径 + 固相当量比 + 气相当量比 + 氧含量"自动生成上游条件
# ----------------------------------------------------------------------
def compute_upstream_from_user_params(
    model,
    d_p0,
    phi_Al,
    phi_H2,
    X_O2_ox,
    p1=1.0e5,
    T1=300.0,
    rho_solid=None,
):
    gas = model.gas

    idx_H2 = model.species_index["H2"]
    idx_O2 = model.species_index["O2"]
    idx_N2 = model.species_index["N2"]

    W = gas.molecular_weights
    MW_H2 = W[idx_H2]
    MW_O2 = W[idx_O2]
    MW_N2 = W[idx_N2]

    X_O2 = X_O2_ox
    X_N2 = 1.0 - X_O2
    n_O2 = X_O2
    n_N2 = X_N2

    n_H2_st = 2.0 * n_O2
    n_H2 = phi_H2 * n_H2_st

    m_H2 = MW_H2 * n_H2
    m_O2 = MW_O2 * n_O2
    m_N2 = MW_N2 * n_N2
    m_tot = m_H2 + m_O2 + m_N2

    Y_H2 = m_H2 / m_tot
    Y_O2 = m_O2 / m_tot
    Y_N2 = m_N2 / m_tot

    Y1_dict = {"H2": Y_H2, "O2": Y_O2, "N2": Y_N2}

    inv_MW_mix = Y_H2 / MW_H2 + Y_O2 / MW_O2 + Y_N2 / MW_N2
    MW_mix = 1.0 / inv_MW_mix

    R_univ = ct.gas_constant
    rho1 = p1 * MW_mix / (R_univ * T1)

    if rho_solid is None:
        rho_solid = model.rho_Al

    m_p1 = rho_solid * np.pi * d_p0**3 / 6.0

    r_st = (model.nu_Al * model.MW_Al) / (model.nu_O2 * MW_O2)
    m_O2_per_vol = rho1 * Y_O2
    N_p1 = phi_Al * r_st * m_O2_per_vol / m_p1

    T_p1 = T1

    # 把上游 H2/O2/N2 记录到 model，供进度模型使用
    model.Y_H2_0 = Y_H2
    model.Y_O2_0 = Y_O2
    model.Y_H2O_0 = 0.0
    model.Y_N2_0 = Y_N2

    # NEW: 把等效比存入 model，用于 Zaev t_hr 相关式中的 ER
    model.phi_H2 = phi_H2

    # NEW: 若 Q_gas 未被用户手动锁定，则用氢气热值 + 上游 H2 质量分数生成
    if not getattr(model, "_Q_gas_user_fixed", False):
        if getattr(model, "q_H2_LHV", None) is not None:
            model.Q_gas = model.q_H2_LHV * Y_H2

    return rho1, T_p1, m_p1, N_p1, Y1_dict


# ----------------------------------------------------------------------
# 积分到准声点 Ma^2 = target_Ma2
# ----------------------------------------------------------------------
def integrate_to_sonic(model, y0, x_start=0.0, x_end=0.05,
                       target_Ma2=TARGET_MA2,
                       atol=1e-8, rtol=1e-6, max_step=1e-4):
    def sonic_event(x, y):
        return model.mach2_minus_target(y, target_Ma2=target_Ma2)
    sonic_event.terminal = True
    sonic_event.direction = 0.0

    sol = solve_ivp(
        fun=model.rhs,
        t_span=(x_start, x_end),
        y0=y0,
        method="BDF",
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        events=sonic_event,
    )

    if len(sol.t_events[0]) == 0:
        reached = False
        x_sonic = sol.t[-1]
        y_sonic = sol.y[:, -1]
    else:
        reached = True
        x_sonic = sol.t_events[0][-1]
        y_sonic = sol.y_events[0][-1]

    q_plus_max = 0.0
    q_minus_max = 0.0
    for i in range(sol.y.shape[1]):
        q_plus, q_minus = model.compute_q_plus_minus(sol.y[:, i])
        q_plus_max = max(q_plus_max, q_plus)
        q_minus_max = max(q_minus_max, q_minus)

    return sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max


# ----------------------------------------------------------------------
# 单根射击
# ----------------------------------------------------------------------
def shoot_for_CJ_speed(model,
                       rho1, p1,
                       N_p1, m_p1, u_p1, T_p1,
                       Y1_dict,
                       u1_low, u1_high,
                       x_end=0.05,
                       atol=1e-8, rtol=1e-6, max_step=1e-4,
                       verbose=True,
                       use_relative_residual=False):

    def residual(u1):
        # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
        model.u_CJ_for_wall = u1
        u_p1_local = u1

        y0 = make_post_shock_initial_state(
            model, rho1, p1, u1,
            N_p1, m_p1, u_p1_local, T_p1,
            Y1_dict
        )

        sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max = integrate_to_sonic(
            model, y0, x_start=0.0, x_end=x_end,
            target_Ma2=TARGET_MA2,
            atol=atol, rtol=rtol, max_step=max_step
        )

        if not sol.success:
            raise RuntimeError(
                f"residual: u1={u1:.12f} 积分失败: {sol.message}"
            )
        if not reached:
            raise RuntimeError(
                f"residual: u1={u1:.12f} 成功积分到 x={sol.t[-1]:.4e}，"
                f"但 Ma^2 始终未到 {TARGET_MA2:g}"
            )

        num_abs = model.sonic_residual(y_sonic, relative=False)
        num_rel = model.sonic_residual(y_sonic, relative=True,
                                       q_plus_max=q_plus_max, q_minus_max=q_minus_max)
        if verbose:
            print(f"[single] u1 = {u1:.6g}, x_s = {x_sonic:.4e}, "
                  f"num_abs = {num_abs:.4e}, num_rel = {num_rel:.4e}")
        return num_rel if use_relative_residual else num_abs

    u1_CJ = brentq(residual, u1_low, u1_high, xtol=1e-3, rtol=1e-4, maxiter=30)

    # 设置最终波速为 u_CJ_for_wall（用于壁面项计算）
    model.u_CJ_for_wall = u1_CJ
    u_p1_CJ = u1_CJ
    y0_CJ = make_post_shock_initial_state(
        model, rho1, p1, u1_CJ,
        N_p1, m_p1, u_p1_CJ, T_p1,
        Y1_dict
    )
    sol_CJ, x_sonic_CJ, y_sonic_CJ, reached_CJ, _, _ = integrate_to_sonic(
        model, y0_CJ, x_start=0.0, x_end=x_end,
        target_Ma2=TARGET_MA2,
        atol=atol, rtol=rtol, max_step=max_step
    )
    if not sol_CJ.success:
        raise RuntimeError(
            f"CJ u1={u1_CJ:.12f} 积分失败: {sol_CJ.message}"
        )
    if not reached_CJ:
        raise RuntimeError(
            f"CJ u1={u1_CJ:.12f} 下未检测到 Ma^2 = {TARGET_MA2:g}"
        )

    return u1_CJ, sol_CJ, x_sonic_CJ, y_sonic_CJ


# ----------------------------------------------------------------------
# 扫描找多解
# ----------------------------------------------------------------------
def scan_for_CJ_solutions(model,
                          rho1, p1,
                          N_p1, m_p1, u_p1, T_p1,
                          Y1_dict,
                          u1_min, u1_max,
                          n_scan=40,
                          x_end=0.05,
                          atol=1e-8, rtol=1e-6, max_step=1e-4,
                          verbose=True,
                          use_relative_residual=False):

    u1_samples = np.linspace(u1_min, u1_max, n_scan)
    resid_samples = np.full(n_scan, np.nan)

    roots = []
    solutions = []

    for k, u1 in enumerate(u1_samples):
        try:
            # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
            model.u_CJ_for_wall = u1
            u_p1_local = u1
            y0 = make_post_shock_initial_state(
                model, rho1, p1, u1,
                N_p1, m_p1, u_p1_local, T_p1,
                Y1_dict
            )
            sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max = integrate_to_sonic(
                model, y0, x_start=0.0, x_end=x_end,
                target_Ma2=TARGET_MA2,
                atol=atol, rtol=rtol, max_step=max_step
            )

            if not sol.success:
                if verbose:
                    print(f"[scan] u1={u1:.12f}: 积分失败: {sol.message}")
                continue

            Ma_max = -1.0
            x_at_max = sol.t[0]
            d_p_at_max = np.nan
            for i in range(sol.y.shape[1]):
                aux_i = model._aux_from_state(sol.y[:, i])
                Ma_i = aux_i["Ma"]
                if Ma_i > Ma_max:
                    Ma_max = Ma_i
                    x_at_max = sol.t[i]
                    d_p_at_max = aux_i["d_p"]

            aux_end = model._aux_from_state(sol.y[:, -1])
            Ma_end = aux_end["Ma"]
            d_p_end = aux_end["d_p"]
            T_c_end = aux_end["T_c"]
            T_p_end = aux_end["T_p"]
            delta_T_end = T_c_end - T_p_end
            u_c_end = aux_end["u_c"]
            u_p_end = aux_end["u_p"]
            delta_u_end = u_c_end - u_p_end

            if not reached:
                if verbose:
                    print(
                        f"[scan] u1={u1:.12f}: 成功积分到 x={sol.t[-1]:.6e}，"
                        f"但 Ma^2 始终未达到 {TARGET_MA2:g}；"
                        f"Ma_max = {Ma_max:.12f} at x = {x_at_max:.6e}, "
                        f"d_p = {d_p_at_max:.6e} m; "
                        f"Ma_end = {Ma_end:.12f}, d_p_end = {d_p_end:.6e} m; "
                        f"Tc-Tp = {delta_T_end:.2f} K; uc-up = {delta_u_end:.2f} m/s"
                    )
                continue

            num_abs = model.sonic_residual(y_sonic, relative=False)
            num_rel = model.sonic_residual(y_sonic, relative=True,
                                           q_plus_max=q_plus_max, q_minus_max=q_minus_max)

            aux_sonic = model._aux_from_state(y_sonic)
            T_c_sonic = aux_sonic["T_c"]
            T_p_sonic = aux_sonic["T_p"]
            delta_T_sonic = T_c_sonic - T_p_sonic
            u_c_sonic = aux_sonic["u_c"]
            u_p_sonic = aux_sonic["u_p"]
            delta_u_sonic = u_c_sonic - u_p_sonic

            resid_samples[k] = num_rel if use_relative_residual else num_abs
            if verbose:
                print(
                    f"[scan] u1={u1:.12f}: 在 x={x_sonic:.6e} 处达到 Ma^2≈{TARGET_MA2:g}，"
                    f"num_abs = {num_abs:.6e}, num_rel = {num_rel:.6e}；"
                    f"Ma_max = {Ma_max:.12f} at x = {x_at_max:.6e}, "
                    f"d_p = {d_p_at_max:.6e} m; "
                    f"Ma_end = {Ma_end:.44f}, d_p_end = {d_p_end:.6e} m; "
                    f"Tc-Tp = {delta_T_sonic:.2f} K; uc-up = {delta_u_sonic:.2f} m/s"
                )
        except Exception as e:
            if verbose:
                print(f"[scan] u1={u1:.12f}: 出错 {e}")
            continue

    for k in range(n_scan - 1):
        r1 = resid_samples[k]
        r2 = resid_samples[k + 1]
        if not (np.isfinite(r1) and np.isfinite(r2)):
            continue
        if r1 * r2 > 0.0:
            continue

        u1_left = u1_samples[k]
        u1_right = u1_samples[k + 1]

        if verbose:
            print(f"[refine] 在区间 [{u1_left:.12f}, {u1_right:.12f}] 内做 brentq")

        def residual_local(u1_val):
            # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
            model.u_CJ_for_wall = u1_val
            u_p1_local = u1_val
            y0 = make_post_shock_initial_state(
                model, rho1, p1, u1_val,
                N_p1, m_p1, u_p1_local, T_p1,
                Y1_dict
            )
            sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max = integrate_to_sonic(
                model, y0, x_start=0.0, x_end=x_end,
                target_Ma2=TARGET_MA2,
                atol=atol, rtol=rtol, max_step=max_step
            )
            if not sol.success:
                raise RuntimeError(
                    f"residual_local: u1={u1_val:.12f} 积分失败: {sol.message}"
                )
            if not reached:
                raise RuntimeError(
                    f"residual_local: u1={u1_val:.12f} 成功积分到 x={sol.t[-1]:.4e} "
                    f"但未到 Ma^2={TARGET_MA2:g}"
                )
            return model.sonic_residual(y_sonic, relative=use_relative_residual,
                                        q_plus_max=q_plus_max, q_minus_max=q_minus_max)

        try:
            u1_root = brentq(residual_local, u1_left, u1_right,
                             xtol=1e-3, rtol=1e-4, maxiter=30)
        except Exception as e:
            if verbose:
                print(f"[refine] 区间 [{u1_left:.12f},{u1_right:.12f}] brentq 失败: {e}")
            continue

        # 设置最终波速为 u_CJ_for_wall（用于壁面项计算）
        model.u_CJ_for_wall = u1_root
        u_p1_root = u1_root
        y0_root = make_post_shock_initial_state(
            model, rho1, p1, u1_root,
            N_p1, m_p1, u_p1_root, T_p1,
            Y1_dict
        )
        sol_root, x_sonic_root, y_sonic_root, reached_root, q_plus_max_root, q_minus_max_root = integrate_to_sonic(
            model, y0_root, x_start=0.0, x_end=x_end,
            target_Ma2=TARGET_MA2,
            atol=atol, rtol=rtol, max_step=max_step
        )

        if not sol_root.success or not reached_root:
            if verbose:
                print(f"[refine] u1_root={u1_root:.12f} 解不合法，丢弃")
            continue

        num_abs_root = model.sonic_residual(y_sonic_root, relative=False)
        num_rel_root = model.sonic_residual(y_sonic_root, relative=True,
                                            q_plus_max=q_plus_max_root, q_minus_max=q_minus_max_root)
        aux_sonic_root = model._aux_from_state(y_sonic_root)
        T_c_sonic_root = aux_sonic_root["T_c"]
        T_p_sonic_root = aux_sonic_root["T_p"]
        delta_T_sonic_root = T_c_sonic_root - T_p_sonic_root
        u_c_sonic_root = aux_sonic_root["u_c"]
        u_p_sonic_root = aux_sonic_root["u_p"]
        delta_u_sonic_root = u_c_sonic_root - u_p_sonic_root

        if verbose:
            print(f"[refine] 找到候选解: u1_root={u1_root:.6g}, "
                  f"x_s={x_sonic_root:.4e}, num_abs={num_abs_root:.4e}, "
                  f"num_rel={num_rel_root:.4e}, Tc-Tp={delta_T_sonic_root:.2f} K, "
                  f"uc-up={delta_u_sonic_root:.2f} m/s")

        roots.append(u1_root)
        solutions.append((sol_root, x_sonic_root, y_sonic_root))

    return roots, solutions


# ----------------------------------------------------------------------
# 示例 main
# ----------------------------------------------------------------------
if __name__ == "__main__":

    d_p0_input = 2e-6
    phi_Al_input = 1e-10
    phi_H2_input = 0.6
    X_O2_ox_input = 0.21

    p1 = 1.0e5
    T1 = 300.0
    u_p1 = 0.0

    rho_Al = 2700.0
    rho_Al2O3 = 4000.0

    model = DFDModel(
        mech="h2o2.yaml",
        gamma=1.29,
        # 默认已经 use_zaev_heat_release=True;
        # 如果以后做了 t_ind 表，可以把 use_zaev_induction 也改成 True，
        # 并传入 T_ind_grid / P_ind_grid / t_ind_table。
        rho_p=rho_Al,
        MW_p=27.0,
        nu_O2=3,
        nu_p=4,
        K_p=4e6,
        k0=1200,
        Ea=71.1e3,
        mu0=1.8e-5,
        Tc0=300.0,
        omega_mu=0.7,
        c_p_solid=888.89,   # 视为 Al 的 cp
        # 你可以按需要指定 Al2O3 的 cp，例如 880 J/kg/K：
        # c_Al2O3=880.0,
        q_surf=3.5e7,
        d_p0=d_p0_input,
        Y_Al0=0.95,
        Y_Al2O30=0.05,
        rho_Al=rho_Al,
        rho_Al2O3=rho_Al2O3,
        # Q_gas 不指定 -> 使用 q_H2_LHV * Y_H2(phi_H2) 自动生成
    )

    rho1, T_p1, m_p1, N_p1, Y1_dict = compute_upstream_from_user_params(
        model,
        d_p0=d_p0_input,
        phi_Al=phi_Al_input,
        phi_H2=phi_H2_input,
        X_O2_ox=X_O2_ox_input,
        p1=p1,
        T1=T1,
        rho_solid=rho_Al,
    )

    print("===== 上游初始条件（由输入参数自动计算）=====")
    print(f"rho1 = {rho1:.4f} kg/m^3")
    print(f"p1   = {p1:.4e} Pa")
    print(f"T1   = {T1:.1f} K")
    print(f"Y1(H2) = {Y1_dict['H2']:.5f}, Y1(O2) = {Y1_dict['O2']:.5f}, Y1(N2) = {Y1_dict['N2']:.5f}")
    print(f"m_p1  = {m_p1:.3e} kg, N_p1 = {N_p1:.3e} 1/m^3, d_p0 = {d_p0_input:.3e} m")
    print(f"Q_gas (from phi_H2) = {model.Q_gas:.3e} J/kg_gas")
    print("==========================================\n")

    u1_min = 1760
    u1_max = 1780
    x_end = 2.0

    print("开始扫描寻找所有可能的第一前沿 CJ 解...")
    roots, solutions = scan_for_CJ_solutions(
        model,
        rho1, p1,
        N_p1, m_p1, u_p1, T_p1,
        Y1_dict,
        u1_min, u1_max,
        n_scan=21,
        x_end=x_end,
        atol=1e-9, rtol=1e-7, max_step=1e-4,
        verbose=True,
        use_relative_residual=True,
    )

    print("\n===== 扫描结果 =====")
    if not roots:
        print("在给定区间内没有找到任何声点正则根（可能需要调整 u1_min/u1_max、积分精度或 x_end）")
    else:
        for idx, (u1_root, (sol_root, x_sonic_root, y_sonic_root)) in enumerate(
            zip(roots, solutions)
        ):
            print(f"[解 {idx}] u1_CJ = {u1_root:.6g} m/s, x_sonic = {x_sonic_root:.4e} m")

        u1_CJ = roots[0]
        sol_CJ, x_sonic_CJ, y_sonic_CJ = solutions[0]

        x = sol_CJ.t
        rho_c = sol_CJ.y[0]
        p = sol_CJ.y[1]
        u_c = sol_CJ.y[2]
        N_p = sol_CJ.y[3]
        m_p = sol_CJ.y[4]
        u_p = sol_CJ.y[5]
        h_p = sol_CJ.y[6]                   # 状态里存的是 h_p = c_eff*T_p

        gas = model.gas
        ns = model.ns
        F_profiles = sol_CJ.y[7:7 + ns]
        Y_profiles = F_profiles / (rho_c * u_c)[None, :]

        Y_Al_profile = sol_CJ.y[7 + ns]
        Y_Al2O3_profile = sol_CJ.y[7 + ns + 1]

        # 由固相组成后算混合比热并得到颗粒温度剖面
        Y_solid_sum = Y_Al_profile + Y_Al2O3_profile
        Y_Al_n_profile = np.empty_like(Y_Al_profile)
        Y_Al2O3_n_profile = np.empty_like(Y_Al2O3_profile)
        mask = Y_solid_sum > 1e-12
        Y_Al_n_profile[mask] = Y_Al_profile[mask] / Y_solid_sum[mask]
        Y_Al2O3_n_profile[mask] = Y_Al2O3_profile[mask] / Y_solid_sum[mask]
        Y_Al_n_profile[~mask] = 1.0
        Y_Al2O3_n_profile[~mask] = 0.0

        c_solid_eff_profile = (
            Y_Al_n_profile * model.c_Al +
            Y_Al2O3_n_profile * model.c_Al2O3
        )
        T_p = h_p / (c_solid_eff_profile + 1e-30)

        W = gas.molecular_weights[:, None]
        inv_MW_mix = np.sum(Y_profiles / W, axis=0)
        MW_mix = 1.0 / inv_MW_mix
        R_univ = ct.gas_constant
        R_g_mix = R_univ / MW_mix
        T_c = p / (rho_c * R_g_mix)

        den_rho_eff_end = (
            Y_Al_profile[-1] / model.rho_Al
            + Y_Al2O3_profile[-1] / model.rho_Al2O3
        )
        rho_p_eff_end = 1.0 / den_rho_eff_end
        d_p_end = (6.0 * m_p[-1] / (np.pi * rho_p_eff_end)) ** (1.0 / 3.0)

        print("\n取第一个解的尾部状态：")
        print("  x_end =", x[-1])
        print("  气相: rho =", rho_c[-1], "p =", p[-1], "u =", u_c[-1], "T =", T_c[-1])
        print("  颗粒: N_p =", N_p[-1], "m_p =", m_p[-1], "u_p =", u_p[-1], "T_p =", T_p[-1])
        print("  两相温度差: Tc - Tp =", T_c[-1] - T_p[-1], "K")
        print("  两相速度差: uc - up =", u_c[-1] - u_p[-1], "m/s")
        print("  固相组成: Y_Al =", Y_Al_profile[-1],
              "Y_Al2O3 =", Y_Al2O3_profile[-1])
        print("  有效固相密度 =", rho_p_eff_end,
              "粒径 d_p =", d_p_end, "m")
