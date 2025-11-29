import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import cantera as ct

# ----------------------------------------------------------
# 目标"准声点"：我们只积分到 Ma^2 = TARGET_MA2，而不是硬顶到 1
# 提高此值可以更接近真实声点，但会增加计算成本
# 对于纯气相爆轰，建议使用 0.9999 以获得更高精度
# ----------------------------------------------------------
TARGET_MA2 = 0.9999   # 提高到 0.9999 以提高精度（纯气相爆轰推荐）

# ----------------------------------------------------------
# 关于残差量级的说明：
#
# 爆轰波稳态正则解要求声点处 num = q^+ - q^- = 0，但实际上让 num
# 精确到 0 代价太大。因此定义相对残差：
#   num_rel = num / max(q^+_max, q^-_max)
#
# 其中 q^+_max 和 q^-_max 是整个积分轨道上 q^+ 和 q^- 的全局最大值。
# 这样的相对残差更能反映解的精度，避免了绝对残差量级过大带来的问题。
#
# 建议：
# 1. 使用相对残差进行根搜索（use_relative_residual=True）
# 2. 在判断收敛时，关注相对残差而非绝对残差
# 3. 波速精度通常不需要超过小数点后6-8位
# ----------------------------------------------------------


def compute_post_shock_gas_state(model, rho1, p1, u1, T1=None, Y1_dict=None, 
                                 use_iteration=True, tol=1e-7, max_iter=30):
    """
    根据一维定常正激波关系，从波前气相状态 (rho1, p1, u1)
    计算波后气相状态 (rho2, p2, u2)。

    使用固定的 gamma（ZND 模型假设）。

    这里假设：
    - 理想气体，定比热（gamma 常数）
    - 无化学反应（冻结组分）
    - 坐标系是"波固定系"：激波/前沿静止，流体从左向右穿过前沿
    
    参数:
        T1: 波前温度 [K]，如果提供则用于计算 R_g
        Y1_dict: 波前组分质量分数字典，如果提供则用于计算 R_g
        use_iteration: 是否使用迭代方法（默认 True，但 gamma 固定时迭代意义不大）
        tol: 迭代收敛容差（默认 1e-7）
        max_iter: 最大迭代次数（默认 30）
    
    返回:
        rho2, p2, u2: 波后密度、压力、速度
    """
    # 使用固定的 gamma
    gamma = model.gamma
    if gamma is None:
        gamma = 1.3  # 默认值
    
    gas = model.gas
    
    # 构建组分数组
    if Y1_dict is not None:
        Y1 = np.zeros(model.ns)
        for name, val in Y1_dict.items():
            if name in model.species_index:
                Y1[model.species_index[name]] = val
        # 归一化
        s = Y1.sum()
        if s > 0.0:
            Y1 /= s
        else:
            raise ValueError("组分质量分数之和必须 > 0")
    else:
        # 如果没有提供组分，使用默认组分（需要从 rho1, p1, T1 计算）
        if T1 is None:
            raise ValueError("如果未提供 Y1_dict，必须提供 T1")
        # 这里假设使用当前 gas 对象的组分（可能不准确）
        Y1 = gas.Y
    
    # 计算混合气体分子量（用于后续计算）
    W = gas.molecular_weights
    inv_MW_mix = np.sum(Y1 / W)
    MW_mix = 1.0 / inv_MW_mix
    R_univ = ct.gas_constant
    R_g = R_univ / MW_mix
    
    # 如果没有提供 T1，从理想气体状态方程计算
    if T1 is None:
        T1 = p1 / (rho1 * R_g)
    
    # 使用固定的 gamma（不再从 Cantera 计算）
    gamma_prev = gamma
    
    # 声速 a1^2 = gamma * p1 / rho1
    a1 = np.sqrt(gamma_prev * p1 / rho1)
    M1 = u1 / a1

    if M1 <= 1.0:
        raise ValueError(
            f"预激波马赫数 M1={M1:.3f} <= 1，不能形成正常激波，请检查波速/前缘状态。"
        )
    
    # 初始激波后状态（使用波前 gamma）
    p2_p1 = 1.0 + 2.0 * gamma_prev / (gamma_prev + 1.0) * (M1**2 - 1.0)
    rho2_rho1 = ((gamma_prev + 1.0) * M1**2) / (2.0 + (gamma_prev - 1.0) * M1**2)
    
    p2 = p2_p1 * p1
    rho2 = rho2_rho1 * rho1
    u2 = (rho1 * u1) / rho2
    
    # 如果不需要迭代，直接返回（对于固定 gamma，迭代一次就收敛，所以这里总是执行迭代）
    # 但为了代码清晰，保留这个检查
    if not use_iteration:
        return rho2, p2, u2
    
    # 迭代方法：虽然 gamma 固定，但可以迭代检查 R_g 是否变化（对于冻结激波，R_g 不变，所以迭代一次就收敛）
    # 实际上，对于冻结激波，组分不变，R_g 也不变，所以不需要迭代
    # 但保留迭代框架，以防将来需要
    for iter_count in range(max_iter):
        # 从 p2, rho2 计算激波后温度 T2（理想气体状态方程）
        T2 = p2 / (rho2 * R_g)
        
        # gamma 固定，不需要重新计算
        gamma_new = gamma  # 固定值
        
        # 检查 gamma 变化（应该为 0，因为固定）
        gamma_rel_change = 0.0
        
        # 用固定的 gamma 重新计算激波后状态（实际上不会变化）
        p2_p1_new = 1.0 + 2.0 * gamma_new / (gamma_new + 1.0) * (M1**2 - 1.0)
        rho2_rho1_new = ((gamma_new + 1.0) * M1**2) / (2.0 + (gamma_new - 1.0) * M1**2)
        
        p2_new = p2_p1_new * p1
        rho2_new = rho2_rho1_new * rho1
        u2_new = (rho1 * u1) / rho2_new
        
        # 检查收敛性（相对误差）
        p2_rel_change = abs(p2_new - p2) / (p2 + 1e-30)
        rho2_rel_change = abs(rho2_new - rho2) / (rho2 + 1e-30)
        T2_new = p2_new / (rho2_new * R_g)
        T2_rel_change = abs(T2_new - T2) / (T2 + 1e-30)
        
        # 更新值
        p2 = p2_new
        rho2 = rho2_new
        u2 = u2_new
        gamma_prev = gamma_new
        
        # 检查是否收敛（对于固定 gamma，应该第一次就收敛）
        max_rel_change = max(gamma_rel_change, p2_rel_change, rho2_rel_change, T2_rel_change)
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

    Y0_dict 例如：
        {"H2": 0.028, "O2": 0.224, "N2": 0.748}

    未列出的物种质量分数自动设为 0。
    物种顺序与 Cantera 机理一致，通过 model.species_index 处理。
    """
    ns = model.ns
    Y0 = np.zeros(ns)
    for name, val in Y0_dict.items():
        if name not in model.species_index:
            raise KeyError(f"物种 '{name}' 不在机理中: {model.species_names}")
        Y0[model.species_index[name]] = val

    # 归一化
    s = Y0.sum()
    if s <= 0.0:
        raise ValueError("初始质量分数之和必须 > 0")
    Y0 /= s

    # 初始物种质量通量 F_i = rho_c0 u_c0 Y_i
    F0 = rho_c0 * u_c0 * Y0

    # 固相内部组成（默认从 model 上读，没有就用 Al=1, Al2O3=0）
    Y_Al0 = getattr(model, "Y_Al0", 1.0)
    Y_Al2O30 = getattr(model, "Y_Al2O30", 0.0)

    y0 = np.empty(7 + ns + 2)
    y0[0] = rho_c0
    y0[1] = p0
    y0[2] = u_c0
    y0[3] = N_p0
    y0[4] = m_p0
    y0[5] = u_p0
    y0[6] = T_p0
    y0[7:7 + ns] = F0
    y0[7 + ns] = Y_Al0
    y0[7 + ns + 1] = Y_Al2O30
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
    从"波前"给定状态 (rho1, p1, u1, N_p1, m_p1, u_p1, T_p1, Y1_dict)
    生成"波后紧跟前沿"的 ODE 初值 y0。

    处理步骤：
    1) 用正激波关系算气相波后 (rho2, p2, u2)，使用从 Cantera 计算的 gamma
    2) 组成不变（冻结化学）：Y2 = Y1（ZND 模型假设激波是冻结的）
    3) 颗粒跨激波暂取连续：N_p2 = N_p1, m_p2 = m_p1, u_p2 = u_p1, T_p2 = T_p1
    4) 固相内部组分同样平移：Y_Al, Y_Al2O3 不变
    5) 调用 make_initial_state 生成 y0
    
    注意：这里使用的是"冻结"激波关系（无反应），符合 ZND 模型假设。
    文献中的 CJ 速度可能基于"平衡"激波（有反应），这可能导致差异。
    
    参数:
        T1: 波前气相温度 [K]，如果未提供则从 rho1, p1, Y1_dict 计算
        verbose: 是否打印诊断信息
    """
    # 如果没有提供 T1，从理想气体状态方程计算
    if T1 is None:
        gas = model.gas
        # 构建组分数组
        Y1 = np.zeros(model.ns)
        for name, val in Y1_dict.items():
            if name in model.species_index:
                Y1[model.species_index[name]] = val
        # 归一化
        s = Y1.sum()
        if s > 0.0:
            Y1 /= s
        # 计算混合气体分子量和气体常数
        W = gas.molecular_weights
        inv_MW_mix = np.sum(Y1 / W)
        MW_mix = 1.0 / inv_MW_mix
        R_univ = ct.gas_constant
        R_g = R_univ / MW_mix
        # 理想气体状态方程：T1 = p1 / (rho1 * R_g)
        T1 = p1 / (rho1 * R_g)
    
    rho2, p2, u2 = compute_post_shock_gas_state(model, rho1, p1, u1, T1=T1, Y1_dict=Y1_dict)
    
    # 诊断：计算激波后温度，用于验证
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
        a1 = np.sqrt(model.gamma if hasattr(model, 'gamma') and model.gamma else 1.4 * R_g * T1)
        M1 = u1 / a1
        print(f"  激波诊断: M1={M1:.3f}, T1={T1:.1f}K -> T2={T2:.1f}K, p2/p1={p2/p1:.2f}, rho2/rho1={rho2/rho1:.2f}")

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
        gamma=1.3,  # 固定的比热比（ZND 模型要求）
        # 颗粒 / 表面反应参数
        rho_p=2700.0,        # [kg/m^3] 参考固体密度（默认取 Al）
        MW_p=27.0,           # [kg/kmol] “代表性固体分子量”（默认取 Al）
        nu_O2=3,             # 表面反应中 O2 的化学计量系数
        nu_p=2,              # 原先用于 k_d 的“固体化学计量系数”
        K_p=4e6,             # 表面质量传递参数
        k0=1200,             # [1/s] 表面反应前指数因子
        Ea=71.1e3,           # [J/kg 或 J/mol，视下文而定] 活化能
        mu0=1.8e-5,          # [Pa·s] 气体参考黏度
        Tc0=300.0,           # [K] 黏度定律的参考温度
        omega_mu=0.7,        # 黏度公式 mu = mu0 (T/T0)^omega_mu 中的指数
        c_p_solid=888.89,    # [J/(kg·K)] 颗粒定压比热
        q_surf=3e7,          # [J/kg_gas] 每单位气相凝聚质量释放的有效热量 q
        d_p0=None,           # 初始粒径（用于 k_d 里的 d_p0^2）
        # 固相内部两种组分的性质
        MW_Al=27.0,          # [kg/kmol] Al
        MW_Al2O3=102.0,      # [kg/kmol] Al2O3
        nu_Al=4,             # 反应 4Al + 3O2 -> 2Al2O3
        nu_Al2O3=2,
        rho_Al=2700.0,       # [kg/m^3]
        rho_Al2O3=4000.0,    # [kg/m^3] 近似
        # 初始固相内部质量分数
        Y_Al0=1.0,
        Y_Al2O30=0.0,
    ):
        # 确保 gamma 不为 None
        if gamma is None:
            gamma = 1.3  # 默认值
        self.gamma = gamma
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
        self.c_p_solid = c_p_solid
        self.q = q_surf
        self.d_p0 = d_p0

        # 固相内部反应参数
        self.MW_Al = MW_Al
        self.MW_Al2O3 = MW_Al2O3
        self.nu_Al = nu_Al
        self.nu_Al2O3 = nu_Al2O3
        self.rho_Al = rho_Al
        self.rho_Al2O3 = rho_Al2O3
        self.Y_Al0 = Y_Al0
        self.Y_Al2O30 = Y_Al2O30

        # Cantera 气体对象（仅用于反应速率、分子量、标准生成焓）
        self.gas = ct.Solution(mech)
        self.ns = self.gas.n_species
        self.species_names = self.gas.species_names
        self.species_index = {s: i for i, s in enumerate(self.species_names)}

        if "O2" not in self.species_index:
            raise RuntimeError("机理文件中不包含物种 'O2'")
        self.i_O2 = self.species_index["O2"]

        # ===== 常数 gamma 热力学：冻结各物种生成焓 h0_mass [J/kg] =====
        # 选一个参考状态（通常 298 K, 1 atm）
        T_ref = 298.15
        p_ref = ct.one_atm
        self.gas.TP = T_ref, p_ref

        # standard_enthalpies_RT 是 h^0 / (R T)，单位 [无量纲]
        # h0_molar = h^0(T_ref) [J/kmol]
        h0_molar = self.gas.standard_enthalpies_RT * ct.gas_constant * T_ref  # [J/kmol]

        W = self.gas.molecular_weights  # [kg/kmol]
        # 冻结质量比焓 [J/kg]，以后不随 T 变动
        self.h0_mass = h0_molar / W     # shape (ns,)

    # ------------------------------------------------------------------
    # 内部辅助：从状态 y 计算所有中间量（气体性质、M,D,H、化学源项等）
    # rhs 和 sonic_residual 都复用这一块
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
        T_p = y[6]
        F = y[7:7 + ns]            # 气相物种质量通量
        Y_Al = y[7 + ns]
        Y_Al2O3 = y[7 + ns + 1]

        if abs(u_c) < 1e-20:
            u_c = np.sign(u_c) * 1e-20 if u_c != 0.0 else 1e-20

        # 气相组分质量分数
        mass_flux = rho_c * u_c
        Y = F / mass_flux

        W = gas.molecular_weights  # [kg/kmol]
        inv_MW_mix = np.sum(Y / W)
        MW_mix = 1.0 / inv_MW_mix
        R_univ = ct.gas_constant    # [J/(kmol·K)]
        R_g = R_univ / MW_mix       # [J/(kg·K)]

        # 理想气体 EOS：T_c = p/(rho_c*R_g)
        T_c = p / (rho_c * R_g)

        # 将 (T_c, p, Y) 送给 Cantera（仅用于反应速率计算）
        gas.TPY = T_c, p, Y

        # 使用固定的 gamma（ZND 模型假设）
        gamma = self.gamma
        # 定压比热：C_p = gamma / (gamma - 1) * R_g
        C_p_c = gamma / (gamma - 1.0) * R_g
        # 定容比热：C_v = C_p - R_g = R_g / (gamma - 1)
        C_v_c = R_g / (gamma - 1.0)

        # 气相化学源项（质量）
        wdot_mol = gas.net_production_rates  # [kmol/(m^3·s)]
        omega_mass = wdot_mol * W           # [kg/(m^3·s)]

        # --- 固相有效密度 & 粒径 ---
        # 1 / rho_eff = Y_Al / rho_Al + Y_Al2O3 / rho_Al2O3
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

        # --- 氣相黏度 / 导热 ---
        mu = self.mu0 * (T_c / self.Tc0) ** self.omega_mu
        # Prandtl 数：使用固定的 gamma
        Pr = 4.0 * gamma / (9.0 * gamma - 5.0)
        lambda_c = mu * C_p_c / Pr
        # 显热焓（定 gamma 模型）
        h_sens = C_p_c * T_c  # = gamma/(gamma-1) * R_g * T_c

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
        C_O2 = rho_c * Y[i_O2] / W_O2  # [kmol/m^3]

        C_tot = p / (R_univ * T_c)

        # 注意：k_d 中用的是参考密度 self.rho_p 和初始粒径 self.d_p0
        if self.d_p0 is None:
            d_p0 = d_p
        else:
            d_p0 = self.d_p0

        k_d = (
            (self.nu_O2 * W_O2) / (self.nu_p * self.MW_p)
            * (self.rho_p * d_p) / (2.0 * C_tot * self.K_p * d_p0 ** 2)
            * (1.0 + 0.276 * np.sqrt(Re_p + 1e-30) * Pr ** (1.0 / 3.0))
        )

        # 表面反应 Arrhenius：用固相温度 T_p
        k_s = self.k0 * np.exp(-self.Ea / (R_g * (T_p + 1e-30)))

        # M：净固相质量源项（同时也是 O2 的质量耗散率）
        # 注意：乘以 Y_Al，因为只有固相中的 Al 部分会参与反应
        M = N_p * np.pi * d_p ** 2 * (k_d * k_s / (k_d + k_s + 1e-30)) * C_O2 * Y_Al

        # 拖曳功率（动量源项对气相是 D，对颗粒是 -D）
        D = -N_p * (np.pi * d_p ** 2 / 4.0) * C_d * rho_c * abs_du * delta_u / 2.0

        # 对流换热
        H = N_p * np.pi * d_p * Nu_p * lambda_c * (T_c - T_p)

        # 气相物种源项（含表面反应对 O2 的消耗）
        surf_mass = np.zeros_like(omega_mass)
        surf_mass[i_O2] -= M

        Fdot_species = omega_mass + surf_mass  # [kg/(m^3·s)]

        # ===== 常数 gamma 模型下的反应焓源项 =====
        # 使用在 __init__ 里冻结的生成焓 self.h0_mass [J/kg]
        # h_term 代表单位体积、单位时间内的“化学焓源项”（不含 q*M 和显热）
        h_term = np.dot(self.h0_mass, Fdot_species)  # [W/m^3]

        # 声速 / 马赫数（常 gamma）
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
            gamma=gamma,  # 固定的 gamma
            h_sens=h_sens,
            M=M,
            D=D,
            H=H,
            Fdot_species=Fdot_species,
            h_term=h_term,
            Ma=Ma,
            d_p=d_p,
            rho_p_eff=rho_p_eff,
            Y_Al=Y_Al,
            Y_Al2O3=Y_Al2O3,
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
        h_sens = aux["h_sens"]  # 显热焓 Cp*T_c
        gamma = aux["gamma"]  # 从 Cantera 计算的比热比
        C_p_c = aux["C_p_c"]  # 从 Cantera 计算的定压比热

        # du_c/dx 的分子（声点正则条件）
        # 包含：
        #   + q*M           —— 颗粒反应有效放热加到气相
        #   + D(u_p - u_c)  —— 拖曳做功
        #   - H             —— 气相→固相对流换热
        #   - γ/(γ-1) u_c D —— 拖曳相关焓通量（等价于 C_p_c / R_g * u_c * D）
        #   - h_term        —— 气相化学生成焓源项
        #   - h_sens*M      —— 质量从气相迁出带走显热焓
        # 使用 C_p_c / R_g 代替 gamma / (gamma - 1.0)，更稳定
        R_g = aux["R_g"]
        gamma_over_gamma_minus_one = C_p_c / (R_g + 1e-30)  # 避免除零
        
        num = (
            + self.q * M
            + D * (u_p - u_c)
            - H
            - gamma_over_gamma_minus_one * u_c * D
            - h_term
            - h_sens * M
        )

        # ------------------------------------------------------
        # 声点正则化：避免 1 - Ma^2 -> 0 造成刚性炸裂
        # 与 TARGET_MA2 一致，剪裁 |1 - Ma^2| < eps_Ma2
        # ------------------------------------------------------
        one_minus_Ma2 = 1.0 - Ma**2
        eps_Ma2 = 1.0e-4  # 对应 Ma^2 ≈ 0.9999
        if abs(one_minus_Ma2) < eps_Ma2:
            one_minus_Ma2 = np.sign(one_minus_Ma2) * eps_Ma2

        denom = gamma_over_gamma_minus_one * p * one_minus_Ma2

        du_c_dx = num / denom

        # 质量守恒：d(rho_c u_c)/dx = -M
        d_rho_c_dx = -(M + rho_c * du_c_dx) / u_c
        # 动量：d(rho_c u_c^2 + p)/dx = D
        d_p_dx = D - rho_c * u_c * du_c_dx

        if N_p == 0.0 or m_p == 0.0 or u_p == 0.0:
            du_p_dx = 0.0
            d_N_p_dx = 0.0
            d_m_p_dx = 0.0
            d_T_p_dx = 0.0
            dY_Al_dx = 0.0
            dY_Al2O3_dx = 0.0
        else:
            # 颗粒速度
            du_p_dx = (M * (u_c - u_p) - D) / (m_p * N_p * u_p)

            # 数密度（确保 N_p u_p 不变）
            d_N_p_dx = -N_p * du_p_dx / u_p

            # 单颗粒总质量（Al + Al2O3）
            d_m_p_dx = M / (N_p * u_p)

            # 颗粒能量方程（T_p）
            c_s = self.c_p_solid
            num_Tp = (
                0.5 * u_c**2 * M
                - u_p * u_c * M
                + 0.5 * u_p**2 * M
                + D * u_c
                + H
                - c_s * T_p * M
                + h_sens * M   # 质量迁移带入的显热焓
            )
            d_T_p_dx = num_Tp / (c_s * N_p * m_p * u_p)

            # ------ 固相内部组分 Y_Al, Y_Al2O3 ------
            i_O2 = self.i_O2
            MW_O2 = W[i_O2]

            coeff_Al = (self.nu_Al * self.MW_Al) / (self.nu_O2 * MW_O2)
            coeff_Al2O3 = (self.nu_Al2O3 * self.MW_Al2O3) / (self.nu_O2 * MW_O2)

            dY_Al_dx = (-coeff_Al * M - Y_Al * M) / (N_p * m_p * u_p)
            dY_Al2O3_dx = (coeff_Al2O3 * M - Y_Al2O3 * M) / (N_p * m_p * u_p)

        dF_dx = Fdot_species

        dydx = np.empty_like(y)
        dydx[0] = d_rho_c_dx
        dydx[1] = d_p_dx
        dydx[2] = du_c_dx
        dydx[3] = d_N_p_dx
        dydx[4] = d_m_p_dx
        dydx[5] = du_p_dx
        dydx[6] = d_T_p_dx

        ns = self.ns
        dydx[7:7 + ns] = dF_dx
        dydx[7 + ns] = dY_Al_dx
        dydx[7 + ns + 1] = dY_Al2O3_dx

        return dydx

    def compute_q_plus_minus(self, y):
        """
        从状态 y 计算 q^+ 和 q^-（正项和负项的绝对值之和）
        
        返回:
            q_plus, q_minus: 正项和负项的绝对值之和
        """
        aux = self._aux_from_state(y)
        u_c = aux["u_c"]
        u_p = aux["u_p"]
        M = aux["M"]
        D = aux["D"]
        H = aux["H"]
        h_term = aux["h_term"]
        h_sens = aux["h_sens"]
        gamma = aux["gamma"]  # 从 Cantera 计算的比热比
        C_p_c = aux["C_p_c"]  # 从 Cantera 计算的定压比热
        R_g = aux["R_g"]      # 气体常数

        # 分离正项和负项，计算 q^+ 和 q^- 的绝对值之和
        # 正项：q * M（通常为正）和 D * (u_p - u_c)（如果为正）
        q_plus = abs(self.q * M)
        D_term = D * (u_p - u_c)
        if D_term > 0:
            q_plus += D_term

        # 负项：H, γ/(γ-1) u_c D, h_term, h_sens*M
        # 以及 D * (u_p - u_c)（如果为负）
        # 使用 C_p_c / R_g 代替 gamma / (gamma - 1.0)，更稳定
        gamma_over_gamma_minus_one = C_p_c / (R_g + 1e-30)
        q_minus = (
            abs(H)
            + abs(gamma_over_gamma_minus_one * u_c * D)
            + abs(h_term)
            + abs(h_sens * M)
        )
        if D_term < 0:
            q_minus += abs(D_term)

        return q_plus, q_minus

    def sonic_residual(self, y, relative=False, q_plus_max=None, q_minus_max=None):
        """
        在给定状态 y 上，计算 du_c/dx 分子的数值（用于声点正则射击）
        注意：调用者会在"准声点"(Ma^2≈TARGET_MA2) 的状态上传入 y

        参数:
            relative: 如果为 True，返回相对残差 num/max(q^+_max, q^-_max)；
                      否则返回绝对残差 num
            q_plus_max, q_minus_max: 整个积分轨道上 q^+ 和 q^- 的全局最大值
                      （用于相对残差计算）。如果为 None，则使用当前状态的值
        """
        aux = self._aux_from_state(y)
        u_c = aux["u_c"]
        u_p = aux["u_p"]
        M = aux["M"]
        D = aux["D"]
        H = aux["H"]
        h_term = aux["h_term"]
        h_sens = aux["h_sens"]
        C_p_c = aux["C_p_c"]  # 从 Cantera 计算的定压比热
        R_g = aux["R_g"]      # 气体常数

        # 与 rhs 中 du_c/dx 的分子保持一致
        # 使用 C_p_c / R_g 代替 gamma / (gamma - 1.0)，更稳定
        gamma_over_gamma_minus_one = C_p_c / (R_g + 1e-30)
        num = (
            + self.q * M
            + D * (u_p - u_c)
            - H
            - gamma_over_gamma_minus_one * u_c * D
            - h_term
            - h_sens * M
        )

        if relative:
            # 使用全局最大值（如果提供），否则使用当前状态的值
            if q_plus_max is not None and q_minus_max is not None:
                q_max = max(q_plus_max, q_minus_max)
            else:
                # 回退到使用当前状态的值
                q_plus, q_minus = self.compute_q_plus_minus(y)
                q_max = max(q_plus, q_minus)
            
            if q_max > 1e-30:  # 避免除零
                return num / q_max
            else:
                # 如果 q_max 太小，返回绝对残差（这种情况应该很少见）
                return num
        else:
            return num

    def mach2_minus_target(self, y, target_Ma2=1.0):
        """返回 Ma^2 - target_Ma2，用于事件函数"""
        aux = self._aux_from_state(y)
        Ma = aux["Ma"]
        return Ma**2 - target_Ma2

    def mach2_minus_one(self, y):
        """保留旧接口：Ma^2 - 1.0"""
        return self.mach2_minus_target(y, target_Ma2=1.0)


# ----------------------------------------------------------------------
# 诊断函数：检查激波关系计算的合理性
# ----------------------------------------------------------------------
def diagnose_shock_calculation(model, rho1, p1, u1, T1, Y1_dict):
    """
    诊断激波关系计算，检查是否有问题。
    
    返回诊断信息字典。
    """
    gas = model.gas
    
    # 构建组分数组
    Y1 = np.zeros(model.ns)
    for name, val in Y1_dict.items():
        if name in model.species_index:
            Y1[model.species_index[name]] = val
    s = Y1.sum()
    if s > 0.0:
        Y1 /= s
    
    # 计算混合气体性质
    W = gas.molecular_weights
    inv_MW_mix = np.sum(Y1 / W)
    MW_mix = 1.0 / inv_MW_mix
    R_univ = ct.gas_constant
    R_g = R_univ / MW_mix
    
    # 设置波前状态
    gas.TPY = T1, p1, Y1
    gamma1 = gas.cp_mass / (gas.cv_mass + 1e-30)
    a1 = np.sqrt(gamma1 * R_g * T1)
    M1 = u1 / a1
    
    # 计算激波后状态
    rho2, p2, u2 = compute_post_shock_gas_state(model, rho1, p1, u1, T1=T1, Y1_dict=Y1_dict)
    T2 = p2 / (rho2 * R_g)
    
    # 设置波后状态并计算 gamma2
    gas.TPY = T2, p2, Y1  # 注意：组分不变（冻结）
    gamma2 = gas.cp_mass / (gas.cv_mass + 1e-30)
    a2 = np.sqrt(gamma2 * R_g * T2)
    M2 = u2 / a2
    
    # 检查能量守恒（Rankine-Hugoniot 能量关系）
    h1 = gas.enthalpy_mass
    gas.TPY = T2, p2, Y1
    h2 = gas.enthalpy_mass
    # 对于冻结激波：h2 - h1 = 0.5 * (u1^2 - u2^2)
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
# 使用 Cantera 计算 CJ 速度作为参考（验证用）
# ----------------------------------------------------------------------
def compute_CJ_velocity_cantera(model, Y1_dict, p1=1.0e5, T1=300.0):
    """
    使用 Cantera 计算 CJ 速度作为参考值验证。
    
    使用多种方法尝试计算，如果都失败则返回 None。
    
    参数:
        model: DFDModel 实例
        Y1_dict: 波前组分质量分数字典
        p1: 波前压力 [Pa]
        T1: 波前温度 [K]
    
    返回:
        u_CJ_cantera: Cantera 计算的 CJ 速度 [m/s]，如果失败则返回 None
    """
    gas = model.gas
    
    # 构建组分数组
    Y1 = np.zeros(model.ns)
    for name, val in Y1_dict.items():
        if name in model.species_index:
            Y1[model.species_index[name]] = val
    # 归一化
    s = Y1.sum()
    if s > 0.0:
        Y1 /= s
    else:
        return None
    
    # 设置初始状态
    gas.TPY = T1, p1, Y1
    
    # 方法1: 尝试使用 cjspeed() 方法（如果存在）
    try:
        u_CJ = gas.cjspeed()
        if u_CJ > 0:
            return u_CJ
    except (AttributeError, TypeError):
        pass
    except Exception as e:
        print(f"  方法1 (cjspeed) 失败: {e}")
    
    # 方法2: 尝试使用 Reactor 计算 CJ 状态
    try:
        from cantera import Reactor
        # 创建反应器并计算 CJ 状态
        r = Reactor(gas)
        # 这里需要更复杂的计算，暂时跳过
    except:
        pass
    
    # 方法3: 使用理论估算（基于文献经验值）
    # 对于氢气/空气混合物，在标准条件下有经验公式
    try:
        # 计算混合气体的平均 gamma
        cp = gas.cp_mass
        cv = gas.cv_mass
        gamma = cp / (cv + 1e-30)
        
        # 计算混合气体分子量和气体常数
        W = gas.molecular_weights
        inv_MW_mix = np.sum(Y1 / W)
        MW_mix = 1.0 / inv_MW_mix
        R_univ = ct.gas_constant
        R_g = R_univ / MW_mix
        
        # 理想气体声速
        a1 = np.sqrt(gamma * R_g * T1)
        
        # 对于氢气/空气混合物，使用经验关系
        # 根据文献，H2/air 在 phi=1.0 时，CJ 速度约为 1970 m/s
        # 这里给出一个基于声速的粗略估算（不准确，仅供参考）
        # 实际应该使用专门的 CJ 计算工具
        print(f"  警告：无法使用 Cantera 直接计算 CJ 速度")
        print(f"  波前声速: {a1:.2f} m/s, gamma: {gamma:.3f}")
        print(f"  建议参考值：H2/air (phi=1.0) 约 1970 m/s")
        
        return None  # 不返回不准确的估算值
    except Exception as e:
        print(f"  方法3 (理论估算) 失败: {e}")
        return None
    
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
    """
    输入：
        d_p0      : 初始粒径 [m]
        phi_Al    : 固相当量比（以 4Al + 3O2 -> 2Al2O3 为基准）
        phi_H2    : 气相 H2 当量比（相对给定氧化剂）
        X_O2_ox   : 氧化剂中 O2 摩尔分数（空气≈0.21）
        p1, T1    : 上游气相压强 / 温度
    """
    gas = model.gas

    # 用模型里已经构造好的 species_index 字典
    idx_H2 = model.species_index["H2"]
    idx_O2 = model.species_index["O2"]
    idx_N2 = model.species_index["N2"]

    W = gas.molecular_weights
    MW_H2 = W[idx_H2]
    MW_O2 = W[idx_O2]
    MW_N2 = W[idx_N2]

    # ---------- 后面保持不变 ----------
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

    return rho1, T_p1, m_p1, N_p1, Y1_dict


# ----------------------------------------------------------------------
# 对给定 y0 积分到"准声点"：Ma^2 = target_Ma2（默认 0.9999）
# ----------------------------------------------------------------------
def integrate_to_sonic(model, y0, x_start=0.0, x_end=0.05,
                       target_Ma2=TARGET_MA2,
                       atol=1e-8, rtol=1e-6, max_step=1e-4):
    """
    从 x_start 积分到 x_end 或者第一个满足 Ma^2 = target_Ma2 的点（事件）。

    返回：
        sol        : solve_ivp 的解对象
        x_sonic    : 事件触发位置（若未触发则为最后一个时间点）
        y_sonic    : 对应状态
        reached    : 是否确实捕捉到了 Ma^2 = target_Ma2 事件
        q_plus_max : 整个积分轨道上 q^+ 的最大值
        q_minus_max: 整个积分轨道上 q^- 的最大值
    """
    def sonic_event(x, y):
        return model.mach2_minus_target(y, target_Ma2=target_Ma2)
    sonic_event.terminal = True
    sonic_event.direction = 0.0

    sol = solve_ivp(
        fun=model.rhs,
        t_span=(x_start, x_end),
        y0=y0,
        method="BDF",  # 如有需要可尝试改成 "Radau"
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

    # 沿整个积分轨道计算全局最大的 q_plus 和 q_minus
    q_plus_max = 0.0
    q_minus_max = 0.0
    for i in range(sol.y.shape[1]):
        q_plus, q_minus = model.compute_q_plus_minus(sol.y[:, i])
        q_plus_max = max(q_plus_max, q_plus)
        q_minus_max = max(q_minus_max, q_minus)

    return sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max


# ----------------------------------------------------------------------
# 原来的单根射击：在 [u1_low,u1_high] 找一个根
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
    """
    注意：这里强制采用 u_p1 = u1（实验室系都静止，激波系同速）。
    传进来的 u_p1 参数不再起实际作用，仅保留接口兼容。

    参数:
        use_relative_residual: 如果为 True，使用相对残差进行根搜索；否则使用绝对残差。
    """
    def residual(u1):
        # 在激波系下：上游颗粒速度与气相来流速度相同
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
        # 返回用于根搜索的残差
        return num_rel if use_relative_residual else num_abs

    u1_CJ = brentq(residual, u1_low, u1_high, xtol=1e-3, rtol=1e-4, maxiter=30)

    # 最终解也使用 u_p1 = u1_CJ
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
# 扫描整个 [u1_min,u1_max]，寻找所有可能的 CJ 根（多解）
# —— 只保留粗扫 + sign-change brentq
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
    """
    扫描 [u1_min, u1_max]，寻找所有满足"第一声点分子 num 变号"的波速区间，
    再对每个区间用 brentq 精修，返回所有候选 CJ 波速及对应解。

    注意：这里的"声点"实际上是 Ma^2 = TARGET_MA2 的"准声点"。

    参数:
        use_relative_residual: 如果为 True，使用相对残差 (num/denom) 进行根搜索；
                              否则使用绝对残差 num。输出中始终同时显示两者。
    """

    u1_samples = np.linspace(u1_min, u1_max, n_scan)
    resid_samples = np.full(n_scan, np.nan)

    roots = []
    solutions = []

    for k, u1 in enumerate(u1_samples):
        try:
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

            # 诊断：沿积分轨道找 Ma_max 及对应 d_p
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

            # 终点处（积分结束点）的 Ma 和 d_p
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
            # 计算准声点处的温度差和速度差
            aux_sonic = model._aux_from_state(y_sonic)
            T_c_sonic = aux_sonic["T_c"]
            T_p_sonic = aux_sonic["T_p"]
            delta_T_sonic = T_c_sonic - T_p_sonic
            u_c_sonic = aux_sonic["u_c"]
            u_p_sonic = aux_sonic["u_p"]
            delta_u_sonic = u_c_sonic - u_p_sonic
            # 用于根搜索的残差（根据参数选择）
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

    # 用粗扫结果找 sign-change 区间
    for k in range(n_scan - 1):
        r1 = resid_samples[k]
        r2 = resid_samples[k + 1]
        if not (np.isfinite(r1) and np.isfinite(r2)):
            continue
        if r1 * r2 > 0.0:
            continue  # 没有变号

        u1_left = u1_samples[k]
        u1_right = u1_samples[k + 1]

        if verbose:
            print(f"[refine] 在区间 [{u1_left:.12f}, {u1_right:.12f}] 内做 brentq")

        def residual_local(u1_val):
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

        # 用精修后的 u1_root 再积分一遍，保存完整解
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
        # 计算精修解准声点处的温度差和速度差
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
# 示例 main：这里通过“输入粒径 + 两个当量比 + 氧含量”自动生成上游条件
# ----------------------------------------------------------------------
if __name__ == "__main__":

    # ================== 用户控制的输入 ==================
    # 初始粒径
    d_p0_input = 2e-6      # [m] 例如 2 微米

    # 固相 Al 当量比（相对气相 O2）
    phi_Al_input = 0.00004       # 你可以改成 0.4, 0.2 等

    # 气相 H2 当量比（相对给定氧化剂）
    phi_H2_input = 0.6     # 这里约对应你之前的 φ_H2 ≈ 0.6

    # 氧化剂 O2 摩尔分数：空气 ≈ 0.21，富氧 > 0.21
    X_O2_ox_input = 0.21   # 空气

    # 上游气相状态
    p1 = 1.0e5             # Pa
    T1 = 300.0             # K
    u_p1 = 0.0             # 实验室系中颗粒初始静止

    # 固相密度
    rho_Al = 2700.0        # [kg/m^3]
    rho_Al2O3 = 4000.0     # [kg/m^3] 近似

    # ================== 构造模型 ==================
    model = DFDModel(
        mech="h2o2.yaml",
        gamma=1.3,  # 已弃用：gamma 现在从 Cantera 根据实际状态计算
        rho_p=rho_Al,        # 参考密度取 Al
        MW_p=27.0,
        nu_O2=3,
        nu_p=4,
        K_p=4e6,
        k0=1200,
        Ea=71.1e3,
        mu0=1.8e-5,
        Tc0=300.0,
        omega_mu=0.7,
        c_p_solid=888.89,
        q_surf=3.5e7,
        d_p0=d_p0_input,
        # 固相内部初始组成：全是 Al
        Y_Al0=1.0,
        Y_Al2O30=0.0,
        rho_Al=rho_Al,
        rho_Al2O3=rho_Al2O3,
    )

    # ================== 由输入参数自动生成上游条件 ==================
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

    # 打印一下，便于你核对
    print("===== 上游初始条件（由输入参数自动计算）=====")
    print(f"rho1 = {rho1:.4f} kg/m^3")
    print(f"p1   = {p1:.4e} Pa")
    print(f"T1   = {T1:.1f} K")
    print(f"Y1(H2) = {Y1_dict['H2']:.5f}, Y1(O2) = {Y1_dict['O2']:.5f}, Y1(N2) = {Y1_dict['N2']:.5f}")
    print(f"m_p1  = {m_p1:.3e} kg, N_p1 = {N_p1:.3e} 1/m^3, d_p0 = {d_p0_input:.3e} m")
    print("==========================================\n")

    # ================== 波速扫描 ==================
    u1_min = 1600
    u1_max = 2300
    x_end  = 2

    print("开始扫描寻找所有可能的第一前沿 CJ 解...")
    roots, solutions = scan_for_CJ_solutions(
        model,
        rho1, p1,
        N_p1, m_p1, u_p1, T_p1,
        Y1_dict,
        u1_min, u1_max,
        n_scan=71,
        x_end=x_end,
        atol=1e-9, rtol=1e-7, max_step=1e-4,
        verbose=True,
        use_relative_residual=True,  # 使用相对残差进行根搜索
    )

    print("\n===== 扫描结果 =====")
    if not roots:
        print("在给定区间内没有找到任何声点正则根（可能需要调整 u1_min/u1_max、积分精度或 x_end）")
    else:
        for idx, (u1_root, (sol_root, x_sonic_root, y_sonic_root)) in enumerate(
            zip(roots, solutions)
        ):
            print(f"[解 {idx}] u1_CJ = {u1_root:.6g} m/s, x_sonic = {x_sonic_root:.4e} m")

        # 举例：取第一个解做后处理
        u1_CJ = roots[0]
        sol_CJ, x_sonic_CJ, y_sonic_CJ = solutions[0]

        x = sol_CJ.t
        rho_c = sol_CJ.y[0]
        p = sol_CJ.y[1]
        u_c = sol_CJ.y[2]
        N_p = sol_CJ.y[3]
        m_p = sol_CJ.y[4]
        u_p = sol_CJ.y[5]
        T_p = sol_CJ.y[6]

        gas = model.gas
        ns = model.ns
        F_profiles = sol_CJ.y[7:7 + ns]
        Y_profiles = F_profiles / (rho_c * u_c)[None, :]

        Y_Al_profile = sol_CJ.y[7 + ns]
        Y_Al2O3_profile = sol_CJ.y[7 + ns + 1]

        W = gas.molecular_weights[:, None]
        inv_MW_mix = np.sum(Y_profiles / W, axis=0)
        MW_mix = 1.0 / inv_MW_mix
        R_univ = ct.gas_constant
        R_g_mix = R_univ / MW_mix
        T_c = p / (rho_c * R_g_mix)

        # 终点处的固相有效密度和粒径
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
