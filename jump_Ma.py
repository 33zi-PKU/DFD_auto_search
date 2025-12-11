"""
在声速点附近执行小跳跃，越过 Ma=1 的奇点。

使用方法：
1. 从 mainfunction.py 或 solution_auto_search.py 获得正则稳态波速解 u1_CJ
2. 调用 jump_through_sonic_point() 函数，输入波速和初始条件
3. 函数会：
   - 重新积分到声点附近（Ma^2 ≈ 0.9999）
   - 执行小跳跃，使 Ma 从接近 1 跳到略大于 1（如 1.001）
   - 继续积分，监控 Ma 是否回到阈值以下
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from mainfunction import (
    DFDModel, make_post_shock_initial_state, integrate_to_sonic,
    TARGET_MA2, compute_upstream_from_user_params,
    compute_post_shock_gas_state, make_initial_state
)


def jump_sonic_point(model, y_before, target_Ma_after=1.001, verbose=True):
    """
    在声点处执行小跳跃，从 Ma ≈ 1 跳到 target_Ma_after。
    
    跳跃满足守恒律：
    1. 气相质量守恒：rho_c * u_c = const（质量通量不变）
    2. 气相动量守恒：rho_c * u_c^2 + p = const（动量通量不变）
    3. 气相组分不变：F 不变
    4. 颗粒数密度通量守恒：N_p * u_p = const
    5. 颗粒质量通量连续：N_p * m_p * u_p = const（在无限小跳跃中，质量源项M的影响可忽略）
    6. 颗粒动量通量连续：N_p * m_p * u_p^2 = const（在无限小跳跃中，拖曳力D的影响可忽略）
    7. 颗粒能量通量连续：N_p * m_p * u_p * (h_p + 0.5 * u_p^2) = const（在无限小跳跃中，传热H的影响可忽略）
        其中 h_p = c_eff * T_p，c_eff 由 Y_Al 和 Y_Al2O3 的质量分数加权计算
    8. 固相内部组分不变：Y_Al, Y_Al2O3 不变
    
    参数:
        model: DFDModel 实例
        y_before: 跳跃前的状态向量（在声点附近，Ma ≈ 1）
        target_Ma_after: 跳跃后的目标马赫数（默认 1.001）
        verbose: 是否打印诊断信息
    
    返回:
        y_after: 跳跃后的状态向量
        jump_info: 包含跳跃前后状态的字典
    """
    # 提取跳跃前状态
    rho_c_before = y_before[0]
    p_before = y_before[1]
    u_c_before = y_before[2]
    N_p_before = y_before[3]
    m_p_before = y_before[4]
    u_p_before = y_before[5]
    h_p_before = y_before[6]  # 注意：现在是 h_p = c_eff * T_p，不是 T_p
    ns = model.ns
    F_before = y_before[7:7 + ns]
    Y_Al = y_before[7 + ns]
    Y_Al2O3 = y_before[7 + ns + 1]
    
    # 计算跳跃前的辅助量
    aux_before = model._aux_from_state(y_before)
    Ma_before = aux_before["Ma"]
    R_g = aux_before["R_g"]
    gamma = aux_before["gamma"]
    T_c_before = aux_before["T_c"]
    T_p_before = aux_before["T_p"]  # 从 h_p 反算得到的 T_p
    c_solid_eff_before = aux_before["c_solid_eff"]  # 混合比热
    
    # 气相守恒量
    mass_flux = rho_c_before * u_c_before  # 质量通量 [kg/(m^2·s)]
    momentum_flux = rho_c_before * u_c_before**2 + p_before  # 动量通量 [Pa]
    
    # 颗粒守恒量（在无限小跳跃中，假设这些通量连续）
    N_p_flux = N_p_before * u_p_before  # 颗粒数密度通量 [1/(m^2·s)]
    particle_mass_flux = N_p_before * m_p_before * u_p_before  # 颗粒质量通量 [kg/(m^2·s)]
    particle_momentum_flux = N_p_before * m_p_before * u_p_before**2  # 颗粒动量通量 [Pa]
    # 使用混合比热计算颗粒能量通量：h_p = c_eff * T_p
    particle_energy_flux = N_p_before * m_p_before * u_p_before * (
        h_p_before + 0.5 * u_p_before**2
    )  # 颗粒能量通量 [W/m^2]，其中 h_p_before = c_eff * T_p_before
    
    if verbose:
        print(f"\n===== 声点跳跃 =====")
        print(f"跳跃前: Ma = {Ma_before:.6f}, rho = {rho_c_before:.4f}, "
              f"p = {p_before:.4e}, u = {u_c_before:.4f}, T = {T_c_before:.2f}")
        print(f"气相质量通量 = {mass_flux:.4e} kg/(m^2·s)")
        print(f"气相动量通量 = {momentum_flux:.4e} Pa")
        print(f"颗粒: N_p = {N_p_before:.4e}, m_p = {m_p_before:.4e}, "
              f"u_p = {u_p_before:.4f}, T_p = {T_p_before:.2f}")
        print(f"颗粒数密度通量 = {N_p_flux:.4e} 1/(m^2·s)")
        print(f"颗粒质量通量 = {particle_mass_flux:.4e} kg/(m^2·s)")
        print(f"颗粒动量通量 = {particle_momentum_flux:.4e} Pa")
        print(f"颗粒能量通量 = {particle_energy_flux:.4e} W/m^2")
    
    # ===== 步骤1：求解气相状态（满足质量通量和动量通量守恒）=====
    # 目标：Ma_after = target_Ma_after
    # 约束：质量通量和动量通量守恒
    # 
    # 从 Ma_after = u_c_after / a_c_after = u_c_after / sqrt(gamma * R_g * T_c_after)
    # 和理想气体状态方程：p_after = rho_c_after * R_g * T_c_after
    # 以及质量通量守恒：rho_c_after * u_c_after = mass_flux
    # 动量通量守恒：rho_c_after * u_c_after^2 + p_after = momentum_flux
    
    # 使用迭代方法求解（因为 T_c_after 未知）
    T_c_after = T_c_before  # 初始猜测
    max_iter = 50
    tol = 1e-10
    
    for iter_count in range(max_iter):
        # 从目标 Ma 和当前 T_c_after 计算 u_c_after
        a_c_after = np.sqrt(gamma * R_g * T_c_after)
        u_c_after = target_Ma_after * a_c_after
        
        # 从质量通量守恒计算 rho_c_after
        rho_c_after = mass_flux / u_c_after
        
        # 从动量通量守恒计算 p_after
        p_after = momentum_flux - rho_c_after * u_c_after**2
        
        # 从理想气体状态方程计算新的 T_c_after
        T_c_after_new = p_after / (rho_c_after * R_g)
        
        # 检查收敛
        T_rel_change = abs(T_c_after_new - T_c_after) / (T_c_after + 1e-30)
        if T_rel_change < tol:
            break
        
        T_c_after = T_c_after_new
    
    if iter_count == max_iter - 1:
        import warnings
        warnings.warn(
            f"jump_sonic_point: 气相状态迭代未收敛（{max_iter} 次迭代后，"
            f"相对变化 = {T_rel_change:.2e}）"
        )
    
    # ===== 步骤2：求解固相状态（满足通量守恒）=====
    # 从颗粒通量守恒条件求解颗粒状态
    # 
    # 从颗粒动量通量和质量通量可以推导出颗粒速度：
    # u_p_after = particle_momentum_flux / particle_mass_flux
    # 
    # 从颗粒数密度通量守恒：
    # N_p_after = N_p_flux / u_p_after
    # 
    # 从颗粒质量通量守恒：
    # m_p_after = particle_mass_flux / (N_p_after * u_p_after)
    # 
    # 从颗粒能量通量守恒：
    # h_p_after = (particle_energy_flux / (N_p_after * m_p_after * u_p_after) - 0.5 * u_p_after^2)
    # 注意：h_p_after = c_eff * T_p_after，其中 c_eff 由 Y_Al 和 Y_Al2O3 决定
    
    if particle_mass_flux > 1e-30 and N_p_flux > 1e-30:
        # 从通量守恒条件计算颗粒状态
        u_p_after = particle_momentum_flux / (particle_mass_flux + 1e-30)
        N_p_after = N_p_flux / (u_p_after + 1e-30)
        m_p_after = particle_mass_flux / (N_p_after * u_p_after + 1e-30)
        
        # 计算颗粒能量通量中的内能部分（h_p = c_eff * T_p）
        kinetic_energy_flux = 0.5 * particle_mass_flux * u_p_after**2
        h_p_after = (particle_energy_flux / (N_p_after * m_p_after * u_p_after + 1e-30) 
                     - 0.5 * u_p_after**2)
        
        # 从 h_p_after 反算 T_p_after（需要知道 c_eff）
        # 由于 Y_Al 和 Y_Al2O3 在跳跃中不变，c_eff 也不变
        c_solid_eff_after = c_solid_eff_before
        if c_solid_eff_after > 1e-30:
            T_p_after = h_p_after / c_solid_eff_after
        else:
            T_p_after = T_p_before
        
        # 确保物理合理性
        if N_p_after <= 0 or m_p_after <= 0 or T_p_after <= 0 or h_p_after <= 0:
            if verbose:
                print(f"警告：从通量守恒计算的颗粒状态不合理，使用连续假设")
            # 回退到连续假设
            u_p_after = u_p_before
            N_p_after = N_p_before
            m_p_after = m_p_before
            h_p_after = h_p_before
            T_p_after = T_p_before
    else:
        # 如果没有颗粒或颗粒通量太小，保持连续
        if verbose:
            print(f"警告：颗粒通量太小，使用连续假设")
        u_p_after = u_p_before
        N_p_after = N_p_before
        m_p_after = m_p_before
        h_p_after = h_p_before
        T_p_after = T_p_before
    
    # 验证守恒律
    mass_flux_after = rho_c_after * u_c_after
    momentum_flux_after = rho_c_after * u_c_after**2 + p_after
    mass_error = abs(mass_flux_after - mass_flux) / (abs(mass_flux) + 1e-30)
    momentum_error = abs(momentum_flux_after - momentum_flux) / (abs(momentum_flux) + 1e-30)
    
    # 验证颗粒通量
    N_p_flux_after = N_p_after * u_p_after
    particle_mass_flux_after = N_p_after * m_p_after * u_p_after
    particle_momentum_flux_after = N_p_after * m_p_after * u_p_after**2
    # 使用 h_p_after = c_eff * T_p_after 计算能量通量
    particle_energy_flux_after = N_p_after * m_p_after * u_p_after * (
        h_p_after + 0.5 * u_p_after**2
    )
    
    N_p_flux_error = abs(N_p_flux_after - N_p_flux) / (abs(N_p_flux) + 1e-30)
    particle_mass_flux_error = abs(particle_mass_flux_after - particle_mass_flux) / (abs(particle_mass_flux) + 1e-30)
    particle_momentum_flux_error = abs(particle_momentum_flux_after - particle_momentum_flux) / (abs(particle_momentum_flux) + 1e-30)
    particle_energy_flux_error = abs(particle_energy_flux_after - particle_energy_flux) / (abs(particle_energy_flux) + 1e-30)
    
    # 验证 Ma
    a_c_after_check = np.sqrt(gamma * R_g * T_c_after)
    Ma_after_check = u_c_after / a_c_after_check
    
    if verbose:
        print(f"\n跳跃后:")
        print(f"  气相: Ma = {Ma_after_check:.6f}, rho = {rho_c_after:.4f}, "
              f"p = {p_after:.4e}, u = {u_c_after:.4f}, T = {T_c_after:.2f}")
        print(f"  颗粒: N_p = {N_p_after:.4e}, m_p = {m_p_after:.4e}, "
              f"u_p = {u_p_after:.4f}, T_p = {T_p_after:.2f}")
        print(f"\n通量误差:")
        print(f"  气相质量通量误差: {mass_error:.2e}")
        print(f"  气相动量通量误差: {momentum_error:.2e}")
        print(f"  颗粒数密度通量误差: {N_p_flux_error:.2e}")
        print(f"  颗粒质量通量误差: {particle_mass_flux_error:.2e}")
        print(f"  颗粒动量通量误差: {particle_momentum_flux_error:.2e}")
        print(f"  颗粒能量通量误差: {particle_energy_flux_error:.2e}")
        print(f"气相状态迭代次数: {iter_count + 1}")
    
    # 构建跳跃后的状态向量
    y_after = np.empty_like(y_before)
    y_after[0] = rho_c_after
    y_after[1] = p_after
    y_after[2] = u_c_after
    y_after[3] = N_p_after  # 从通量守恒计算
    y_after[4] = m_p_after  # 从通量守恒计算
    y_after[5] = u_p_after  # 从通量守恒计算
    y_after[6] = h_p_after  # 从通量守恒计算（h_p = c_eff * T_p）
    y_after[7:7 + ns] = F_before  # 组分质量通量不变
    y_after[7 + ns] = Y_Al  # 固相Al质量分数不变
    y_after[7 + ns + 1] = Y_Al2O3  # 固相Al2O3质量分数不变
    
    jump_info = {
        # 气相状态
        'Ma_before': Ma_before,
        'Ma_after': Ma_after_check,
        'rho_before': rho_c_before,
        'rho_after': rho_c_after,
        'p_before': p_before,
        'p_after': p_after,
        'u_before': u_c_before,
        'u_after': u_c_after,
        'T_before': T_c_before,
        'T_after': T_c_after,
        'mass_error': mass_error,
        'momentum_error': momentum_error,
        # 颗粒状态
        'N_p_before': N_p_before,
        'N_p_after': N_p_after,
        'm_p_before': m_p_before,
        'm_p_after': m_p_after,
        'u_p_before': u_p_before,
        'u_p_after': u_p_after,
        'T_p_before': T_p_before,
        'T_p_after': T_p_after,
        'N_p_flux_error': N_p_flux_error,
        'particle_mass_flux_error': particle_mass_flux_error,
        'particle_momentum_flux_error': particle_momentum_flux_error,
        'particle_energy_flux_error': particle_energy_flux_error,
        'iterations': iter_count + 1,
    }
    
    return y_after, jump_info


def integrate_after_jump(model, y0_after, x_start, x_end,
                         Ma_threshold=1.001,
                         atol=1e-8, rtol=1e-6, max_step=1e-4,
                         verbose=True):
    """
    在跳跃后继续积分，监控 Ma 是否回到阈值以下。
    
    参数:
        model: DFDModel 实例
        y0_after: 跳跃后的初始状态
        x_start: 起始位置
        x_end: 结束位置
        Ma_threshold: Ma 阈值，如果 Ma 回到此值以下就打印
        atol, rtol, max_step: 积分器参数
        verbose: 是否打印信息
    
    返回:
        sol: solve_ivp 的解对象
        events: 包含 Ma 回到阈值以下的事件信息
    """
    # 定义事件：Ma 回到阈值以下
    def ma_below_threshold(x, y):
        aux = model._aux_from_state(y)
        Ma = aux["Ma"]
        return Ma - Ma_threshold
    ma_below_threshold.terminal = True  # 检测到事件后终止积分
    ma_below_threshold.direction = -1.0  # 只检测从大到小的穿越
    
    sol = solve_ivp(
        fun=model.rhs,
        t_span=(x_start, x_end),
        y0=y0_after,
        method="BDF",
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        events=ma_below_threshold,
    )
    
    if verbose:
        if len(sol.t_events[0]) > 0:
            print(f"\n检测到 {len(sol.t_events[0])} 次 Ma 回到 {Ma_threshold:.4f} 以下的事件：")
            for i, x_event in enumerate(sol.t_events[0]):
                y_event = sol.y_events[0][i]
                aux_event = model._aux_from_state(y_event)
                Ma_event = aux_event["Ma"]
                print(f"  事件 {i+1}: x = {x_event:.6e} m, Ma = {Ma_event:.6f}")
        else:
            print(f"\n在积分区间内，Ma 未回到 {Ma_threshold:.4f} 以下")
            # 打印终点状态
            aux_end = model._aux_from_state(sol.y[:, -1])
            Ma_end = aux_end["Ma"]
            print(f"终点状态: x = {sol.t[-1]:.6e} m, Ma = {Ma_end:.6f}")
    
    return sol


def jump_shock_in_supersonic(model, y_before, verbose=True):
    """
    在超声速区执行激波跳跃，使用 Rankine-Hugoniot 关系。
    
    参数:
        model: DFDModel 实例
        y_before: 跳跃前的状态向量（在超声速区，Ma > 1）
        verbose: 是否打印诊断信息
    
    返回:
        y_after: 跳跃后的状态向量
        shock_info: 包含跳跃前后状态的字典
    """
    # 提取跳跃前状态
    rho_c_before = y_before[0]
    p_before = y_before[1]
    u_c_before = y_before[2]
    N_p_before = y_before[3]
    m_p_before = y_before[4]
    u_p_before = y_before[5]
    h_p_before = y_before[6]  # 注意：现在是 h_p = c_eff * T_p，不是 T_p
    ns = model.ns
    F_before = y_before[7:7 + ns]
    Y_Al = y_before[7 + ns]
    Y_Al2O3 = y_before[7 + ns + 1]
    lam_i = y_before[7 + ns + 2]
    lam_r = y_before[7 + ns + 3]
    
    # 计算跳跃前的辅助量
    aux_before = model._aux_from_state(y_before)
    Ma_before = aux_before["Ma"]
    R_g = aux_before["R_g"]
    T_c_before = aux_before["T_c"]
    Y_before = aux_before["Y"]
    T_p_before = aux_before["T_p"]  # 从 h_p 反算得到的 T_p
    
    if Ma_before <= 1.0:
        raise ValueError(
            f"预激波马赫数 Ma={Ma_before:.6f} <= 1，不能形成正常激波"
        )
    
    if verbose:
        print(f"\n===== 超声速区激波跳跃 =====")
        print(f"跳跃前: Ma = {Ma_before:.6f}, rho = {rho_c_before:.4f}, "
              f"p = {p_before:.4e}, u = {u_c_before:.4f}, T = {T_c_before:.2f}")
    
    # 构建 Y1_dict（从当前组分质量分数）
    Y1_dict = {}
    for i, name in enumerate(model.species_names):
        Y1_dict[name] = Y_before[i]
    
    # 使用 Rankine-Hugoniot 关系计算激波后的气相状态
    rho_c_after, p_after, u_c_after = compute_post_shock_gas_state(
        model, rho_c_before, p_before, u_c_before,
        T1=T_c_before, Y1_dict=Y1_dict,
        use_iteration=True, tol=1e-7, max_iter=30
    )
    
    # 计算激波后的温度
    T_c_after = p_after / (rho_c_after * R_g)
    
    # 颗粒状态：在激波中假设冻结（颗粒不通过激波）
    # 由于 Y_Al 和 Y_Al2O3 不变，h_p = c_eff * T_p 也不变
    N_p_after = N_p_before
    m_p_after = m_p_before
    u_p_after = u_p_before
    h_p_after = h_p_before  # h_p 保持不变（因为颗粒状态冻结）
    
    # 组分质量通量：F = rho_c * u_c * Y，激波后需要重新计算
    # 由于组分在激波中冻结，Y 不变，所以 F_after = rho_c_after * u_c_after * Y
    F_after = rho_c_after * u_c_after * Y_before
    
    # 固相内部组分不变
    Y_Al_after = Y_Al
    Y_Al2O3_after = Y_Al2O3
    
    # 反应进度变量：在激波中冻结
    lam_i_after = lam_i
    lam_r_after = lam_r
    
    # 验证激波后的 Ma
    a_c_after = np.sqrt(model.gamma * R_g * T_c_after)
    Ma_after = u_c_after / a_c_after
    
    if verbose:
        print(f"跳跃后: Ma = {Ma_after:.6f}, rho = {rho_c_after:.4f}, "
              f"p = {p_after:.4e}, u = {u_c_after:.4f}, T = {T_c_after:.2f}")
        print(f"激波强度: p2/p1 = {p_after/p_before:.4f}, "
              f"rho2/rho1 = {rho_c_after/rho_c_before:.4f}")
    
    # 构建跳跃后的状态向量
    y_after = np.empty_like(y_before)
    y_after[0] = rho_c_after
    y_after[1] = p_after
    y_after[2] = u_c_after
    y_after[3] = N_p_after
    y_after[4] = m_p_after
    y_after[5] = u_p_after
    y_after[6] = h_p_after  # h_p = c_eff * T_p（颗粒状态冻结，h_p 不变）
    y_after[7:7 + ns] = F_after
    y_after[7 + ns] = Y_Al_after
    y_after[7 + ns + 1] = Y_Al2O3_after
    y_after[7 + ns + 2] = lam_i_after
    y_after[7 + ns + 3] = lam_r_after
    
    shock_info = {
        'Ma_before': Ma_before,
        'Ma_after': Ma_after,
        'rho_before': rho_c_before,
        'rho_after': rho_c_after,
        'p_before': p_before,
        'p_after': p_after,
        'u_before': u_c_before,
        'u_after': u_c_after,
        'T_before': T_c_before,
        'T_after': T_c_after,
        'p_ratio': p_after / p_before,
        'rho_ratio': rho_c_after / rho_c_before,
    }
    
    return y_after, shock_info


def integrate_with_shock_jump_to_sonic(
    model, y0_supersonic, x_shock, x_end,
    target_Ma2=0.9999,
    shock_insert_x=None,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True
):
    """
    在超声速区插入激波跳跃，然后继续积分到 Ma^2 = target_Ma2。
    
    参数:
        model: DFDModel 实例
        y0_supersonic: 超声速区的初始状态（Ma > 1）
        x_shock: 激波插入位置
        x_end: 积分终点
        target_Ma2: 目标 Ma^2（默认 0.9999）
        shock_insert_x: 如果为 None，则在 x_shock 处立即插入激波；
                        否则先积分到 shock_insert_x，再插入激波
        atol, rtol, max_step: 积分器参数
        verbose: 是否打印信息
    
    返回:
        sol_before_shock: 激波前的积分解（如果 shock_insert_x 不为 None）
        x_shock_actual: 实际激波位置
        y_shock_before: 激波前状态
        y_shock_after: 激波后状态
        shock_info: 激波信息字典
        sol_after_shock: 激波后的积分解
        x_final: 最终到达 target_Ma2 的位置
        y_final: 最终状态
        num_residual: 最终状态的相对残差
    """
    if verbose:
        print("\n" + "=" * 60)
        print("超声速区激波跳跃并积分到声点")
        print("=" * 60)
    
    # 步骤1：如果需要，先积分到激波插入位置
    if shock_insert_x is not None and shock_insert_x > x_shock:
        if verbose:
            print(f"\n步骤1: 积分到激波插入位置 x = {shock_insert_x:.6e} m...")
        
        sol_before_shock = solve_ivp(
            fun=model.rhs,
            t_span=(x_shock, shock_insert_x),
            y0=y0_supersonic,
            method="BDF",
            atol=atol,
            rtol=rtol,
            max_step=max_step,
        )
        
        if not sol_before_shock.success:
            raise RuntimeError(f"积分到激波位置失败: {sol_before_shock.message}")
        
        y_shock_before = sol_before_shock.y[:, -1]
        x_shock_actual = shock_insert_x
    else:
        sol_before_shock = None
        y_shock_before = y0_supersonic
        x_shock_actual = x_shock
    
    # 验证激波前状态是超声速的
    aux_before = model._aux_from_state(y_shock_before)
    Ma_before_shock = aux_before["Ma"]
    if Ma_before_shock <= 1.0:
        raise ValueError(
            f"激波前马赫数 Ma={Ma_before_shock:.6f} <= 1，不能形成正常激波"
        )
    
    if verbose:
        print(f"\n步骤2: 在 x = {x_shock_actual:.6e} m 处执行激波跳跃...")
        print(f"激波前: Ma = {Ma_before_shock:.6f}")
    
    # 步骤2：执行激波跳跃
    y_shock_after, shock_info = jump_shock_in_supersonic(
        model, y_shock_before, verbose=verbose
    )
    
    # 步骤3：从激波后状态继续积分到 target_Ma2
    if verbose:
        print(f"\n步骤3: 从激波后状态积分到 Ma^2 = {target_Ma2:.6f}...")
    
    # 定义事件：Ma^2 达到 target_Ma2
    def ma2_reaches_target(x, y):
        return model.mach2_minus_target(y, target_Ma2=target_Ma2)
    ma2_reaches_target.terminal = True
    ma2_reaches_target.direction = 0.0
    
    sol_after_shock = solve_ivp(
        fun=model.rhs,
        t_span=(x_shock_actual, x_end),
        y0=y_shock_after,
        method="BDF",
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        events=ma2_reaches_target,
    )
    
    if not sol_after_shock.success:
        raise RuntimeError(f"激波后积分失败: {sol_after_shock.message}")
    
    # 检查是否到达 target_Ma2
    if len(sol_after_shock.t_events[0]) > 0:
        x_final = sol_after_shock.t_events[0][-1]
        y_final = sol_after_shock.y_events[0][-1]
        reached = True
    else:
        x_final = sol_after_shock.t[-1]
        y_final = sol_after_shock.y[:, -1]
        reached = False
        aux_final = model._aux_from_state(y_final)
        Ma_final = aux_final["Ma"]
        if verbose:
            print(f"警告: 未能到达 Ma^2 = {target_Ma2:.6f}，"
                  f"积分到 x = {x_final:.6e} m, Ma = {Ma_final:.6f}")
    
    # 计算从声点跳跃后到最终状态的整个积分过程中的 q_plus_max 和 q_minus_max（用于相对残差）
    # 这包括：1) 从声点跳跃后到激波前的积分（如果有） 2) 激波后的积分
    q_plus_max = 0.0
    q_minus_max = 0.0
    
    # 如果有激波前的积分，也要包含这部分
    if sol_before_shock is not None:
        for i in range(sol_before_shock.y.shape[1]):
            q_plus, q_minus = model.compute_q_plus_minus(sol_before_shock.y[:, i])
            q_plus_max = max(q_plus_max, q_plus)
            q_minus_max = max(q_minus_max, q_minus)
    
    # 激波后的积分
    for i in range(sol_after_shock.y.shape[1]):
        q_plus, q_minus = model.compute_q_plus_minus(sol_after_shock.y[:, i])
        q_plus_max = max(q_plus_max, q_plus)
        q_minus_max = max(q_minus_max, q_minus)
    
    # 计算最终状态的绝对残差和相对残差（第二个声点：激波后再次接近 Ma=1 的位置）
    num_absolute = model.sonic_residual(y_final, relative=False)
    num_residual = model.sonic_residual(y_final, relative=True,
                                       q_plus_max=q_plus_max, q_minus_max=q_minus_max)
    
    aux_final = model._aux_from_state(y_final)
    Ma_final = aux_final["Ma"]
    
    if verbose:
        print(f"\n最终状态（第二个声点）:")
        print(f"  x = {x_final:.6e} m")
        print(f"  Ma = {Ma_final:.6f} (Ma^2 = {Ma_final**2:.6f})")
        print(f"  绝对残差 num = {num_absolute:.6e}")
        print(f"  相对残差 num_rel = {num_residual:.6e}")
        print("=" * 60)
    
    return (sol_before_shock, x_shock_actual, y_shock_before, y_shock_after,
            shock_info, sol_after_shock, x_final, y_final, num_residual, reached)


def scan_shock_insertion_positions(
    model, y0_supersonic, x_start, x_end,
    x_shock_min, x_shock_max, n_scan=20,
    target_Ma2=0.9999,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True
):
    """
    扫描不同的激波插入位置，记录每个位置的残差。
    
    参数:
        model: DFDModel 实例
        y0_supersonic: 超声速区的初始状态（Ma > 1）
        x_start: 起始位置（通常是声点跳跃后的位置）
        x_end: 积分终点
        x_shock_min, x_shock_max: 激波插入位置的扫描范围
        n_scan: 扫描点数
        target_Ma2: 目标 Ma^2（默认 0.9999）
        atol, rtol, max_step: 积分器参数
        verbose: 是否打印信息
    
    返回:
        scan_results: list of dict, 每个元素包含:
            - x_shock: 激波插入位置
            - num_residual: 最终状态的分子残差
            - reached: 是否到达 target_Ma2
            - x_final: 最终位置
            - Ma_final: 最终马赫数
    """
    x_shock_samples = np.linspace(x_shock_min, x_shock_max, n_scan)
    scan_results = []
    
    for k, x_shock in enumerate(x_shock_samples):
        # 跳过头部和尾部（第一个和最后一个位置）
        if k == 0 or k == n_scan - 1:
            if verbose:
                print(f"[scan] x_shock={x_shock:.6e} m ({k+1}/{n_scan}): 跳过（头部/尾部位置）")
            continue
        
        try:
            if verbose:
                print(f"[scan] x_shock={x_shock:.6e} m ({k+1}/{n_scan})...")
            
            # 先积分到激波位置
            sol_before_shock = solve_ivp(
                fun=model.rhs,
                t_span=(x_start, x_shock),
                y0=y0_supersonic,
                method="BDF",
                atol=atol,
                rtol=rtol,
                max_step=max_step,
            )
            
            if not sol_before_shock.success:
                if verbose:
                    print(f"[scan] x_shock={x_shock:.6e}: 积分到激波位置失败: {sol_before_shock.message}")
                scan_results.append({
                    'x_shock': x_shock,
                    'num_residual': np.nan,
                    'reached': False,
                    'x_final': np.nan,
                    'Ma_final': np.nan,
                })
                continue
            
            y_shock_before = sol_before_shock.y[:, -1]
            
            # 验证激波前状态是超声速的
            aux_before = model._aux_from_state(y_shock_before)
            Ma_before_shock = aux_before["Ma"]
            if Ma_before_shock <= 1.0:
                if verbose:
                    print(f"[scan] x_shock={x_shock:.6e}: 激波前 Ma={Ma_before_shock:.6f} <= 1，跳过")
                scan_results.append({
                    'x_shock': x_shock,
                    'num_residual': np.nan,
                    'reached': False,
                    'x_final': x_shock,
                    'Ma_final': Ma_before_shock,
                })
                continue
            
            # 执行激波跳跃
            y_shock_after, shock_info = jump_shock_in_supersonic(
                model, y_shock_before, verbose=False
            )
            
            # 从激波后状态继续积分到 target_Ma2
            def ma2_reaches_target(x, y):
                return model.mach2_minus_target(y, target_Ma2=target_Ma2)
            ma2_reaches_target.terminal = True
            ma2_reaches_target.direction = 0.0
            
            sol_after_shock = solve_ivp(
                fun=model.rhs,
                t_span=(x_shock, x_end),
                y0=y_shock_after,
                method="BDF",
                atol=atol,
                rtol=rtol,
                max_step=max_step,
                events=ma2_reaches_target,
            )
            
            if not sol_after_shock.success:
                if verbose:
                    print(f"[scan] x_shock={x_shock:.6e}: 激波后积分失败: {sol_after_shock.message}")
                scan_results.append({
                    'x_shock': x_shock,
                    'num_residual': np.nan,
                    'reached': False,
                    'x_final': sol_after_shock.t[-1],
                    'Ma_final': np.nan,
                })
                continue
            
            # 检查是否到达 target_Ma2
            if len(sol_after_shock.t_events[0]) > 0:
                x_final = sol_after_shock.t_events[0][-1]
                y_final = sol_after_shock.y_events[0][-1]
                reached = True
            else:
                x_final = sol_after_shock.t[-1]
                y_final = sol_after_shock.y[:, -1]
                reached = False
            
            # 计算从声点跳跃后到最终状态的整个积分过程中的 q_plus_max 和 q_minus_max（用于相对残差）
            # 这包括：1) 从声点跳跃后到激波前的积分 2) 激波后的积分
            q_plus_max = 0.0
            q_minus_max = 0.0
            
            # 激波前的积分（从声点跳跃后到激波位置）
            for i in range(sol_before_shock.y.shape[1]):
                q_plus, q_minus = model.compute_q_plus_minus(sol_before_shock.y[:, i])
                q_plus_max = max(q_plus_max, q_plus)
                q_minus_max = max(q_minus_max, q_minus)
            
            # 激波后的积分
            Ma_max_after_shock = 0.0  # 激波后的最大Ma数
            for i in range(sol_after_shock.y.shape[1]):
                q_plus, q_minus = model.compute_q_plus_minus(sol_after_shock.y[:, i])
                q_plus_max = max(q_plus_max, q_plus)
                q_minus_max = max(q_minus_max, q_minus)
                # 计算并记录最大Ma数
                aux_i = model._aux_from_state(sol_after_shock.y[:, i])
                Ma_max_after_shock = max(Ma_max_after_shock, aux_i["Ma"])
            
            # 计算最终状态的绝对残差和相对残差（第二个声点：激波后再次接近 Ma=1 的位置）
            num_absolute = model.sonic_residual(y_final, relative=False)
            num_residual = model.sonic_residual(y_final, relative=True,
                                               q_plus_max=q_plus_max, q_minus_max=q_minus_max)
            aux_final = model._aux_from_state(y_final)
            Ma_final = aux_final["Ma"]
            
            if verbose:
                print(f"[scan] x_shock={x_shock:.6e}: num={num_absolute:.6e} (2nd sonic), "
                      f"num_rel={num_residual:.6e}, Ma={Ma_final:.6f}, Ma_max_after_shock={Ma_max_after_shock:.6f}, reached={reached}")
            
            scan_results.append({
                'x_shock': x_shock,
                'num_residual': num_residual,
                'reached': reached,
                'x_final': x_final,
                'Ma_final': Ma_final,
            })
            
        except Exception as e:
            if verbose:
                print(f"[scan] x_shock={x_shock:.6e}: 出错 {e}")
            scan_results.append({
                'x_shock': x_shock,
                'num_residual': np.nan,
                'reached': False,
                'x_final': np.nan,
                'Ma_final': np.nan,
            })
    
    return scan_results


def identify_optimal_shock_intervals(scan_results):
    """
    识别有希望的激波插入位置区间（残差局部最小值附近或 reached 状态变化）。
    
    策略：
    1. 寻找 num_residual 的局部最小值（只考虑 reached=True 的结果）
    2. 寻找从 reached=False 到 reached=True 的过渡点（重要：很可能包含最优解）
    
    参数:
        scan_results: scan_shock_insertion_positions 的返回结果
    
    返回:
        promising_intervals: list of (x_shock_left, x_shock_right, reason)
    """
    promising_intervals = []
    n = len(scan_results)
    
    # 提取有效数据
    x_shock_list = [r['x_shock'] for r in scan_results]
    num_residual_list = [r['num_residual'] if (np.isfinite(r['num_residual']) and r.get('reached', False)) else np.nan 
                        for r in scan_results]
    reached_list = [r.get('reached', False) for r in scan_results]
    
    # 策略1: 寻找 num_residual 的局部最小值（只考虑 reached=True 的结果）
    for i in range(1, n - 1):
        if not (np.isfinite(num_residual_list[i-1]) and np.isfinite(num_residual_list[i]) and 
                np.isfinite(num_residual_list[i+1])):
            continue
        
        # 检查是否是局部最小值：中间值小于左右两侧
        if (num_residual_list[i] < num_residual_list[i-1] and 
            num_residual_list[i] < num_residual_list[i+1]):
            # 找到局部最小值，确定搜索区间
            left_idx = max(0, i - 1)
            right_idx = min(n - 1, i + 1)
            
            # 扩展区间以包含更多点
            if left_idx > 0:
                left_idx = left_idx - 1
            if right_idx < n - 1:
                right_idx = right_idx + 1
            
            x_shock_left = x_shock_list[left_idx]
            x_shock_right = x_shock_list[right_idx]
            promising_intervals.append((x_shock_left, x_shock_right, 
                                      f"局部最小值在 x_shock={x_shock_list[i]:.6e} "
                                      f"(num={num_residual_list[i]:.6e})"))
    
    # 策略2: 寻找从 reached=False 到 reached=True 的过渡点（重要：很可能包含最优解）
    window_size = 2  # 扩展窗口大小
    for i in range(n - 1):
        if not reached_list[i] and reached_list[i + 1]:
            # 从无解到有解的过渡：这个过渡区间很可能包含最优解，需要加密搜索
            # 左边界：向左扩展 window_size 个点（如果存在）
            # 右边界：向右扩展 window_size 个点（如果存在）
            left_idx = max(0, i - window_size)
            right_idx = min(n - 1, i + 1 + window_size)
            x_shock_left = x_shock_list[left_idx]
            x_shock_right = x_shock_list[right_idx]
            promising_intervals.append((x_shock_left, x_shock_right, 
                                      f"无解到有解过渡在 x_shock={x_shock_list[i]:.6e}-{x_shock_list[i+1]:.6e}（很可能包含最优解）"))
    
    # 去重和合并重叠区间
    if promising_intervals:
        # 按左端点排序
        promising_intervals.sort(key=lambda x: x[0])
        
        # 合并重叠区间
        merged = []
        current = promising_intervals[0]
        for interval in promising_intervals[1:]:
            if interval[0] <= current[1] * 1.01:  # 允许小的重叠
                # 重叠，合并
                current = (current[0], max(current[1], interval[1]), 
                          f"{current[2]}; {interval[2]}")
            else:
                merged.append(current)
                current = interval
        merged.append(current)
        
        promising_intervals = merged
    
    return promising_intervals


def refine_shock_insertion_position(
    model, y0_supersonic, x_start, x_end,
    x_shock_left, x_shock_right,
    n_refine=11,
    target_Ma2=0.9999,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True
):
    """
    在指定区间内进行加密搜索，寻找最优激波插入位置。
    
    参数:
        model: DFDModel 实例
        y0_supersonic: 超声速区的初始状态
        x_start: 起始位置
        x_end: 积分终点
        x_shock_left, x_shock_right: 激波插入位置的搜索区间
        n_refine: 加密点数
        target_Ma2: 目标 Ma^2
        atol, rtol, max_step: 积分器参数
        verbose: 是否打印信息
    
    返回:
        x_shock_best: 最佳激波插入位置
        num_residual_best: 最佳残差
        result_best: 最佳结果的完整信息（与 integrate_with_shock_jump_to_sonic 返回格式相同）
    """
    if verbose:
        print(f"[refine] 在区间 [{x_shock_left:.6e}, {x_shock_right:.6e}] 内搜索...")
    
    x_shock_refine = np.linspace(x_shock_left, x_shock_right, n_refine)
    num_residual_list = []
    x_shock_valid = []
    reached_list = []
    results_list = []
    
    for x_shock in x_shock_refine:
        try:
            # 先积分到激波位置
            sol_before_shock = solve_ivp(
                fun=model.rhs,
                t_span=(x_start, x_shock),
                y0=y0_supersonic,
                method="BDF",
                atol=atol,
                rtol=rtol,
                max_step=max_step,
            )
            
            if not sol_before_shock.success:
                if verbose:
                    print(f"[refine] x_shock={x_shock:.6e}: 积分到激波位置失败")
                continue
            
            y_shock_before = sol_before_shock.y[:, -1]
            
            # 验证激波前状态是超声速的
            aux_before = model._aux_from_state(y_shock_before)
            Ma_before_shock = aux_before["Ma"]
            if Ma_before_shock <= 1.0:
                if verbose:
                    print(f"[refine] x_shock={x_shock:.6e}: 激波前 Ma={Ma_before_shock:.6f} <= 1，跳过")
                continue
            
            # 执行激波跳跃
            y_shock_after, shock_info = jump_shock_in_supersonic(
                model, y_shock_before, verbose=False
            )
            
            # 从激波后状态继续积分到 target_Ma2
            def ma2_reaches_target(x, y):
                return model.mach2_minus_target(y, target_Ma2=target_Ma2)
            ma2_reaches_target.terminal = True
            ma2_reaches_target.direction = 0.0
            
            sol_after_shock = solve_ivp(
                fun=model.rhs,
                t_span=(x_shock, x_end),
                y0=y_shock_after,
                method="BDF",
                atol=atol,
                rtol=rtol,
                max_step=max_step,
                events=ma2_reaches_target,
            )
            
            if not sol_after_shock.success:
                if verbose:
                    print(f"[refine] x_shock={x_shock:.6e}: 激波后积分失败")
                continue
            
            # 检查是否到达 target_Ma2
            if len(sol_after_shock.t_events[0]) > 0:
                x_final = sol_after_shock.t_events[0][-1]
                y_final = sol_after_shock.y_events[0][-1]
                reached = True
            else:
                x_final = sol_after_shock.t[-1]
                y_final = sol_after_shock.y[:, -1]
                reached = False
            
            # 计算从声点跳跃后到最终状态的整个积分过程中的 q_plus_max 和 q_minus_max（用于相对残差）
            # 这包括：1) 从声点跳跃后到激波前的积分 2) 激波后的积分
            q_plus_max = 0.0
            q_minus_max = 0.0
            
            # 激波前的积分（从声点跳跃后到激波位置）
            for i in range(sol_before_shock.y.shape[1]):
                q_plus, q_minus = model.compute_q_plus_minus(sol_before_shock.y[:, i])
                q_plus_max = max(q_plus_max, q_plus)
                q_minus_max = max(q_minus_max, q_minus)
            
            # 激波后的积分
            for i in range(sol_after_shock.y.shape[1]):
                q_plus, q_minus = model.compute_q_plus_minus(sol_after_shock.y[:, i])
                q_plus_max = max(q_plus_max, q_plus)
                q_minus_max = max(q_minus_max, q_minus)
            
            # 计算最终状态的绝对残差和相对残差（第二个声点：激波后再次接近 Ma=1 的位置）
            num_absolute = model.sonic_residual(y_final, relative=False)
            num_residual = model.sonic_residual(y_final, relative=True,
                                               q_plus_max=q_plus_max, q_minus_max=q_minus_max)
            
            num_residual_list.append(num_residual)
            x_shock_valid.append(x_shock)
            reached_list.append(reached)
            results_list.append((
                sol_before_shock, x_shock, y_shock_before, y_shock_after,
                shock_info, sol_after_shock, x_final, y_final, num_residual, reached
            ))
            
            if verbose:
                aux_final = model._aux_from_state(y_final)
                Ma_final = aux_final["Ma"]
                print(f"[refine] x_shock={x_shock:.6e}: num={num_absolute:.6e} (2nd sonic), "
                      f"num_rel={num_residual:.6e}, Ma={Ma_final:.6f}, reached={reached}")
            
        except Exception as e:
            if verbose:
                print(f"[refine] x_shock={x_shock:.6e}: 出错 {e}")
            continue
    
    if len(x_shock_valid) == 0:
        if verbose:
            print(f"[refine] 区间内没有有效点")
        return None, None, None
    
    # 只考虑 reached=True 的结果
    reached_valid = [r for i, r in enumerate(reached_list) if r]
    if len(reached_valid) == 0:
        if verbose:
            print(f"[refine] 区间内没有 reached=True 的有效点")
        return None, None, None
    
    # 在 reached=True 的结果中寻找最小残差点
    valid_indices = [i for i, r in enumerate(reached_list) if r]
    valid_residuals = [num_residual_list[i] for i in valid_indices]
    best_idx_in_valid = np.argmin([abs(r) for r in valid_residuals])
    best_idx = valid_indices[best_idx_in_valid]
    x_shock_best = x_shock_valid[best_idx]
    num_residual_best = num_residual_list[best_idx]
    result_best = results_list[best_idx]
    
    if verbose:
        print(f"[refine] 最佳结果: x_shock={x_shock_best:.6e}, num={num_residual_best:.6e}")
    
    return x_shock_best, num_residual_best, result_best


def auto_search_optimal_shock_position(
    model, y0_supersonic, x_start, x_end,
    x_shock_min, x_shock_max,
    n_scan=20, n_refine=11,
    target_Ma2=0.9999,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True
):
    """
    自动搜索最优激波插入位置：先粗扫描，再在局部最小值附近加密搜索。
    
    参数:
        model: DFDModel 实例
        y0_supersonic: 超声速区的初始状态
        x_start: 起始位置
        x_end: 积分终点
        x_shock_min, x_shock_max: 激波插入位置的搜索范围
        n_scan: 粗扫描点数
        n_refine: 每个有希望区间内的加密点数
        target_Ma2: 目标 Ma^2
        atol, rtol, max_step: 积分器参数
        verbose: 是否打印信息
    
    返回:
        x_shock_best: 最佳激波插入位置
        num_residual_best: 最佳残差
        result_best: 最佳结果的完整信息
    """
    if verbose:
        print("=" * 60)
        print("第一步：粗扫描激波插入位置...")
        print("=" * 60)
    
    # 第一步：粗扫描
    scan_results = scan_shock_insertion_positions(
        model, y0_supersonic, x_start, x_end,
        x_shock_min, x_shock_max, n_scan=n_scan,
        target_Ma2=target_Ma2,
        atol=atol, rtol=rtol, max_step=max_step,
        verbose=verbose
    )
    
    if verbose:
        print("\n" + "=" * 60)
        print("第二步：识别有希望的区间...")
        print("=" * 60)
    
    # 第二步：识别有希望的区间
    promising_intervals = identify_optimal_shock_intervals(scan_results)
    
    if not promising_intervals:
        if verbose:
            print("未找到有希望的区间，使用扫描结果中的最佳值")
        # 找到扫描结果中的最佳值（只考虑 reached=True 的结果）
        valid_results = [r for r in scan_results if np.isfinite(r['num_residual']) and r.get('reached', False)]
        if not valid_results:
            if verbose:
                print("未找到 reached=True 的有效结果")
            return None, None, None
        
        best_result = min(valid_results, key=lambda r: abs(r['num_residual']))
        x_shock_best = best_result['x_shock']
        num_residual_best = best_result['num_residual']
        
        # 重新计算完整结果
        if verbose:
            print(f"使用最佳扫描结果: x_shock={x_shock_best:.6e}, num={num_residual_best:.6e}")
        
        result_best = integrate_with_shock_jump_to_sonic(
            model, y0_supersonic, x_shock=x_start, x_end=x_end,
            target_Ma2=target_Ma2,
            shock_insert_x=x_shock_best,
            atol=atol, rtol=rtol, max_step=max_step,
            verbose=False
        )
        # result_best 现在包含 reached 信息（最后一个元素）
        
        return x_shock_best, num_residual_best, result_best
    
    if verbose:
        print(f"\n找到 {len(promising_intervals)} 个有希望的区间：")
        for idx, (x_left, x_right, reason) in enumerate(promising_intervals):
            print(f"  区间 {idx+1}: [{x_left:.6e}, {x_right:.6e}] - {reason}")
    
    if verbose:
        print("\n" + "=" * 60)
        print("第三步：在识别出的区间内进行加密搜索...")
        print("=" * 60)
    
    # 第三步：在每个有希望的区间内加密搜索
    x_shock_best = None
    num_residual_best = np.inf
    result_best = None
    
    for idx, (x_shock_left, x_shock_right, reason) in enumerate(promising_intervals):
        if verbose:
            print(f"\n--- 处理区间 {idx+1}: [{x_shock_left:.6e}, {x_shock_right:.6e}] ---")
        
        x_shock_refined, num_residual_refined, result_refined = refine_shock_insertion_position(
            model, y0_supersonic, x_start, x_end,
            x_shock_left, x_shock_right, n_refine=n_refine,
            target_Ma2=target_Ma2,
            atol=atol, rtol=rtol, max_step=max_step,
            verbose=verbose
        )
        
        if x_shock_refined is not None and abs(num_residual_refined) < abs(num_residual_best):
            x_shock_best = x_shock_refined
            num_residual_best = num_residual_refined
            result_best = result_refined
    
    if verbose:
        print("\n" + "=" * 60)
        print("搜索完成")
        print("=" * 60)
        if x_shock_best is not None:
            print(f"最佳激波插入位置: x_shock = {x_shock_best:.6e} m")
            print(f"最佳残差: num_rel = {num_residual_best:.6e}")
        else:
            print("未找到有效的最佳位置")
    
    return x_shock_best, num_residual_best, result_best


def jump_through_sonic_point(
    model,
    u1_CJ,
    rho1, p1,
    N_p1, m_p1, u_p1, T_p1,
    Y1_dict,
    x_end=2.0,
    target_Ma2_before=0.9999,  # 跳跃前的目标 Ma^2
    target_Ma_after=1.001,     # 跳跃后的目标 Ma
    Ma_threshold=1.001,         # 监控阈值
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True,
    insert_shock_in_supersonic=False,  # 是否在超声速区插入激波
    shock_insert_x=None,  # 激波插入位置（如果为 None，则在声点跳跃后立即插入）
    target_Ma2_final=0.9999,  # 激波后积分的目标 Ma^2
    auto_search_shock_position=False,  # 是否自动搜索最优激波插入位置
    x_shock_min=None,  # 激波插入位置搜索范围的最小值
    x_shock_max=None,  # 激波插入位置搜索范围的最大值
    n_scan_shock=20,  # 激波位置扫描点数
    n_refine_shock=11,  # 激波位置加密点数
):
    """
    主函数：从给定的波速开始，积分到声点，执行跳跃，然后继续积分。
    可选：在超声速区插入激波跳跃，然后积分到 target_Ma2_final。
    
    参数:
        model: DFDModel 实例
        u1_CJ: 正则稳态波速 [m/s]（从 shooting 方法获得）
        rho1, p1: 波前气相密度和压力
        N_p1, m_p1, u_p1, T_p1: 波前颗粒状态
        Y1_dict: 波前气相组分质量分数字典
        x_end: 跳跃后的积分终点
        target_Ma2_before: 跳跃前的目标 Ma^2（默认 0.9999）
        target_Ma_after: 跳跃后的目标 Ma（默认 1.001）
        Ma_threshold: 监控阈值，如果 Ma 回到此值以下就打印
        atol, rtol, max_step: 积分器参数
        verbose: 是否打印详细信息
        insert_shock_in_supersonic: 是否在超声速区插入激波跳跃（默认 False）
        shock_insert_x: 激波插入位置（如果为 None，则在声点跳跃后立即插入）
        target_Ma2_final: 激波后积分的目标 Ma^2（默认 0.9999）
        auto_search_shock_position: 是否自动搜索最优激波插入位置（默认 False）
            当启用时，会先执行不插入激波的积分，找到 Ma 回到 1 的位置，
            然后在声点跳跃位置和 Ma 回到 1 的位置之间搜索最优激波插入位置
        x_shock_min: 激波插入位置搜索范围的最小值（如果为 None，则从声点位置开始）
        x_shock_max: 激波插入位置搜索范围的最大值（如果为 None，则自动找到 Ma 回到 1 的位置）
        n_scan_shock: 激波位置扫描点数（默认 20）
        n_refine_shock: 激波位置加密点数（默认 11）
    
    返回:
        sol_before: 跳跃前的积分解
        x_sonic: 声点位置
        y_sonic_before: 声点处跳跃前的状态
        y_sonic_after: 声点处跳跃后的状态
        jump_info: 跳跃信息字典
        sol_after: 跳跃后的积分解（如果 insert_shock_in_supersonic=False）
        或者：
        (sol_before_shock, x_shock_actual, y_shock_before, y_shock_after,
         shock_info, sol_after_shock, x_final, y_final, num_residual, reached)
        如果 insert_shock_in_supersonic=True
    """
    if verbose:
        print("=" * 60)
        print("声速点跳跃计算")
        print("=" * 60)
        print(f"输入波速 u1_CJ = {u1_CJ:.6f} m/s")
    
    # 步骤1：从波速 u1_CJ 开始，积分到声点附近
    if verbose:
        print("\n步骤1: 积分到声点附近...")
    
    # 设置当前波速为 u_CJ_for_wall（用于壁面项计算）
    model.u_CJ_for_wall = u1_CJ
    u_p1_local = u1_CJ  # 激波系下颗粒速度等于气相速度
    y0 = make_post_shock_initial_state(
        model, rho1, p1, u1_CJ,
        N_p1, m_p1, u_p1_local, T_p1,
        Y1_dict
    )
    
    sol_before, x_sonic, y_sonic_before, reached, _, _ = integrate_to_sonic(
        model, y0, x_start=0.0, x_end=x_end,
        target_Ma2=target_Ma2_before,
        atol=atol, rtol=rtol, max_step=max_step
    )
    
    if not sol_before.success:
        raise RuntimeError(f"积分失败: {sol_before.message}")
    if not reached:
        raise RuntimeError(
            f"未能到达声点（Ma^2 = {target_Ma2_before:g}），"
            f"积分到 x = {sol_before.t[-1]:.6e} m"
        )
    
    aux_sonic = model._aux_from_state(y_sonic_before)
    Ma_sonic = aux_sonic["Ma"]
    
    if verbose:
        print(f"到达声点: x = {x_sonic:.6e} m, Ma = {Ma_sonic:.6f}")
    
    # 步骤2：在声点处执行跳跃
    if verbose:
        print("\n步骤2: 在声点处执行跳跃...")
    
    y_sonic_after, jump_info = jump_sonic_point(
        model, y_sonic_before,
        target_Ma_after=target_Ma_after,
        verbose=verbose
    )
    
    # 步骤3：从跳跃后的状态继续积分
    if insert_shock_in_supersonic:
        # 在超声速区插入激波跳跃，然后积分到 target_Ma2_final
        if auto_search_shock_position:
            # 自动搜索最优激波插入位置
            if verbose:
                print("\n步骤3a: 先执行不插入激波的积分，找到 Ma 回到 1 的位置...")
            
            # 先执行不插入激波的积分，找到 Ma 回到 1 的位置
            def ma_returns_to_one(x, y):
                aux = model._aux_from_state(y)
                Ma = aux["Ma"]
                return Ma - 1.0
            ma_returns_to_one.terminal = True
            ma_returns_to_one.direction = -1.0  # 只检测从大到小的穿越
            
            sol_no_shock = solve_ivp(
                fun=model.rhs,
                t_span=(x_sonic, x_end),
                y0=y_sonic_after,
                method="BDF",
                atol=atol,
                rtol=rtol,
                max_step=max_step,
                events=ma_returns_to_one,
            )
            
            if not sol_no_shock.success:
                raise RuntimeError(f"不插入激波的积分失败: {sol_no_shock.message}")
            
            # 检查是否检测到 Ma 回到 1 的事件
            if len(sol_no_shock.t_events[0]) > 0:
                x_ma_returns_to_one = sol_no_shock.t_events[0][0]
                y_ma_returns_to_one = sol_no_shock.y_events[0][0]
                aux_ma_one = model._aux_from_state(y_ma_returns_to_one)
                Ma_at_one = aux_ma_one["Ma"]
                
                if verbose:
                    print(f"  检测到 Ma 回到 1: x = {x_ma_returns_to_one:.6e} m, Ma = {Ma_at_one:.6f}")
                
                # 确定搜索范围：从声点位置到 Ma 回到 1 的位置
                if x_shock_min is None:
                    x_shock_min = x_sonic
                if x_shock_max is None:
                    x_shock_max = x_ma_returns_to_one
                else:
                    # 如果用户指定了 x_shock_max，确保不超过 Ma 回到 1 的位置
                    x_shock_max = min(x_shock_max, x_ma_returns_to_one)
            else:
                # 如果没有检测到 Ma 回到 1，跳过激波插入步骤
                x_ma_returns_to_one = sol_no_shock.t[-1]
                aux_end = model._aux_from_state(sol_no_shock.y[:, -1])
                Ma_end = aux_end["Ma"]
                
                if verbose:
                    print(f"  警告: 在积分区间内 Ma 未回到 1，积分到 x = {x_ma_returns_to_one:.6e} m, Ma = {Ma_end:.6f}")
                    print(f"  跳过激波插入步骤，直接返回不插入激波的积分结果")
                
                # 返回不插入激波的结果（使用 sol_after 格式）
                if verbose:
                    print("\n" + "=" * 60)
                    print("计算完成（未插入激波，因为 Ma 未回到 1）")
                    print("=" * 60)
                
                # 返回格式与 insert_shock_in_supersonic=False 时相同
                return sol_before, x_sonic, y_sonic_before, y_sonic_after, jump_info, sol_no_shock
            
            # 只有在检测到 Ma 回到 1 时才执行激波搜索
            if verbose:
                print(f"\n步骤3b: 在区间 [{x_shock_min:.6e}, {x_shock_max:.6e}] 内自动搜索最优激波插入位置...")
            
            x_shock_best, num_residual_best, result_best = auto_search_optimal_shock_position(
                model, y_sonic_after, x_start=x_sonic, x_end=x_end,
                x_shock_min=x_shock_min, x_shock_max=x_shock_max,
                n_scan=n_scan_shock, n_refine=n_refine_shock,
                target_Ma2=target_Ma2_final,
                atol=atol, rtol=rtol, max_step=max_step,
                verbose=verbose
            )
            
            if x_shock_best is None:
                raise RuntimeError("自动搜索未找到有效的激波插入位置")
            
            (sol_before_shock, x_shock_actual, y_shock_before, y_shock_after,
             shock_info, sol_after_shock, x_final, y_final, num_residual, reached) = result_best
            
            if verbose:
                print("\n" + "=" * 60)
                print("计算完成（包含自动搜索的激波跳跃）")
                print("=" * 60)
                print(f"最优激波位置: x_shock = {x_shock_actual:.6e} m")
                print(f"最优残差: num_rel = {num_residual:.6e}")
        else:
            # 使用指定的激波插入位置
            if verbose:
                print("\n步骤3: 在超声速区插入激波跳跃...")
            
            if shock_insert_x is None:
                shock_insert_x = x_sonic  # 在声点跳跃后立即插入激波
            
            (sol_before_shock, x_shock_actual, y_shock_before, y_shock_after,
             shock_info, sol_after_shock, x_final, y_final, num_residual, reached) = \
                integrate_with_shock_jump_to_sonic(
                    model, y_sonic_after, x_shock=x_sonic, x_end=x_end,
                    target_Ma2=target_Ma2_final,
                    shock_insert_x=shock_insert_x,
                    atol=atol, rtol=rtol, max_step=max_step,
                    verbose=verbose
                )
            
            if verbose:
                print("\n" + "=" * 60)
                print("计算完成（包含激波跳跃）")
                print("=" * 60)
        
        return (sol_before, x_sonic, y_sonic_before, y_sonic_after, jump_info,
                sol_before_shock, x_shock_actual, y_shock_before, y_shock_after,
                shock_info, sol_after_shock, x_final, y_final, num_residual, reached)
    else:
        # 原来的逻辑：只继续积分，监控 Ma
        if verbose:
            print("\n步骤3: 从跳跃后状态继续积分...")
        
        sol_after = integrate_after_jump(
            model, y_sonic_after, x_start=x_sonic, x_end=x_end,
            Ma_threshold=Ma_threshold,
            atol=atol, rtol=rtol, max_step=max_step,
            verbose=verbose
        )
        
        if verbose:
            print("\n" + "=" * 60)
            print("计算完成")
            print("=" * 60)
        
        return sol_before, x_sonic, y_sonic_before, y_sonic_after, jump_info, sol_after


def diagnose_shock_at_position(
    model,
    u1_CJ,
    rho1, p1,
    N_p1, m_p1, u_p1, T_p1,
    Y1_dict,
    x_shock_manual,  # 手动指定的激波插入位置
    x_end=2.0,
    target_Ma2_before=0.9999,
    target_Ma_after=1.001,
    target_Ma2_final=0.9999,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True,
):
    """
    诊断接口：在手动指定的位置插入激波，并输出详细的诊断信息。
    
    参数:
        model: DFDModel 实例
        u1_CJ: 正则稳态波速 [m/s]
        rho1, p1: 波前气相密度和压力
        N_p1, m_p1, u_p1, T_p1: 波前颗粒状态
        Y1_dict: 波前气相组分质量分数字典
        x_shock_manual: 手动指定的激波插入位置 [m]
        x_end: 积分终点
        target_Ma2_before: 跳跃前的目标 Ma^2（默认 0.9999）
        target_Ma_after: 跳跃后的目标 Ma（默认 1.001）
        target_Ma2_final: 激波后积分的目标 Ma^2（默认 0.9999）
        atol, rtol, max_step: 积分器参数
        verbose: 是否打印详细信息
    
    返回:
        diagnostic_info: 包含所有诊断信息的字典
    """
    if verbose:
        print("=" * 60)
        print("激波位置诊断接口")
        print("=" * 60)
        print(f"输入波速 u1_CJ = {u1_CJ:.6f} m/s")
        print(f"手动指定激波位置 x_shock = {x_shock_manual:.6e} m")
    
    # 步骤1：积分到声点
    if verbose:
        print("\n步骤1: 积分到声点附近...")
    
    # 设置当前波速为 u_CJ_for_wall（用于壁面项计算）
    model.u_CJ_for_wall = u1_CJ
    u_p1_local = u1_CJ
    y0 = make_post_shock_initial_state(
        model, rho1, p1, u1_CJ,
        N_p1, m_p1, u_p1_local, T_p1,
        Y1_dict
    )
    
    sol_before, x_sonic, y_sonic_before, reached, _, _ = integrate_to_sonic(
        model, y0, x_start=0.0, x_end=x_end,
        target_Ma2=target_Ma2_before,
        atol=atol, rtol=rtol, max_step=max_step
    )
    
    if not sol_before.success:
        raise RuntimeError(f"积分失败: {sol_before.message}")
    if not reached:
        raise RuntimeError(
            f"未能到达声点（Ma^2 = {target_Ma2_before:g}），"
            f"积分到 x = {sol_before.t[-1]:.6e} m"
        )
    
    aux_sonic = model._aux_from_state(y_sonic_before)
    Ma_sonic = aux_sonic["Ma"]
    
    if verbose:
        print(f"到达声点: x = {x_sonic:.6e} m, Ma = {Ma_sonic:.6f}")
    
    # 步骤2：在声点处执行跳跃
    if verbose:
        print("\n步骤2: 在声点处执行跳跃...")
    
    y_sonic_after, jump_info = jump_sonic_point(
        model, y_sonic_before,
        target_Ma_after=target_Ma_after,
        verbose=verbose
    )
    
    # 验证激波位置是否在有效范围内
    if x_shock_manual < x_sonic:
        raise ValueError(
            f"激波位置 x_shock={x_shock_manual:.6e} m 必须在声点位置 x_sonic={x_sonic:.6e} m 之后"
        )
    
    # 步骤3：从声点跳跃后积分到指定的激波位置
    if verbose:
        print(f"\n步骤3: 从声点跳跃后积分到激波位置 x = {x_shock_manual:.6e} m...")
    
    sol_before_shock = solve_ivp(
        fun=model.rhs,
        t_span=(x_sonic, x_shock_manual),
        y0=y_sonic_after,
        method="BDF",
        atol=atol,
        rtol=rtol,
        max_step=max_step,
    )
    
    if not sol_before_shock.success:
        raise RuntimeError(f"积分到激波位置失败: {sol_before_shock.message}")
    
    y_shock_before = sol_before_shock.y[:, -1]
    
    # 验证激波前状态
    aux_before = model._aux_from_state(y_shock_before)
    Ma_before_shock = aux_before["Ma"]
    
    if Ma_before_shock <= 1.0:
        raise ValueError(
            f"激波前马赫数 Ma={Ma_before_shock:.6f} <= 1，不能形成正常激波"
        )
    
    if verbose:
        print(f"激波前状态: x = {x_shock_manual:.6e} m, Ma = {Ma_before_shock:.6f}")
        print(f"  气相: rho = {aux_before['rho_c']:.4f} kg/m³, "
              f"p = {aux_before['p']:.4e} Pa, "
              f"u = {aux_before['u_c']:.4f} m/s, T = {aux_before['T_c']:.2f} K")
        print(f"  颗粒: N_p = {aux_before['N_p']:.4e} 1/m³, "
              f"m_p = {aux_before['m_p']:.4e} kg, "
              f"u_p = {aux_before['u_p']:.4f} m/s, T_p = {aux_before['T_p']:.2f} K")
        print(f"  粒径: d_p = {aux_before['d_p']:.6e} m ({aux_before['d_p']*1e6:.2f} μm)")
        if model.i_O2 is not None:
            print(f"  O2质量分数: Y_O2 = {aux_before['Y'][model.i_O2]:.6f}")
    
    # 步骤4：执行激波跳跃
    if verbose:
        print("\n步骤4: 在指定位置执行激波跳跃...")
    
    y_shock_after, shock_info = jump_shock_in_supersonic(
        model, y_shock_before, verbose=verbose
    )
    
    aux_after = model._aux_from_state(y_shock_after)
    Ma_after_shock = aux_after["Ma"]
    
    if verbose:
        print(f"激波后状态: Ma = {Ma_after_shock:.6f}")
        print(f"  气相: rho = {aux_after['rho_c']:.4f} kg/m³, "
              f"p = {aux_after['p']:.4e} Pa, "
              f"u = {aux_after['u_c']:.4f} m/s, T = {aux_after['T_c']:.2f} K")
        print(f"  颗粒: N_p = {aux_after['N_p']:.4e} 1/m³, "
              f"m_p = {aux_after['m_p']:.4e} kg, "
              f"u_p = {aux_after['u_p']:.4f} m/s, T_p = {aux_after['T_p']:.2f} K")
        print(f"  粒径: d_p = {aux_after['d_p']:.6e} m ({aux_after['d_p']*1e6:.2f} μm)")
        if model.i_O2 is not None:
            print(f"  O2质量分数: Y_O2 = {aux_after['Y'][model.i_O2]:.6f}")
    
    # 步骤5：从激波后状态继续积分到 target_Ma2
    if verbose:
        print(f"\n步骤5: 从激波后状态积分到 Ma^2 = {target_Ma2_final:.6f}...")
    
    def ma2_reaches_target(x, y):
        return model.mach2_minus_target(y, target_Ma2=target_Ma2_final)
    ma2_reaches_target.terminal = True
    ma2_reaches_target.direction = 0.0
    
    sol_after_shock = solve_ivp(
        fun=model.rhs,
        t_span=(x_shock_manual, x_end),
        y0=y_shock_after,
        method="BDF",
        atol=atol,
        rtol=rtol,
        max_step=max_step,
        events=ma2_reaches_target,
    )
    
    if not sol_after_shock.success:
        raise RuntimeError(f"激波后积分失败: {sol_after_shock.message}")
    
    # 检查是否到达 target_Ma2
    if len(sol_after_shock.t_events[0]) > 0:
        x_final = sol_after_shock.t_events[0][-1]
        y_final = sol_after_shock.y_events[0][-1]
        reached = True
    else:
        x_final = sol_after_shock.t[-1]
        y_final = sol_after_shock.y[:, -1]
        reached = False
        aux_final = model._aux_from_state(y_final)
        Ma_final = aux_final["Ma"]
        if verbose:
            print(f"警告: 未能到达 Ma^2 = {target_Ma2_final:.6f}，"
                  f"积分到 x = {x_final:.6e} m, Ma = {Ma_final:.6f}")
    
    # 计算积分过程中的 q_plus_max 和 q_minus_max（用于相对残差）
    q_plus_max = 0.0
    q_minus_max = 0.0
    
    # 激波前的积分
    for i in range(sol_before_shock.y.shape[1]):
        q_plus, q_minus = model.compute_q_plus_minus(sol_before_shock.y[:, i])
        q_plus_max = max(q_plus_max, q_plus)
        q_minus_max = max(q_minus_max, q_minus)
    
    # 激波后的积分
    for i in range(sol_after_shock.y.shape[1]):
        q_plus, q_minus = model.compute_q_plus_minus(sol_after_shock.y[:, i])
        q_plus_max = max(q_plus_max, q_plus)
        q_minus_max = max(q_minus_max, q_minus)
    
    # 计算最终状态的绝对残差和相对残差（第二个声点：激波后再次接近 Ma=1 的位置）
    num_absolute = model.sonic_residual(y_final, relative=False)
    num_residual = model.sonic_residual(y_final, relative=True,
                                       q_plus_max=q_plus_max, q_minus_max=q_minus_max)
    
    aux_final = model._aux_from_state(y_final)
    Ma_final = aux_final["Ma"]
    
    if verbose:
        print(f"\n最终状态（第二个声点）:")
        print(f"  x = {x_final:.6e} m")
        print(f"  Ma = {Ma_final:.6f} (Ma^2 = {Ma_final**2:.6f})")
        print(f"  绝对残差 num = {num_absolute:.6e}")
        print(f"  相对残差 num_rel = {num_residual:.6e}")
        print(f"  气相: rho = {aux_final['rho_c']:.4f} kg/m³, "
              f"p = {aux_final['p']:.4e} Pa, "
              f"u = {aux_final['u_c']:.4f} m/s, T = {aux_final['T_c']:.2f} K")
        print(f"  颗粒: N_p = {aux_final['N_p']:.4e} 1/m³, "
              f"m_p = {aux_final['m_p']:.4e} kg, "
              f"u_p = {aux_final['u_p']:.4f} m/s, T_p = {aux_final['T_p']:.2f} K")
        print(f"  粒径: d_p = {aux_final['d_p']:.6e} m ({aux_final['d_p']*1e6:.2f} μm)")
        if model.i_O2 is not None:
            print(f"  O2质量分数: Y_O2 = {aux_final['Y'][model.i_O2]:.6f}")
        print("=" * 60)
    
    # 构建诊断信息字典
    diagnostic_info = {
        'x_sonic': x_sonic,
        'x_shock': x_shock_manual,
        'x_final': x_final,
        'reached_target': reached,
        'sonic_before': {
            'Ma': Ma_sonic,
            'rho': aux_sonic['rho_c'],
            'p': aux_sonic['p'],
            'u': aux_sonic['u_c'],
            'T': aux_sonic['T_c'],
        },
        'shock_before': {
            'Ma': Ma_before_shock,
            'rho': aux_before['rho_c'],
            'p': aux_before['p'],
            'u': aux_before['u_c'],
            'T': aux_before['T_c'],
            'd_p': aux_before['d_p'],
            'Y_O2': aux_before['Y'][model.i_O2] if model.i_O2 is not None else None,
        },
        'shock_after': {
            'Ma': Ma_after_shock,
            'rho': aux_after['rho_c'],
            'p': aux_after['p'],
            'u': aux_after['u_c'],
            'T': aux_after['T_c'],
            'd_p': aux_after['d_p'],
            'Y_O2': aux_after['Y'][model.i_O2] if model.i_O2 is not None else None,
        },
        'final': {
            'Ma': Ma_final,
            'rho': aux_final['rho_c'],
            'p': aux_final['p'],
            'u': aux_final['u_c'],
            'T': aux_final['T_c'],
            'd_p': aux_final['d_p'],
            'Y_O2': aux_final['Y'][model.i_O2] if model.i_O2 is not None else None,
        },
        'num_residual': num_residual,
        'shock_info': shock_info,
        'jump_info': jump_info,
        'solutions': {
            'sol_before': sol_before,
            'sol_before_shock': sol_before_shock,
            'sol_after_shock': sol_after_shock,
        },
    }
    
    # 绘制 Ma 数图
    if verbose:
        print("\n正在绘制诊断模式的 Ma 数图...")
    
    # 从声点跳跃前的解中提取 Ma
    Ma_before_sonic = []
    x_before_sonic = sol_before.t
    for i in range(len(x_before_sonic)):
        aux = model._aux_from_state(sol_before.y[:, i])
        Ma_before_sonic.append(aux["Ma"])
    Ma_before_sonic = np.array(Ma_before_sonic)
    
    # 从激波前的解中提取 Ma
    Ma_before_shock = []
    x_before_shock = sol_before_shock.t
    for i in range(len(x_before_shock)):
        aux = model._aux_from_state(sol_before_shock.y[:, i])
        Ma_before_shock.append(aux["Ma"])
    Ma_before_shock = np.array(Ma_before_shock)
    
    # 从激波后的解中提取 Ma
    Ma_after_shock = []
    x_after_shock = sol_after_shock.t
    for i in range(len(x_after_shock)):
        aux = model._aux_from_state(sol_after_shock.y[:, i])
        Ma_after_shock.append(aux["Ma"])
    Ma_after_shock = np.array(Ma_after_shock)
    
    # 绘制图形
    plt.figure(figsize=(12, 7))
    plt.plot(x_before_sonic, Ma_before_sonic, 'b-', linewidth=2, label='Before sonic jump (Ma < 1)')
    plt.plot(x_before_shock, Ma_before_shock, 'r-', linewidth=2, label='After sonic jump, before shock (Ma > 1)')
    plt.plot(x_after_shock, Ma_after_shock, 'g-', linewidth=2, label='After shock jump (Ma < 1)')
    
    # 标记声速点
    aux_sonic_before = model._aux_from_state(y_sonic_before)
    Ma_sonic_before = aux_sonic_before["Ma"]
    aux_sonic_after = model._aux_from_state(y_sonic_after)
    Ma_sonic_after = aux_sonic_after["Ma"]
    
    plt.plot(x_sonic, Ma_sonic_before, 'go', markersize=10, 
            label=f'Sonic point (before jump, Ma={Ma_sonic_before:.4f})')
    plt.plot(x_sonic, Ma_sonic_after, 'mo', markersize=10, 
            label=f'Sonic point (after jump, Ma={Ma_sonic_after:.4f})')
    
    # 标记激波位置（使用之前计算的标量值）
    Ma_shock_before_scalar = aux_before["Ma"]  # 激波前的 Ma（标量）
    Ma_shock_after_scalar = aux_after["Ma"]    # 激波后的 Ma（标量）
    
    plt.plot(x_shock_manual, Ma_shock_before_scalar, 'rs', markersize=10, 
            label=f'Shock (before, Ma={Ma_shock_before_scalar:.4f})')
    plt.plot(x_shock_manual, Ma_shock_after_scalar, 'gs', markersize=10, 
            label=f'Shock (after, Ma={Ma_shock_after_scalar:.4f})')
    
    # 标记最终点
    plt.plot(x_final, Ma_final, 'k*', markersize=15, 
            label=f'Final (Ma={Ma_final:.4f}, num_rel={num_residual:.2e})')
    
    # 添加 Ma=1 参考线
    plt.axhline(y=1.0, color='k', linestyle='--', linewidth=1, alpha=0.5, label='Ma = 1')
    
    plt.xlabel('position x [m]', fontsize=12)
    plt.ylabel('Ma', fontsize=12)
    plt.title(f'Diagnostic Mode: Shock at x = {x_shock_manual:.6e} m', fontsize=14)
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片（使用简化的文件名）
    x_shock_str = f"{x_shock_manual:.6f}".replace('.', 'p')  # 例如 0.020000 -> 0p020000
    filename = f'Ma_profile_diagnostic_x{x_shock_str}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    if verbose:
        print(f"诊断模式 Ma 数图已保存为 '{filename}'")
    
    # 显示图片
    plt.show()
    
    # 绘制温度图
    if verbose:
        print("\n正在绘制诊断模式的温度图...")
    
    # 从声点跳跃前的解中提取温度
    T_c_before_sonic = []
    T_p_before_sonic = []
    for i in range(len(x_before_sonic)):
        aux = model._aux_from_state(sol_before.y[:, i])
        T_c_before_sonic.append(aux["T_c"])
        T_p_before_sonic.append(aux["T_p"])
    T_c_before_sonic = np.array(T_c_before_sonic)
    T_p_before_sonic = np.array(T_p_before_sonic)
    
    # 从激波前的解中提取温度
    T_c_before_shock = []
    T_p_before_shock = []
    for i in range(len(x_before_shock)):
        aux = model._aux_from_state(sol_before_shock.y[:, i])
        T_c_before_shock.append(aux["T_c"])
        T_p_before_shock.append(aux["T_p"])
    T_c_before_shock = np.array(T_c_before_shock)
    T_p_before_shock = np.array(T_p_before_shock)
    
    # 从激波后的解中提取温度
    T_c_after_shock = []
    T_p_after_shock = []
    for i in range(len(x_after_shock)):
        aux = model._aux_from_state(sol_after_shock.y[:, i])
        T_c_after_shock.append(aux["T_c"])
        T_p_after_shock.append(aux["T_p"])
    T_c_after_shock = np.array(T_c_after_shock)
    T_p_after_shock = np.array(T_p_after_shock)
    
    # 绘制温度图
    plt.figure(figsize=(12, 7))
    
    # 气相温度
    plt.plot(x_before_sonic, T_c_before_sonic, 'b-', linewidth=2, label='Gas T_c (before sonic jump)')
    plt.plot(x_before_shock, T_c_before_shock, 'r-', linewidth=2, label='Gas T_c (after sonic jump, before shock)')
    plt.plot(x_after_shock, T_c_after_shock, 'g-', linewidth=2, label='Gas T_c (after shock jump)')
    
    # 颗粒温度
    plt.plot(x_before_sonic, T_p_before_sonic, 'b--', linewidth=2, label='Particle T_p (before sonic jump)')
    plt.plot(x_before_shock, T_p_before_shock, 'r--', linewidth=2, label='Particle T_p (after sonic jump, before shock)')
    plt.plot(x_after_shock, T_p_after_shock, 'g--', linewidth=2, label='Particle T_p (after shock jump)')
    
    # 标记声速点
    aux_sonic_before = model._aux_from_state(y_sonic_before)
    T_c_sonic_before = aux_sonic_before["T_c"]
    T_p_sonic_before = aux_sonic_before["T_p"]
    aux_sonic_after = model._aux_from_state(y_sonic_after)
    T_c_sonic_after = aux_sonic_after["T_c"]
    T_p_sonic_after = aux_sonic_after["T_p"]
    
    plt.plot(x_sonic, T_c_sonic_before, 'bo', markersize=8, label=f'Sonic point T_c (before jump)')
    plt.plot(x_sonic, T_p_sonic_before, 'bs', markersize=8, label=f'Sonic point T_p (before jump)')
    plt.plot(x_sonic, T_c_sonic_after, 'mo', markersize=8, label=f'Sonic point T_c (after jump)')
    plt.plot(x_sonic, T_p_sonic_after, 'ms', markersize=8, label=f'Sonic point T_p (after jump)')
    
    # 标记激波位置
    T_c_shock_before = aux_before["T_c"]
    T_p_shock_before = aux_before["T_p"]
    T_c_shock_after = aux_after["T_c"]
    T_p_shock_after = aux_after["T_p"]
    
    plt.plot(x_shock_manual, T_c_shock_before, 'ro', markersize=8, label=f'Shock T_c (before)')
    plt.plot(x_shock_manual, T_p_shock_before, 'rs', markersize=8, label=f'Shock T_p (before)')
    plt.plot(x_shock_manual, T_c_shock_after, 'go', markersize=8, label=f'Shock T_c (after)')
    plt.plot(x_shock_manual, T_p_shock_after, 'gs', markersize=8, label=f'Shock T_p (after)')
    
    # 标记最终点
    T_c_final = aux_final["T_c"]
    T_p_final = aux_final["T_p"]
    plt.plot(x_final, T_c_final, 'k*', markersize=15, label=f'Final T_c')
    plt.plot(x_final, T_p_final, 'k+', markersize=15, label=f'Final T_p')
    
    plt.xlabel('position x [m]', fontsize=12)
    plt.ylabel('Temperature T [K]', fontsize=12)
    plt.title(f'Diagnostic Mode: Temperature Profile (Shock at x = {x_shock_manual:.6e} m)', fontsize=14)
    plt.legend(loc='best', fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    filename_temp = f'Temperature_profile_diagnostic_x{x_shock_str}.png'
    plt.savefig(filename_temp, dpi=300, bbox_inches='tight')
    if verbose:
        print(f"诊断模式温度图已保存为 '{filename_temp}'")
    
    # 显示图片
    plt.show()
    
    return diagnostic_info


# ----------------------------------------------------------------------
# 示例用法
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # 示例：使用与 mainfunction.py 相同的参数
    d_p0_input = 2.e-6
    phi_Al_input = 0.6
    phi_H2_input = 0.6
    X_O2_ox_input = 0.21
    p1 = 1.0e5
    T1 = 300.0
    u_p1 = 0.0
    rho_Al = 2700.0
    rho_Al2O3 = 4000.0
    
    # 构造模型
    # T_ignition: 颗粒点火温度阈值 [K]
    # 如果 T_p < T_ignition，则 M = 0（反应关闭）
    # 设置为 None 表示不启用点火温度阈值
    T_ignition = None  # 例如：T_ignition = 1000.0  # 1000 K 点火温度
    
    # Al 和 Al2O3 的比热 [J/(kg·K)]
    # 注意：Al 的比热约为 888.89 J/(kg·K)，Al2O3 的比热约为 770-880 J/(kg·K)
    # 可以根据实际需要调整这些值
    c_Al = 888.89  # Al 的比热
    c_Al2O3 = 770.0  # Al2O3 的比热（可根据实际值调整）
    
    # ================== 管壁损失参数（可选） ==================
    # lambda_w: 壁面摩擦/换热系数 [1/m]，0 则关闭（默认）
    # T0_wall: 壁面参考温度 [K]
    # u_CJ_for_wall: 壁面项使用的波速 [m/s]，如果为 None，则使用局部速度
    lambda_w = 0.0        # 默认关闭管壁损失
    T0_wall = 300.0       # 壁面参考温度
    u_CJ_for_wall = None  # 壁面项使用的波速（需在射击得到后设置）
    
    model = DFDModel(
        mech="h2o2.yaml",
        gamma=1.29,
        # ====== 壁面摩擦 / 热损失参数 ======
        lambda_w=lambda_w,
        T0_wall=T0_wall,
        u_CJ_for_wall=u_CJ_for_wall,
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
        c_p_solid=c_Al,  # Al 的比热
        c_Al2O3=c_Al2O3,  # Al2O3 的比热
        q_surf=3.5e7,
        d_p0=d_p0_input,
        T_ignition=T_ignition,  # 点火温度阈值
        Y_Al0=0.085794,
        Y_Al2O30=0.914206,
        rho_Al=rho_Al,
        rho_Al2O3=rho_Al2O3,
    )
    
    # 生成上游条件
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
    
    # 假设你已经从 shooting 方法得到了一个波速（这里用示例值）
    # 实际使用时，应该从 mainfunction.py 或 solution_auto_search.py 获得
    print("\n以下为solution_auto_search.py获得的波速")
    u1_CJ_example = 1657.666725761773  # 示例值，请替换为实际值
    
    # 执行跳跃计算（包含激波跳跃功能）
    try:
        # 使用新功能：自动搜索最优激波插入位置，然后积分到 Ma=0.9999
        result = jump_through_sonic_point(
            model,
            u1_CJ_example,
            rho1, p1,
            N_p1, m_p1, u_p1, T_p1,
            Y1_dict,
            x_end=3.0,
            target_Ma2_before=0.9999,
            target_Ma_after=1.001,
            Ma_threshold=1.,
            atol=1e-9, rtol=1e-7, max_step=1e-4,
            verbose=True,
            insert_shock_in_supersonic=True,  # 启用激波跳跃功能
            auto_search_shock_position=True,  # 启用自动搜索最优激波位置
            x_shock_min=None,  # 自动从声点位置开始
            x_shock_max=None,  # 自动确定搜索范围
            n_scan_shock=60,  # 粗扫描点数
            n_refine_shock=11,  # 加密点数
            target_Ma2_final=0.999,  # 激波后积分到 Ma^2 = 0.9999
        )
        
        # 解包结果
        (sol_before, x_sonic, y_sonic_before, y_sonic_after, jump_info,
         sol_before_shock, x_shock_actual, y_shock_before, y_shock_after,
         shock_info, sol_after_shock, x_final, y_final, num_residual, reached) = result
        
        print("\n成功完成声速点跳跃和激波跳跃计算！")
        print(f"\n最终结果:")
        print(f"  激波位置: x = {x_shock_actual:.6e} m")
        print(f"  最终位置: x = {x_final:.6e} m")
        print(f"  最终 Ma^2 = {model._aux_from_state(y_final)['Ma']**2:.6f}")
        print(f"  相对残差 num_rel = {num_residual:.6e}")
        
        # 绘制 Ma 数图
        print("\n正在绘制 Ma 数图...")
        
        # 从声点跳跃前的解中提取 Ma
        Ma_before_sonic = []
        x_before_sonic = sol_before.t
        for i in range(len(x_before_sonic)):
            aux = model._aux_from_state(sol_before.y[:, i])
            Ma_before_sonic.append(aux["Ma"])
        Ma_before_sonic = np.array(Ma_before_sonic)
        
        # 从激波前的解中提取 Ma（如果有）
        Ma_before_shock = []
        x_before_shock = []
        if sol_before_shock is not None:
            x_before_shock = sol_before_shock.t
            for i in range(len(x_before_shock)):
                aux = model._aux_from_state(sol_before_shock.y[:, i])
                Ma_before_shock.append(aux["Ma"])
            Ma_before_shock = np.array(Ma_before_shock)
        
        # 从激波后的解中提取 Ma
        Ma_after_shock = []
        x_after_shock = sol_after_shock.t
        for i in range(len(x_after_shock)):
            aux = model._aux_from_state(sol_after_shock.y[:, i])
            Ma_after_shock.append(aux["Ma"])
        Ma_after_shock = np.array(Ma_after_shock)
        
        # 绘制图形
        plt.figure(figsize=(12, 7))
        plt.plot(x_before_sonic, Ma_before_sonic, 'b-', linewidth=2, label='Before sonic jump (Ma < 1)')
        
        if len(x_before_shock) > 0:
            plt.plot(x_before_shock, Ma_before_shock, 'r-', linewidth=2, label='After sonic jump, before shock (Ma > 1)')
        
        plt.plot(x_after_shock, Ma_after_shock, 'g-', linewidth=2, label='After shock jump (Ma < 1)')
        
        # 标记声速点
        aux_sonic_before = model._aux_from_state(y_sonic_before)
        Ma_sonic_before = aux_sonic_before["Ma"]
        aux_sonic_after = model._aux_from_state(y_sonic_after)
        Ma_sonic_after = aux_sonic_after["Ma"]
        
        plt.plot(x_sonic, Ma_sonic_before, 'go', markersize=10, 
                label=f'Sonic point (before jump, Ma={Ma_sonic_before:.4f})')
        plt.plot(x_sonic, Ma_sonic_after, 'mo', markersize=10, 
                label=f'Sonic point (after jump, Ma={Ma_sonic_after:.4f})')
        
        # 标记激波位置
        aux_shock_before = model._aux_from_state(y_shock_before)
        Ma_shock_before = aux_shock_before["Ma"]
        aux_shock_after = model._aux_from_state(y_shock_after)
        Ma_shock_after = aux_shock_after["Ma"]
        
        plt.plot(x_shock_actual, Ma_shock_before, 'rs', markersize=10, 
                label=f'Shock (before, Ma={Ma_shock_before:.4f})')
        plt.plot(x_shock_actual, Ma_shock_after, 'gs', markersize=10, 
                label=f'Shock (after, Ma={Ma_shock_after:.4f})')
        
        # 标记最终点
        aux_final = model._aux_from_state(y_final)
        Ma_final = aux_final["Ma"]
        plt.plot(x_final, Ma_final, 'k*', markersize=15, 
                label=f'Final (Ma={Ma_final:.4f}, num={num_residual:.2e})')
        
        # 添加 Ma=1 参考线
        plt.axhline(y=1.0, color='k', linestyle='--', linewidth=1, alpha=0.5, label='Ma = 1')
        
        plt.xlabel('position x [m]', fontsize=12)
        plt.ylabel('Ma', fontsize=12)
        plt.legend(loc='best', fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存图片
        plt.savefig('Ma_profile.png', dpi=300, bbox_inches='tight')
        print("Ma 数图已保存为 'Ma_profile.png'")
        
        # 显示图片
        plt.show()
        
        # 绘制氧气质量分数图
        print("\n正在绘制氧气质量分数图...")
        
        # 获取 O2 的索引
        i_O2 = model.i_O2
        
        # 从声点跳跃前的解中提取 Y_O2
        Y_O2_before_sonic = []
        for i in range(len(x_before_sonic)):
            aux = model._aux_from_state(sol_before.y[:, i])
            Y_O2_before_sonic.append(aux["Y"][i_O2])
        Y_O2_before_sonic = np.array(Y_O2_before_sonic)
        
        # 从激波前的解中提取 Y_O2（如果有）
        Y_O2_before_shock = []
        if len(x_before_shock) > 0:
            for i in range(len(x_before_shock)):
                aux = model._aux_from_state(sol_before_shock.y[:, i])
                Y_O2_before_shock.append(aux["Y"][i_O2])
            Y_O2_before_shock = np.array(Y_O2_before_shock)
        
        # 从激波后的解中提取 Y_O2
        Y_O2_after_shock = []
        for i in range(len(x_after_shock)):
            aux = model._aux_from_state(sol_after_shock.y[:, i])
            Y_O2_after_shock.append(aux["Y"][i_O2])
        Y_O2_after_shock = np.array(Y_O2_after_shock)
        
        # 绘制氧气质量分数图
        plt.figure(figsize=(12, 7))
        plt.plot(x_before_sonic, Y_O2_before_sonic, 'b-', linewidth=2, label='Before sonic jump')
        
        if len(x_before_shock) > 0:
            plt.plot(x_before_shock, Y_O2_before_shock, 'r-', linewidth=2, label='After sonic jump, before shock')
        
        plt.plot(x_after_shock, Y_O2_after_shock, 'g-', linewidth=2, label='After shock jump')
        
        # 标记声速点和激波位置
        aux_sonic_before = model._aux_from_state(y_sonic_before)
        Y_O2_sonic_before = aux_sonic_before["Y"][i_O2]
        aux_sonic_after = model._aux_from_state(y_sonic_after)
        Y_O2_sonic_after = aux_sonic_after["Y"][i_O2]
        
        plt.plot(x_sonic, Y_O2_sonic_before, 'go', markersize=10, 
                label=f'Sonic point (before jump)')
        plt.plot(x_sonic, Y_O2_sonic_after, 'mo', markersize=10, 
                label=f'Sonic point (after jump)')
        
        aux_shock_before = model._aux_from_state(y_shock_before)
        Y_O2_shock_before = aux_shock_before["Y"][i_O2]
        aux_shock_after = model._aux_from_state(y_shock_after)
        Y_O2_shock_after = aux_shock_after["Y"][i_O2]
        
        plt.plot(x_shock_actual, Y_O2_shock_before, 'rs', markersize=10, 
                label=f'Shock (before)')
        plt.plot(x_shock_actual, Y_O2_shock_after, 'gs', markersize=10, 
                label=f'Shock (after)')
        
        # 标记最终点
        aux_final = model._aux_from_state(y_final)
        Y_O2_final = aux_final["Y"][i_O2]
        plt.plot(x_final, Y_O2_final, 'k*', markersize=15, 
                label=f'Final')
        
        plt.xlabel('position x [m]', fontsize=12)
        plt.ylabel('O2 mass fraction Y_O2', fontsize=12)
        plt.legend(loc='best', fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存图片
        plt.savefig('Y_O2_profile.png', dpi=300, bbox_inches='tight')
        print("氧气质量分数图已保存为 'Y_O2_profile.png'")
        
        # 显示图片
        plt.show()
        
        # 绘制粒径图
        print("\n正在绘制粒径图...")
        
        # 从声点跳跃前的解中提取 d_p
        d_p_before_sonic = []
        for i in range(len(x_before_sonic)):
            aux = model._aux_from_state(sol_before.y[:, i])
            d_p_before_sonic.append(aux["d_p"])
        d_p_before_sonic = np.array(d_p_before_sonic)
        
        # 从激波前的解中提取 d_p（如果有）
        d_p_before_shock = []
        if len(x_before_shock) > 0:
            for i in range(len(x_before_shock)):
                aux = model._aux_from_state(sol_before_shock.y[:, i])
                d_p_before_shock.append(aux["d_p"])
            d_p_before_shock = np.array(d_p_before_shock)
        
        # 从激波后的解中提取 d_p
        d_p_after_shock = []
        for i in range(len(x_after_shock)):
            aux = model._aux_from_state(sol_after_shock.y[:, i])
            d_p_after_shock.append(aux["d_p"])
        d_p_after_shock = np.array(d_p_after_shock)
        
        # 绘制粒径图
        plt.figure(figsize=(12, 7))
        plt.plot(x_before_sonic, d_p_before_sonic * 1e6, 'b-', linewidth=2, label='Before sonic jump')
        
        if len(x_before_shock) > 0:
            plt.plot(x_before_shock, d_p_before_shock * 1e6, 'r-', linewidth=2, label='After sonic jump, before shock')
        
        plt.plot(x_after_shock, d_p_after_shock * 1e6, 'g-', linewidth=2, label='After shock jump')
        
        # 标记声速点和激波位置
        aux_sonic_before = model._aux_from_state(y_sonic_before)
        d_p_sonic_before = aux_sonic_before["d_p"]
        aux_sonic_after = model._aux_from_state(y_sonic_after)
        d_p_sonic_after = aux_sonic_after["d_p"]
        
        plt.plot(x_sonic, d_p_sonic_before * 1e6, 'go', markersize=10, 
                label=f'Sonic point (before jump)')
        plt.plot(x_sonic, d_p_sonic_after * 1e6, 'mo', markersize=10, 
                label=f'Sonic point (after jump)')
        
        aux_shock_before = model._aux_from_state(y_shock_before)
        d_p_shock_before = aux_shock_before["d_p"]
        aux_shock_after = model._aux_from_state(y_shock_after)
        d_p_shock_after = aux_shock_after["d_p"]
        
        plt.plot(x_shock_actual, d_p_shock_before * 1e6, 'rs', markersize=10, 
                label=f'Shock (before)')
        plt.plot(x_shock_actual, d_p_shock_after * 1e6, 'gs', markersize=10, 
                label=f'Shock (after)')
        
        # 标记最终点
        aux_final = model._aux_from_state(y_final)
        d_p_final = aux_final["d_p"]
        plt.plot(x_final, d_p_final * 1e6, 'k*', markersize=15, 
                label=f'Final')
        
        plt.xlabel('position x [m]', fontsize=12)
        plt.ylabel('Particle diameter d_p [μm]', fontsize=12)
        plt.legend(loc='best', fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # 保存图片
        plt.savefig('d_p_profile.png', dpi=300, bbox_inches='tight')
        print("粒径图已保存为 'd_p_profile.png'")
        
        # 显示图片
        plt.show()
        
        # ========== 诊断接口示例：手动指定激波位置 ==========
        print("\n" + "=" * 60)
        print("诊断接口示例：手动指定激波位置")
        print("=" * 60)
        
        # 可以手动指定不同的激波位置进行诊断
        x_shock_test = 0.003  # 使用自动搜索得到的位置，或者手动指定其他位置
        # x_shock_test = 0.02  # 例如：手动指定 0.02 m
        
        try:
            diagnostic_info = diagnose_shock_at_position(
                model,
                u1_CJ_example,
                rho1, p1,
                N_p1, m_p1, u_p1, T_p1,
                Y1_dict,
                x_shock_manual=x_shock_test,
                x_end=4.0,
                target_Ma2_before=0.9999,
                target_Ma_after=1.0005,
                target_Ma2_final=0.9999,
                atol=1e-9, rtol=1e-7, max_step=1e-4,
                verbose=True,
            )
            
            print("\n诊断信息摘要:")
            print(f"  声点位置: x = {diagnostic_info['x_sonic']:.6e} m")
            print(f"  激波位置: x = {diagnostic_info['x_shock']:.6e} m")
            print(f"  最终位置: x = {diagnostic_info['x_final']:.6e} m")
            print(f"  是否到达目标: {diagnostic_info['reached_target']}")
            print(f"  相对残差: num_rel = {diagnostic_info['num_residual']:.6e}")
            print(f"\n激波前后对比:")
            print(f"  Ma: {diagnostic_info['shock_before']['Ma']:.6f} -> {diagnostic_info['shock_after']['Ma']:.6f}")
            print(f"  p: {diagnostic_info['shock_before']['p']:.4e} -> {diagnostic_info['shock_after']['p']:.4e} Pa")
            print(f"  T: {diagnostic_info['shock_before']['T']:.2f} -> {diagnostic_info['shock_after']['T']:.2f} K")
            print(f"  d_p: {diagnostic_info['shock_before']['d_p']*1e6:.2f} -> {diagnostic_info['shock_after']['d_p']*1e6:.2f} μm")
            
        except Exception as e:
            print(f"\n诊断接口调用失败: {e}")
            import traceback
            traceback.print_exc()
        
    except Exception as e:
        print(f"\n计算失败: {e}")
        import traceback
        traceback.print_exc()