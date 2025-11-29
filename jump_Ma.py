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
import cantera as ct
from mainfunction import (
    DFDModel, make_post_shock_initial_state, integrate_to_sonic,
    TARGET_MA2, compute_upstream_from_user_params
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
    7. 颗粒能量通量连续：N_p * m_p * u_p * (c_p_solid * T_p + 0.5 * u_p^2) = const（在无限小跳跃中，传热H的影响可忽略）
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
    T_p_before = y_before[6]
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
    
    # 气相守恒量
    mass_flux = rho_c_before * u_c_before  # 质量通量 [kg/(m^2·s)]
    momentum_flux = rho_c_before * u_c_before**2 + p_before  # 动量通量 [Pa]
    
    # 颗粒守恒量（在无限小跳跃中，假设这些通量连续）
    N_p_flux = N_p_before * u_p_before  # 颗粒数密度通量 [1/(m^2·s)]
    particle_mass_flux = N_p_before * m_p_before * u_p_before  # 颗粒质量通量 [kg/(m^2·s)]
    particle_momentum_flux = N_p_before * m_p_before * u_p_before**2  # 颗粒动量通量 [Pa]
    c_p_solid = model.c_p_solid
    particle_energy_flux = N_p_before * m_p_before * u_p_before * (
        c_p_solid * T_p_before + 0.5 * u_p_before**2
    )  # 颗粒能量通量 [W/m^2]
    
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
    # T_p_after = (particle_energy_flux / (N_p_after * m_p_after * u_p_after) - 0.5 * u_p_after^2) / c_p_solid
    
    if particle_mass_flux > 1e-30 and N_p_flux > 1e-30:
        # 从通量守恒条件计算颗粒状态
        u_p_after = particle_momentum_flux / (particle_mass_flux + 1e-30)
        N_p_after = N_p_flux / (u_p_after + 1e-30)
        m_p_after = particle_mass_flux / (N_p_after * u_p_after + 1e-30)
        
        # 计算颗粒能量通量中的内能部分
        kinetic_energy_flux = 0.5 * particle_mass_flux * u_p_after**2
        internal_energy_flux = particle_energy_flux - kinetic_energy_flux
        T_p_after = internal_energy_flux / (particle_mass_flux * c_p_solid + 1e-30)
        
        # 确保物理合理性
        if N_p_after <= 0 or m_p_after <= 0 or T_p_after <= 0:
            if verbose:
                print(f"警告：从通量守恒计算的颗粒状态不合理，使用连续假设")
            # 回退到连续假设
            u_p_after = u_p_before
            N_p_after = N_p_before
            m_p_after = m_p_before
            T_p_after = T_p_before
    else:
        # 如果没有颗粒或颗粒通量太小，保持连续
        if verbose:
            print(f"警告：颗粒通量太小，使用连续假设")
        u_p_after = u_p_before
        N_p_after = N_p_before
        m_p_after = m_p_before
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
    particle_energy_flux_after = N_p_after * m_p_after * u_p_after * (
        c_p_solid * T_p_after + 0.5 * u_p_after**2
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
    y_after[6] = T_p_after  # 从通量守恒计算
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
    ma_below_threshold.terminal = False  # 不终止积分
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
):
    """
    主函数：从给定的波速开始，积分到声点，执行跳跃，然后继续积分。
    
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
    
    返回:
        sol_before: 跳跃前的积分解
        x_sonic: 声点位置
        y_sonic_before: 声点处跳跃前的状态
        y_sonic_after: 声点处跳跃后的状态
        jump_info: 跳跃信息字典
        sol_after: 跳跃后的积分解
    """
    if verbose:
        print("=" * 60)
        print("声速点跳跃计算")
        print("=" * 60)
        print(f"输入波速 u1_CJ = {u1_CJ:.6f} m/s")
    
    # 步骤1：从波速 u1_CJ 开始，积分到声点附近
    if verbose:
        print("\n步骤1: 积分到声点附近...")
    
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


# ----------------------------------------------------------------------
# 示例用法
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # 示例：使用与 mainfunction.py 相同的参数
    d_p0_input = 2.8e-6
    phi_Al_input = 1e-10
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
    T_ignition = 5000  # 例如：T_ignition = 1000.0  # 1000 K 点火温度
    
    model = DFDModel(
        mech="h2o2.yaml",
        gamma=1.29,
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
        c_p_solid=888.89,
        q_surf=3.5e7,
        d_p0=d_p0_input,
        T_ignition=T_ignition,  # 点火温度阈值
        Y_Al0=1.0,
        Y_Al2O30=0.0,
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
    print("\n注意：这里使用示例波速，实际使用时请从 shooting 方法获得")
    u1_CJ_example = 1780.037  # 示例值，请替换为实际值
    
    # 执行跳跃计算
    try:
        sol_before, x_sonic, y_sonic_before, y_sonic_after, jump_info, sol_after = \
            jump_through_sonic_point(
                model,
                u1_CJ_example,
                rho1, p1,
                N_p1, m_p1, u_p1, T_p1,
                Y1_dict,
                x_end=2.0,
                target_Ma2_before=0.9999,
                target_Ma_after=1.01,
                Ma_threshold=1.,
                atol=1e-9, rtol=1e-7, max_step=1e-4,
                verbose=True,
            )
        
        print("\n成功完成声速点跳跃计算！")
        
    except Exception as e:
        print(f"\n计算失败: {e}")
        import traceback
        traceback.print_exc()

