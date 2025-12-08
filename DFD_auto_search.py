"""
自动搜索最优的 Y_Al0 和 Y_Al2O30 组合：
1. 对每组 Y_Al0 和 Y_Al2O30，使用 solution_auto_search.py 计算精修波速解
2. 将波速解传递给 jump_Ma.py 执行声速点跳跃和激波跳跃
3. 找出残差最小的组合
"""
import numpy as np
import mainfunction as mf
from solution_auto_search import auto_search_CJ_solutions
from jump_Ma import jump_through_sonic_point


def search_optimal_Y_Al_composition(
    # 模型参数（固定）
    d_p0_input=2.e-6,
    phi_Al_input=0.6,
    phi_H2_input=0.6,
    X_O2_ox_input=0.21,
    p1=1.0e5,
    T1=300.0,
    rho_Al=2700.0,
    rho_Al2O3=4000.0,
    # Y_Al0 和 Y_Al2O30 的扫描范围
    Y_Al0_list=None,  # 如果为 None，使用默认值
    Y_Al2O30_list=None,  # 如果为 None，使用默认值
    # 波速搜索参数
    u1_min=1657.1,
    u1_max=1657.6,
    n_scan=51,
    n_refine=21,
    x_end_search=0.05,
    # 跳跃计算参数
    x_end_jump=3.0,
    target_Ma2_before=0.9999,
    target_Ma_after=1.001,
    target_Ma2_final=0.999,
    # 积分器参数
    atol=1e-9,
    rtol=1e-7,
    max_step=1e-4,
    # 激波跳跃参数
    auto_search_shock_position=True,
    n_scan_shock=60,
    n_refine_shock=11,
    # 其他参数
    verbose=True,
    use_relative_residual=True,
):
    """
    搜索最优的 Y_Al0 和 Y_Al2O30 组合。
    
    参数:
        Y_Al0_list: Y_Al0 的扫描列表，例如 [0.05, 0.085, 0.1]
        Y_Al2O30_list: Y_Al2O30 的扫描列表，例如 [0.9, 0.915, 0.95]
        注意：Y_Al0 + Y_Al2O30 应该等于 1.0（或接近 1.0）
    
    返回:
        best_result: 包含最佳结果的字典
        all_results: 所有组合的结果列表
    """
    # 默认扫描范围
    if Y_Al0_list is None:
        Y_Al0_list = [0.05, 0.075, 0.085, 0.1, 0.12]
    if Y_Al2O30_list is None:
        Y_Al2O30_list = [0.95, 0.925, 0.915, 0.9, 0.88]
    
    # 构造模型（使用默认的 Y_Al0 和 Y_Al2O30，后面会更新）
    T_ignition = None
    model = mf.DFDModel(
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
        T_ignition=T_ignition,
        Y_Al0=0.085,  # 临时值，后面会更新
        Y_Al2O30=0.915,  # 临时值，后面会更新
        rho_Al=rho_Al,
        rho_Al2O3=rho_Al2O3,
    )
    
    # 生成上游条件（这些不依赖于 Y_Al0 和 Y_Al2O30）
    rho1, T_p1, m_p1, N_p1, Y1_dict = mf.compute_upstream_from_user_params(
        model,
        d_p0=d_p0_input,
        phi_Al=phi_Al_input,
        phi_H2=phi_H2_input,
        X_O2_ox=X_O2_ox_input,
        p1=p1,
        T1=T1,
        rho_solid=rho_Al,
    )
    
    if verbose:
        print("=" * 80)
        print("自动搜索最优 Y_Al0 和 Y_Al2O30 组合")
        print("=" * 80)
        print(f"上游条件:")
        print(f"  rho1 = {rho1:.4f} kg/m³")
        print(f"  p1 = {p1:.4e} Pa")
        print(f"  T1 = {T1:.1f} K")
        print(f"  Y1(H2) = {Y1_dict['H2']:.5f}, Y1(O2) = {Y1_dict['O2']:.5f}, Y1(N2) = {Y1_dict['N2']:.5f}")
        print(f"  m_p1 = {m_p1:.3e} kg, N_p1 = {N_p1:.3e} 1/m³, d_p0 = {d_p0_input:.3e} m")
        print(f"\n扫描范围:")
        print(f"  Y_Al0: {Y_Al0_list}")
        print(f"  Y_Al2O30: {Y_Al2O30_list}")
        print(f"  总组合数: {len(Y_Al0_list) * len(Y_Al2O30_list)}")
        print("=" * 80)
    
    # 存储所有结果
    all_results = []
    best_result = None
    best_num_residual = np.inf
    
    # 遍历所有组合
    total_combinations = len(Y_Al0_list) * len(Y_Al2O30_list)
    combination_idx = 0
    
    for Y_Al0 in Y_Al0_list:
        for Y_Al2O30 in Y_Al2O30_list:
            combination_idx += 1
            
            # 检查 Y_Al0 + Y_Al2O30 是否接近 1.0
            sum_Y = Y_Al0 + Y_Al2O30
            if abs(sum_Y - 1.0) > 0.01:
                if verbose:
                    print(f"\n[组合 {combination_idx}/{total_combinations}] "
                          f"Y_Al0={Y_Al0:.3f}, Y_Al2O30={Y_Al2O30:.3f} "
                          f"(和={sum_Y:.3f}，跳过：和必须接近 1.0)")
                continue
            
            if verbose:
                print(f"\n{'='*80}")
                print(f"[组合 {combination_idx}/{total_combinations}] "
                      f"Y_Al0={Y_Al0:.3f}, Y_Al2O30={Y_Al2O30:.3f}")
                print(f"{'='*80}")
            
            try:
                # 更新模型的 Y_Al0 和 Y_Al2O30
                model.Y_Al0 = Y_Al0
                model.Y_Al2O30 = Y_Al2O30
                
                # 步骤1：搜索 CJ 解
                if verbose:
                    print(f"\n步骤1: 搜索 CJ 解...")
                
                all_roots, all_solutions = auto_search_CJ_solutions(
                    model,
                    rho1, p1,
                    N_p1, m_p1, 0.0, T_p1,  # u_p1 = 0.0（在激波系下会被设置为 u1）
                    Y1_dict,
                    u1_min, u1_max,
                    n_scan=n_scan,
                    n_refine=n_refine,
                    x_end=x_end_search,
                    atol=atol, rtol=rtol, max_step=max_step,
                    verbose=verbose,
                    use_relative_residual=use_relative_residual,
                )
                
                if not all_roots:
                    if verbose:
                        print(f"  警告: 未找到 CJ 解，跳过此组合")
                    all_results.append({
                        'Y_Al0': Y_Al0,
                        'Y_Al2O30': Y_Al2O30,
                        'u1_CJ': np.nan,
                        'num_residual': np.nan,
                        'success': False,
                        'error': '未找到 CJ 解',
                    })
                    continue
                
                # 使用第一个解（通常是最优的）
                u1_CJ = all_roots[0]
                sol_root, x_sonic_root, y_sonic_root = all_solutions[0]
                
                if verbose:
                    print(f"  找到 CJ 解: u1_CJ = {u1_CJ:.6f} m/s, x_sonic = {x_sonic_root:.6e} m")
                
                # 步骤2：执行声速点跳跃和激波跳跃
                if verbose:
                    print(f"\n步骤2: 执行声速点跳跃和激波跳跃...")
                
                result = jump_through_sonic_point(
                    model,
                    u1_CJ,
                    rho1, p1,
                    N_p1, m_p1, 0.0, T_p1,  # u_p1 = 0.0
                    Y1_dict,
                    x_end=x_end_jump,
                    target_Ma2_before=target_Ma2_before,
                    target_Ma_after=target_Ma_after,
                    Ma_threshold=1.0,
                    atol=atol, rtol=rtol, max_step=max_step,
                    verbose=verbose,
                    insert_shock_in_supersonic=True,
                    auto_search_shock_position=auto_search_shock_position,
                    x_shock_min=None,
                    x_shock_max=None,
                    n_scan_shock=n_scan_shock,
                    n_refine_shock=n_refine_shock,
                    target_Ma2_final=target_Ma2_final,
                )
                
                # 解包结果
                (sol_before, x_sonic, y_sonic_before, y_sonic_after, jump_info,
                 sol_before_shock, x_shock_actual, y_shock_before, y_shock_after,
                 shock_info, sol_after_shock, x_final, y_final, num_residual) = result
                
                if verbose:
                    print(f"  激波位置: x_shock = {x_shock_actual:.6e} m")
                    print(f"  最终位置: x_final = {x_final:.6e} m")
                    print(f"  相对残差: num_residual = {num_residual:.6e}")
                
                # 记录结果
                result_dict = {
                    'Y_Al0': Y_Al0,
                    'Y_Al2O30': Y_Al2O30,
                    'u1_CJ': u1_CJ,
                    'x_sonic': x_sonic,
                    'x_shock': x_shock_actual,
                    'x_final': x_final,
                    'num_residual': num_residual,
                    'success': True,
                    'error': None,
                    'jump_info': jump_info,
                    'shock_info': shock_info,
                }
                
                all_results.append(result_dict)
                
                # 更新最佳结果
                if abs(num_residual) < abs(best_num_residual):
                    best_num_residual = num_residual
                    best_result = result_dict.copy()
                    best_result['sol_before'] = sol_before
                    best_result['sol_before_shock'] = sol_before_shock
                    best_result['sol_after_shock'] = sol_after_shock
                    best_result['y_final'] = y_final
                    
                    if verbose:
                        print(f"\n  ✓ 新的最佳结果！num_residual = {num_residual:.6e}")
                
            except Exception as e:
                if verbose:
                    print(f"  错误: {e}")
                    import traceback
                    traceback.print_exc()
                
                all_results.append({
                    'Y_Al0': Y_Al0,
                    'Y_Al2O30': Y_Al2O30,
                    'u1_CJ': np.nan,
                    'num_residual': np.nan,
                    'success': False,
                    'error': str(e),
                })
    
    # 打印总结
    if verbose:
        print(f"\n{'='*80}")
        print("搜索完成 - 结果总结")
        print(f"{'='*80}")
        
        # 打印所有成功的结果
        successful_results = [r for r in all_results if r.get('success', False)]
        if successful_results:
            print(f"\n成功的结果 ({len(successful_results)}/{len(all_results)}):")
            print(f"{'Y_Al0':<10} {'Y_Al2O30':<12} {'u1_CJ':<12} {'num_residual':<15} {'x_shock':<12}")
            print("-" * 80)
            for r in sorted(successful_results, key=lambda x: abs(x.get('num_residual', np.inf))):
                print(f"{r['Y_Al0']:<10.3f} {r['Y_Al2O30']:<12.3f} "
                      f"{r['u1_CJ']:<12.6f} {r['num_residual']:<15.6e} "
                      f"{r.get('x_shock', np.nan):<12.6e}")
            
            if best_result:
                print(f"\n最佳结果:")
                print(f"  Y_Al0 = {best_result['Y_Al0']:.3f}")
                print(f"  Y_Al2O30 = {best_result['Y_Al2O30']:.3f}")
                print(f"  u1_CJ = {best_result['u1_CJ']:.6f} m/s")
                print(f"  x_sonic = {best_result['x_sonic']:.6e} m")
                print(f"  x_shock = {best_result['x_shock']:.6e} m")
                print(f"  x_final = {best_result['x_final']:.6e} m")
                print(f"  num_residual = {best_result['num_residual']:.6e}")
        else:
            print("\n未找到任何成功的结果")
    
    return best_result, all_results


# ----------------------------------------------------------------------
# 主程序
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # ================== 用户控制的输入 ==================
    # 初始粒径
    d_p0_input = 2.e-6      # [m] 例如 2 微米
    
    # 固相 Al 当量比（相对气相 O2）
    phi_Al_input = 0.6       # 你可以改成 0.4, 0.2 等
    
    # 气相 H2 当量比（相对给定氧化剂）
    phi_H2_input = 0.6     # 这里约对应你之前的 φ_H2 ≈ 0.6
    
    # 氧化剂 O2 摩尔分数：空气 ≈ 0.21，富氧 > 0.21
    X_O2_ox_input = 0.21   # 空气
    
    # 上游气相状态
    p1 = 1.0e5             # Pa
    T1 = 300.0             # K
    
    # 固相密度
    rho_Al = 2700.0        # [kg/m^3]
    rho_Al2O3 = 4000.0     # [kg/m^3] 近似
    
    # ================== Y_Al0 和 Y_Al2O30 的扫描范围 ==================
    # 可以自定义扫描范围，或者使用默认值
    Y_Al0_list = [0.05, 0.075, 0.085, 0.1, 0.12]
    Y_Al2O30_list = [0.95, 0.925, 0.915, 0.9, 0.88]
    
    # 或者使用更密集的扫描
    # Y_Al0_list = np.linspace(0.05, 0.12, 8)
    # Y_Al2O30_list = [1.0 - y for y in Y_Al0_list]  # 确保 Y_Al0 + Y_Al2O30 = 1.0
    
    # ================== 波速搜索参数 ==================
    u1_min = 1657.1
    u1_max = 1657.6
    
    # ================== 执行搜索 ==================
    best_result, all_results = search_optimal_Y_Al_composition(
        d_p0_input=d_p0_input,
        phi_Al_input=phi_Al_input,
        phi_H2_input=phi_H2_input,
        X_O2_ox_input=X_O2_ox_input,
        p1=p1,
        T1=T1,
        rho_Al=rho_Al,
        rho_Al2O3=rho_Al2O3,
        Y_Al0_list=Y_Al0_list,
        Y_Al2O30_list=Y_Al2O30_list,
        u1_min=u1_min,
        u1_max=u1_max,
        n_scan=51,
        n_refine=21,
        x_end_search=0.05,
        x_end_jump=3.0,
        target_Ma2_before=0.9999,
        target_Ma_after=1.001,
        target_Ma2_final=0.999,
        atol=1e-9,
        rtol=1e-7,
        max_step=1e-4,
        auto_search_shock_position=True,
        n_scan_shock=60,
        n_refine_shock=11,
        verbose=True,
        use_relative_residual=True,
    )
    
    # ================== 输出最终结果 ==================
    if best_result:
        print(f"\n{'='*80}")
        print("最终最佳结果")
        print(f"{'='*80}")
        print(f"Y_Al0 = {best_result['Y_Al0']:.6f}")
        print(f"Y_Al2O30 = {best_result['Y_Al2O30']:.6f}")
        print(f"u1_CJ = {best_result['u1_CJ']:.6f} m/s")
        print(f"x_sonic = {best_result['x_sonic']:.6e} m")
        print(f"x_shock = {best_result['x_shock']:.6e} m")
        print(f"x_final = {best_result['x_final']:.6e} m")
        print(f"num_residual = {best_result['num_residual']:.6e}")
        print(f"{'='*80}")
    else:
        print("\n未找到任何成功的结果")

