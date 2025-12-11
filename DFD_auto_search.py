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
import sys
from datetime import datetime
import os


class TeeOutput:
    """同时输出到终端和文件的类"""
    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.log_file = open(file_path, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.terminal.flush()
        self.log_file.write(message)
        self.log_file.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log_file.flush()
    
    def close(self):
        if self.log_file:
            self.log_file.close()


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
    Y_Al0_list=None,  # Y_Al0 的扫描列表，对应的 Y_Al2O30 会自动计算为 1 - Y_Al0
    Y_Al2O30_list=None,  # 已废弃：如果提供，会被忽略；Y_Al2O30 总是从 Y_Al0 计算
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
    # 管壁损失参数（可选）
    lambda_w=0.0,        # 壁面摩擦/换热系数 [1/m]，0 则关闭（默认）
    T0_wall=300.0,       # 壁面参考温度 [K]
    u_CJ_for_wall=None,  # 壁面项使用的波速 [m/s]，如果为 None，则使用局部速度
    # 其他参数
    verbose=True,
    use_relative_residual=True,
    diagnostic_file=None,  # 诊断文件路径，如果为 None，自动生成
):
    """
    搜索最优的 Y_Al0 和 Y_Al2O30 组合。
    
    参数:
        Y_Al0_list: Y_Al0 的扫描列表，例如 [0.05, 0.085, 0.1]
                    对于每个 Y_Al0，对应的 Y_Al2O30 会自动计算为 1 - Y_Al0
        diagnostic_file: 诊断文件路径，如果为 None，自动生成带时间戳的文件名
    
    返回:
        best_result: 包含最佳结果的字典
        all_results: 所有组合的结果列表
    """
    # 创建诊断文件
    if diagnostic_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        diagnostic_file = f"DFD_auto_search_diagnostic_{timestamp}.txt"
    
    # 保存原始 stdout
    original_stdout = sys.stdout
    
    # 默认扫描范围（在打印头部信息之前处理）
    if Y_Al0_list is None:
        Y_Al0_list = [0.08, 0.082, 0.084, 0.086, 0.088, 0.09, 0.092, 0.094, 0.096, 0.098, 0.1]
    
    # 对于每个 Y_Al0，自动计算对应的 Y_Al2O30 = 1 - Y_Al0
    Y_Al2O30_list = [1.0 - y for y in Y_Al0_list]
    
    # 创建 TeeOutput 对象
    tee = TeeOutput(diagnostic_file)
    sys.stdout = tee
    
    try:
        # 在文件头部打印输入参数
        print("=" * 80)
        print("DFD 自动搜索诊断文件")
        print("=" * 80)
        print(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\n" + "=" * 80)
        print("用户控制的输入参数")
        print("=" * 80)
        print(f"# 初始粒径")
        print(f"d_p0_input = {d_p0_input:.6e}      # [m] 例如 2 微米")
        print(f"")
        print(f"# 固相 Al 当量比（相对气相 O2）")
        print(f"phi_Al_input = {phi_Al_input:.1f}       # 你可以改成 0.4, 0.2 等")
        print(f"")
        print(f"# 气相 H2 当量比（相对给定氧化剂）")
        print(f"phi_H2_input = {phi_H2_input:.1f}     # 这里约对应你之前的 φ_H2 ≈ 0.6")
        print(f"")
        print(f"# 氧化剂 O2 摩尔分数：空气 ≈ 0.21，富氧 > 0.21")
        print(f"X_O2_ox_input = {X_O2_ox_input:.2f}   # 空气")
        print(f"")
        print(f"# 上游气相状态")
        print(f"p1 = {p1:.1e}             # Pa")
        print(f"T1 = {T1:.1f}             # K")
        print(f"")
        print(f"# 固相密度")
        print(f"rho_Al = {rho_Al:.1f}        # [kg/m^3]")
        print(f"rho_Al2O3 = {rho_Al2O3:.1f}     # [kg/m^3] 近似")
        print(f"")
        print(f"# ================== Y_Al0 的扫描范围 ==================")
        print(f"# 可以自定义扫描范围，或者使用默认值")
        print(f"# 注意：对于每个 Y_Al0，对应的 Y_Al2O30 会自动计算为 1 - Y_Al0")
        print(f"Y_Al0_list = {Y_Al0_list}")
        print(f"")
        print(f"# ================== 波速搜索参数 ==================")
        print(f"u1_min = {u1_min:.1f}")
        print(f"u1_max = {u1_max:.1f}")
        print(f"n_scan = {n_scan}")
        print(f"n_refine = {n_refine}")
        print(f"x_end_search = {x_end_search:.2f}")
        print(f"")
        print(f"# ================== 跳跃计算参数 ==================")
        print(f"x_end_jump = {x_end_jump:.1f}")
        print(f"target_Ma2_before = {target_Ma2_before:.4f}")
        print(f"target_Ma_after = {target_Ma_after:.3f}")
        print(f"target_Ma2_final = {target_Ma2_final:.3f}")
        print(f"")
        print(f"# ================== 积分器参数 ==================")
        print(f"atol = {atol:.0e}")
        print(f"rtol = {rtol:.0e}")
        print(f"max_step = {max_step:.0e}")
        print(f"")
        print(f"# ================== 激波跳跃参数 ==================")
        print(f"auto_search_shock_position = {auto_search_shock_position}")
        print(f"n_scan_shock = {n_scan_shock}")
        print(f"n_refine_shock = {n_refine_shock}")
        print(f"")
        print(f"# ================== 管壁损失参数 ==================")
        print(f"lambda_w = {lambda_w:.1e}        # 壁面摩擦/换热系数 [1/m]，0 则关闭（默认）")
        print(f"T0_wall = {T0_wall:.1f}       # 壁面参考温度 [K]")
        print(f"u_CJ_for_wall = {u_CJ_for_wall}  # 壁面项使用的波速 [m/s]，如果为 None，则使用局部速度")
        print("=" * 80)
        print("\n" + "=" * 80)
        print("开始计算")
        print("=" * 80 + "\n")
        
        # 构造模型（使用默认的 Y_Al0 和 Y_Al2O30，后面会更新）
        T_ignition = None
        # Al 和 Al2O3 的比热 [J/(kg·K)]
        # 注意：Al 的比热约为 888.89 J/(kg·K)，Al2O3 的比热约为 880-900 J/(kg·K)
        # 可以根据实际需要调整这些值
        c_Al = 888.89  # Al 的比热
        c_Al2O3 = 770.0  # Al2O3 的比热（可根据实际值调整）
        model = mf.DFDModel(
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
            print(f"  Y_Al2O30 (自动计算): {Y_Al2O30_list}")
            print(f"  总组合数: {len(Y_Al0_list)}")
            print("=" * 80)
        
        # 存储所有结果
        all_results = []
        best_result = None
        best_num_residual = np.inf
        
        # 遍历所有组合（Y_Al0 和对应的 Y_Al2O30 = 1 - Y_Al0）
        total_combinations = len(Y_Al0_list)
        combination_idx = 0
        
        for Y_Al0, Y_Al2O30 in zip(Y_Al0_list, Y_Al2O30_list):
            combination_idx += 1
            
            # 验证 Y_Al0 + Y_Al2O30 = 1.0（应该总是成立，但作为安全检查）
            sum_Y = Y_Al0 + Y_Al2O30
            if abs(sum_Y - 1.0) > 1e-10:
                if verbose:
                    print(f"\n[组合 {combination_idx}/{total_combinations}] "
                          f"警告: Y_Al0={Y_Al0:.3f}, Y_Al2O30={Y_Al2O30:.3f}, "
                          f"和={sum_Y:.10f}，不等于 1.0")
                # 自动修正
                Y_Al2O30 = 1.0 - Y_Al0
                if verbose:
                    print(f"  已自动修正为: Y_Al2O30 = {Y_Al2O30:.3f}")
            
            if verbose:
                print(f"\n{'='*80}")
                print(f"[组合 {combination_idx}/{total_combinations}] "
                      f"Y_Al0={Y_Al0:.3f}, Y_Al2O30={Y_Al2O30:.3f} (和={Y_Al0 + Y_Al2O30:.6f})")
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
                
                # 设置当前波速为 u_CJ_for_wall（用于壁面项计算）
                model.u_CJ_for_wall = u1_CJ
                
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
                
                # 解包结果（检查返回值格式：如果 Ma 未回到 1，返回格式不同）
                if len(result) == 6:
                    # Ma 未回到 1，未插入激波的情况
                    sol_before, x_sonic, y_sonic_before, y_sonic_after, jump_info, sol_after = result
                    
                    if verbose:
                        print(f"  警告: Ma 未回到 1，未插入激波")
                        aux_end = model._aux_from_state(sol_after.y[:, -1])
                        Ma_end = aux_end["Ma"]
                        print(f"  最终位置: x = {sol_after.t[-1]:.6e} m, Ma = {Ma_end:.6f}")
                    
                    # 对于未插入激波的情况，无法计算残差，标记为失败
                    result_dict = {
                        'Y_Al0': Y_Al0,
                        'Y_Al2O30': Y_Al2O30,
                        'u1_CJ': u1_CJ,
                        'x_sonic': x_sonic,
                        'x_shock': np.nan,
                        'x_final': sol_after.t[-1],
                        'num_residual': np.nan,
                        'success': False,
                        'error': 'Ma 未回到 1，未插入激波',
                        'jump_info': jump_info,
                        'shock_info': None,
                    }
                    
                    all_results.append(result_dict)
                else:
                    # Ma 回到 1，插入了激波的情况
                    (sol_before, x_sonic, y_sonic_before, y_sonic_after, jump_info,
                     sol_before_shock, x_shock_actual, y_shock_before, y_shock_after,
                     shock_info, sol_after_shock, x_final, y_final, num_residual, reached) = result
                    
                    if verbose:
                        print(f"  激波位置: x_shock = {x_shock_actual:.6e} m")
                        print(f"  最终位置: x_final = {x_final:.6e} m")
                        print(f"  相对残差: num_residual = {num_residual:.6e}")
                    
                    # 记录结果（只考虑 reached=True 的情况）
                    if not reached:
                        if verbose:
                            print(f"  警告: 未到达目标 Ma^2，跳过此结果")
                        all_results.append({
                            'Y_Al0': Y_Al0,
                            'Y_Al2O30': Y_Al2O30,
                            'u1_CJ': u1_CJ,
                            'x_sonic': x_sonic,
                            'x_shock': x_shock_actual,
                            'x_final': x_final,
                            'num_residual': num_residual,
                            'success': False,
                            'error': '未到达目标 Ma^2 (reached=False)',
                            'jump_info': jump_info,
                            'shock_info': shock_info,
                        })
                        continue
                    
                    result_dict = {
                        'Y_Al0': Y_Al0,
                        'Y_Al2O30': Y_Al2O30,
                        'u1_CJ': u1_CJ,
                        'x_sonic': x_sonic,
                        'x_shock': x_shock_actual,
                        'x_final': x_final,
                        'num_residual': num_residual,
                        'success': True,
                        'reached': reached,
                        'error': None,
                        'jump_info': jump_info,
                        'shock_info': shock_info,
                    }
                    
                    all_results.append(result_dict)
                    
                    # 更新最佳结果（只考虑成功插入激波且 reached=True 的情况）
                    if np.isfinite(num_residual):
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
            
            print(f"\n{'='*80}")
            print(f"诊断文件已保存: {diagnostic_file}")
            print(f"{'='*80}")
    
    finally:
        # 恢复原始 stdout 并关闭文件
        sys.stdout = original_stdout
        tee.close()
        if verbose:
            print(f"\n诊断文件已保存: {diagnostic_file}")
            print(f"文件路径: {os.path.abspath(diagnostic_file)}")
    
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
    
    # ================== Y_Al0 的扫描范围 ==================
    # 可以自定义扫描范围，或者使用默认值
    # 注意：对于每个 Y_Al0，对应的 Y_Al2O30 会自动计算为 1 - Y_Al0
    Y_Al0_list = [0.2, 0.3, 0.4, 0.5]
    
    # 或者使用更密集的扫描
    # Y_Al0_list = np.linspace(0.05, 0.12, 8)
    
    # ================== 波速搜索参数 ==================
    u1_min = 1650
    u1_max = 1660
    
    # ================== 管壁损失参数（可选） ==================
    # lambda_w: 壁面摩擦/换热系数 [1/m]，0 则关闭（默认）
    # T0_wall: 壁面参考温度 [K]
    # u_CJ_for_wall: 壁面项使用的波速 [m/s]
    #   注意：在搜索过程中会自动设置为当前尝试的波速 u1，这里只需设置初始值
    lambda_w = 0.3        # 启用管壁损失（设置为 0.0 则关闭）
    T0_wall = 300.0       # 壁面参考温度
    u_CJ_for_wall = None  # 初始值，搜索过程中会自动更新为当前波速
    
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
        u1_min=u1_min,
        u1_max=u1_max,
        n_scan=51,
        n_refine=11,
        x_end_search=0.01,
        x_end_jump=3.0,
        target_Ma2_before=0.9999,
        target_Ma_after=1.001,
        target_Ma2_final=0.9999,
        atol=1e-9,
        rtol=1e-7,
        max_step=1e-4,
        auto_search_shock_position=True,
        n_scan_shock=51,
        n_refine_shock=11,
        lambda_w=lambda_w,
        T0_wall=T0_wall,
        u_CJ_for_wall=u_CJ_for_wall,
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