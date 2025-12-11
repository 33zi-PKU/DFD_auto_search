"""
自动加密搜索 CJ 解：识别 num_rel 的拐点，在拐点附近进行加密搜索
"""
import numpy as np
from scipy.optimize import brentq
import mainfunction as mf


def scan_with_residual_tracking(
    model,
    rho1, p1,
    N_p1, m_p1, u_p1, T_p1,
    Y1_dict,
    u1_min, u1_max,
    n_scan=40,
    x_end=0.05,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True,
    use_relative_residual=True
):
    """
    粗扫描并记录每个 u1 的残差和是否达到声点。
    
    返回:
        scan_results: list of dict, 每个元素包含:
            - u1: 波速
            - num_abs: 绝对残差
            - num_rel: 相对残差
            - reached: 是否达到 Ma^2 = TARGET_MA2
            - x_sonic: 声点位置（如果 reached=True）
            - q_plus_max, q_minus_max: 全局最大值
    """
    u1_samples = np.linspace(u1_min, u1_max, n_scan)
    scan_results = []
    
    for k, u1 in enumerate(u1_samples):
        try:
            # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
            model.u_CJ_for_wall = u1
            u_p1_local = u1
            y0 = mf.make_post_shock_initial_state(
                model, rho1, p1, u1,
                N_p1, m_p1, u_p1_local, T_p1,
                Y1_dict
            )
            sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max = mf.integrate_to_sonic(
                model, y0, x_start=0.0, x_end=x_end,
                target_Ma2=mf.TARGET_MA2,
                atol=atol, rtol=rtol, max_step=max_step
            )
            
            if not sol.success:
                if verbose:
                    print(f"[scan] u1={u1:.12f}: 积分失败: {sol.message}")
                scan_results.append({
                    'u1': u1,
                    'num_abs': np.nan,
                    'num_rel': np.nan,
                    'reached': False,
                    'x_sonic': np.nan,
                    'q_plus_max': np.nan,
                    'q_minus_max': np.nan,
                })
                continue
            
            if not reached:
                if verbose:
                    # 计算最大 Ma
                    Ma_max = -1.0
                    for i in range(sol.y.shape[1]):
                        aux_i = model._aux_from_state(sol.y[:, i])
                        Ma_i = aux_i["Ma"]
                        if Ma_i > Ma_max:
                            Ma_max = Ma_i
                    print(
                        f"[scan] u1={u1:.12f}: 成功积分到 x={sol.t[-1]:.6e}，"
                        f"但 Ma^2 始终未达到 {mf.TARGET_MA2:g}；"
                        f"Ma_max = {Ma_max:.12f}"
                    )
                scan_results.append({
                    'u1': u1,
                    'num_abs': np.nan,
                    'num_rel': np.nan,
                    'reached': False,
                    'x_sonic': np.nan,
                    'q_plus_max': np.nan,
                    'q_minus_max': np.nan,
                })
                continue
            
            num_abs = model.sonic_residual(y_sonic, relative=False)
            num_rel = model.sonic_residual(y_sonic, relative=True,
                                           q_plus_max=q_plus_max, q_minus_max=q_minus_max)
            
            if verbose:
                aux_sonic = model._aux_from_state(y_sonic)
                T_c_sonic = aux_sonic["T_c"]
                T_p_sonic = aux_sonic["T_p"]
                delta_T_sonic = T_c_sonic - T_p_sonic
                u_c_sonic = aux_sonic["u_c"]
                u_p_sonic = aux_sonic["u_p"]
                delta_u_sonic = u_c_sonic - u_p_sonic
                print(
                    f"[scan] u1={u1:.12f}: 在 x={x_sonic:.6e} 处达到 Ma^2≈{mf.TARGET_MA2:g}，"
                    f"num_abs = {num_abs:.6e}, num_rel = {num_rel:.6e}；"
                    f"Tc-Tp = {delta_T_sonic:.2f} K; uc-up = {delta_u_sonic:.2f} m/s"
                )
            
            scan_results.append({
                'u1': u1,
                'num_abs': num_abs,
                'num_rel': num_rel,
                'reached': reached,
                'x_sonic': x_sonic,
                'q_plus_max': q_plus_max,
                'q_minus_max': q_minus_max,
            })
        except Exception as e:
            if verbose:
                print(f"[scan] u1={u1:.12f}: 出错 {e}")
            scan_results.append({
                'u1': u1,
                'num_abs': np.nan,
                'num_rel': np.nan,
                'reached': False,
                'x_sonic': np.nan,
                'q_plus_max': np.nan,
                'q_minus_max': np.nan,
            })
    
    return scan_results


def identify_promising_intervals(scan_results, window_size=2):
    """
    识别有希望的区间（拐点附近）。
    
    策略：
    1. 寻找 num_rel 的局部最小值（先下降后上升）
    2. 寻找从 reached=False 到 reached=True 的过渡点（重要：很可能包含正则解）
    3. 寻找从 reached=True 到 reached=False 的过渡点
    
    参数:
        scan_results: scan_with_residual_tracking 的返回结果
        window_size: 用于检测局部最小值的窗口大小（点数）
    
    返回:
        promising_intervals: list of (u1_left, u1_right, reason)
    """
    promising_intervals = []
    n = len(scan_results)
    
    # 提取有效数据
    u1_list = [r['u1'] for r in scan_results]
    num_rel_list = [r['num_rel'] if np.isfinite(r['num_rel']) else np.nan for r in scan_results]
    reached_list = [r['reached'] for r in scan_results]
    
    # 策略1: 寻找 num_rel 的局部最小值（拐点）
    # 检测模式：先下降后上升，或者先上升后下降（但主要关注下降后上升）
    for i in range(1, n - 1):
        if not (np.isfinite(num_rel_list[i-1]) and np.isfinite(num_rel_list[i]) and 
                np.isfinite(num_rel_list[i+1])):
            continue
        
        # 检查是否是局部最小值：中间值小于左右两侧
        if (num_rel_list[i] < num_rel_list[i-1] and 
            num_rel_list[i] < num_rel_list[i+1]):
            # 找到局部最小值，确定搜索区间
            # 向左扩展，找到第一个有效点（至少扩展 window_size 个点）
            left_idx = max(0, i - window_size)
            for j in range(i - 1, max(0, i - window_size * 2), -1):
                if np.isfinite(num_rel_list[j]):
                    left_idx = j
                    break
            
            # 向右扩展，找到第一个有效点（至少扩展 window_size 个点）
            right_idx = min(n - 1, i + window_size)
            for j in range(i + 1, min(n, i + window_size * 2)):
                if np.isfinite(num_rel_list[j]):
                    right_idx = j
                    break
            
            u1_left = u1_list[left_idx]
            u1_right = u1_list[right_idx]
            promising_intervals.append((u1_left, u1_right, 
                                      f"局部最小值在 u1={u1_list[i]:.1f} (num_rel={num_rel_list[i]:.6e})"))
    
    # 策略2: 寻找从 reached=False 到 reached=True 的过渡点（重要：很可能包含正则解）
    for i in range(n - 1):
        if not reached_list[i] and reached_list[i + 1]:
            # 从无解到有解的过渡：这个过渡区间很可能包含正则解，需要加密搜索
            # 左边界：向左扩展 window_size 个点（如果存在）
            # 右边界：向右扩展 window_size 个点（如果存在）
            left_idx = max(0, i - window_size)
            right_idx = min(n - 1, i + 1 + window_size)
            u1_left = u1_list[left_idx]
            u1_right = u1_list[right_idx]
            promising_intervals.append((u1_left, u1_right, 
                                      f"无解到有解过渡在 u1={u1_list[i]:.1f}-{u1_list[i+1]:.1f}（很可能包含正则解）"))
    
    # 策略3: 寻找从 reached=True 到 reached=False 的过渡点
    for i in range(n - 1):
        if reached_list[i] and not reached_list[i + 1]:
            # 从有解到无解的过渡（也可能包含根）
            # 左边界：向左扩展 window_size 个点（如果存在）
            # 右边界：向右扩展 window_size 个点（如果存在）
            left_idx = max(0, i - window_size)
            right_idx = min(n - 1, i + 1 + window_size)
            u1_left = u1_list[left_idx]
            u1_right = u1_list[right_idx]
            promising_intervals.append((u1_left, u1_right, 
                                      f"有解到无解过渡在 u1={u1_list[i]:.1f}-{u1_list[i+1]:.1f}"))
    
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


def refine_in_interval(
    model,
    rho1, p1,
    N_p1, m_p1, u_p1, T_p1,
    Y1_dict,
    u1_left, u1_right,
    n_refine=11,
    x_end=0.05,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True,
    use_relative_residual=True
):
    """
    在指定区间内进行加密搜索，寻找根。
    
    返回:
        roots: list of u1_root
        solutions: list of (sol_root, x_sonic_root, y_sonic_root)
        scan_results: 扫描结果，用于后续的二次精准搜索
    """
    roots = []
    solutions = []
    
    # 在区间内进行加密扫描
    u1_refine = np.linspace(u1_left, u1_right, n_refine)
    resid_refine = []
    u1_valid = []
    scan_results = []  # 保存扫描结果，用于后续识别子区间
    
    for u1 in u1_refine:
        try:
            u_p1_local = u1
            y0 = mf.make_post_shock_initial_state(
                model, rho1, p1, u1,
                N_p1, m_p1, u_p1_local, T_p1,
                Y1_dict
            )
            sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max = mf.integrate_to_sonic(
                model, y0, x_start=0.0, x_end=x_end,
                target_Ma2=mf.TARGET_MA2,
                atol=atol, rtol=rtol, max_step=max_step
            )
            
            if not sol.success:
                if verbose:
                    print(f"[refine] u1={u1:.6f}: 积分失败: {sol.message}")
                scan_results.append({
                    'u1': u1,
                    'num_rel': np.nan,
                    'reached': False,
                })
                continue
            
            if not reached:
                if verbose:
                    # 计算最大 Ma
                    Ma_max = -1.0
                    for i in range(sol.y.shape[1]):
                        aux_i = model._aux_from_state(sol.y[:, i])
                        Ma_i = aux_i["Ma"]
                        if Ma_i > Ma_max:
                            Ma_max = Ma_i
                    print(f"[refine] u1={u1:.6f}: 成功积分到 x={sol.t[-1]:.6e}，"
                          f"但 Ma^2 始终未达到 {mf.TARGET_MA2:g}；Ma_max = {Ma_max:.12f}")
                scan_results.append({
                    'u1': u1,
                    'num_rel': np.nan,
                    'reached': False,
                })
                continue
            
            num_rel = model.sonic_residual(y_sonic, relative=use_relative_residual,
                                          q_plus_max=q_plus_max, q_minus_max=q_minus_max)
            resid_refine.append(num_rel)
            u1_valid.append(u1)
            scan_results.append({
                'u1': u1,
                'num_rel': num_rel,
                'reached': True,
            })
            
            if verbose:
                num_abs = model.sonic_residual(y_sonic, relative=False)
                print(f"[refine] u1={u1:.6f}, num_abs={num_abs:.6e}, num_rel={num_rel:.6e}")
        except Exception as e:
            if verbose:
                print(f"[refine] u1={u1:.6f}: 出错 {e}")
            scan_results.append({
                'u1': u1,
                'num_rel': np.nan,
                'reached': False,
            })
            continue
    
    if len(u1_valid) < 2:
        if verbose:
            print(f"[refine] 区间 [{u1_left:.6f}, {u1_right:.6f}] 内有效点不足，跳过")
        return roots, solutions, scan_results
    
    # 策略1: 寻找变号区间（如果有变号，说明有根）
    found_root = False
    for i in range(len(u1_valid) - 1):
        r1 = resid_refine[i]
        r2 = resid_refine[i + 1]
        if not (np.isfinite(r1) and np.isfinite(r2)):
            continue
        if r1 * r2 > 0.0:
            continue  # 没有变号
        
        u1_left_local = u1_valid[i]
        u1_right_local = u1_valid[i + 1]
        
        if verbose:
            print(f"[refine] 在子区间 [{u1_left_local:.6f}, {u1_right_local:.6f}] 内做 brentq")
        
        def residual_local(u1_val):
            # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
            model.u_CJ_for_wall = u1_val
            u_p1_local = u1_val
            y0 = mf.make_post_shock_initial_state(
                model, rho1, p1, u1_val,
                N_p1, m_p1, u_p1_local, T_p1,
                Y1_dict
            )
            sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max = mf.integrate_to_sonic(
                model, y0, x_start=0.0, x_end=x_end,
                target_Ma2=mf.TARGET_MA2,
                atol=atol, rtol=rtol, max_step=max_step
            )
            if not sol.success:
                raise RuntimeError(
                    f"residual_local: u1={u1_val:.12f} 积分失败: {sol.message}"
                )
            if not reached:
                raise RuntimeError(
                    f"residual_local: u1={u1_val:.12f} 成功积分到 x={sol.t[-1]:.4e} "
                    f"但未到 Ma^2={mf.TARGET_MA2:g}"
                )
            return model.sonic_residual(y_sonic, relative=use_relative_residual,
                                        q_plus_max=q_plus_max, q_minus_max=q_minus_max)
        
        try:
            u1_root = brentq(residual_local, u1_left_local, u1_right_local,
                             xtol=1e-3, rtol=1e-4, maxiter=30)
        except Exception as e:
            if verbose:
                print(f"[refine] 子区间 [{u1_left_local:.6f},{u1_right_local:.6f}] brentq 失败: {e}")
            continue
        
        # 用精修后的 u1_root 再积分一遍，保存完整解
        model.u_CJ_for_wall = u1_root
        u_p1_root = u1_root
        y0_root = mf.make_post_shock_initial_state(
            model, rho1, p1, u1_root,
            N_p1, m_p1, u_p1_root, T_p1,
            Y1_dict
        )
        sol_root, x_sonic_root, y_sonic_root, reached_root, q_plus_max_root, q_minus_max_root = mf.integrate_to_sonic(
            model, y0_root, x_start=0.0, x_end=x_end,
            target_Ma2=mf.TARGET_MA2,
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
        found_root = True
    
    # 策略2: 如果没有找到变号区间，寻找局部最小值作为候选解
    if not found_root and len(u1_valid) >= 3:
        # 寻找局部最小值
        for i in range(1, len(u1_valid) - 1):
            r_left = resid_refine[i-1]
            r_center = resid_refine[i]
            r_right = resid_refine[i+1]
            
            if not (np.isfinite(r_left) and np.isfinite(r_center) and np.isfinite(r_right)):
                continue
            
            # 检查是否是局部最小值
            if r_center < r_left and r_center < r_right:
                u1_min = u1_valid[i]
                
                # 用局部最小值作为候选解
                model.u_CJ_for_wall = u1_min
                u_p1_min = u1_min
                y0_min = mf.make_post_shock_initial_state(
                    model, rho1, p1, u1_min,
                    N_p1, m_p1, u_p1_min, T_p1,
                    Y1_dict
                )
                sol_min, x_sonic_min, y_sonic_min, reached_min, q_plus_max_min, q_minus_max_min = mf.integrate_to_sonic(
                    model, y0_min, x_start=0.0, x_end=x_end,
                    target_Ma2=mf.TARGET_MA2,
                    atol=atol, rtol=rtol, max_step=max_step
                )
                
                if sol_min.success and reached_min:
                    num_abs_min = model.sonic_residual(y_sonic_min, relative=False)
                    num_rel_min = model.sonic_residual(y_sonic_min, relative=True,
                                                       q_plus_max=q_plus_max_min, q_minus_max=q_minus_max_min)
                    
                    if verbose:
                        print(f"[refine] 找到局部最小值作为候选解: u1={u1_min:.6g}, "
                              f"num_abs={num_abs_min:.4e}, num_rel={num_rel_min:.4e}")
                    
                    roots.append(u1_min)
                    solutions.append((sol_min, x_sonic_min, y_sonic_min))
                    found_root = True
                    break  # 只取第一个局部最小值
    
    # 策略3: 如果没有找到根，但扫描结果显示有从 reached=True 到 reached=False 的过渡
    # 将最后一个 reached=True 的点作为候选解，以便在二次精准搜索中处理过渡区间
    if not found_root and len(u1_valid) >= 1:
        # 检查 scan_results 中是否有从 reached=True 到 reached=False 的过渡
        reached_list = [r['reached'] for r in scan_results]
        for i in range(len(reached_list) - 1):
            if reached_list[i] and not reached_list[i + 1]:
                # 找到从 reached=True 到 reached=False 的过渡
                # 将最后一个 reached=True 的点作为候选解
                u1_last_reached = scan_results[i]['u1']
                
                # 重新积分以获取完整解
                u_p1_last = u1_last_reached
                y0_last = mf.make_post_shock_initial_state(
                    model, rho1, p1, u1_last_reached,
                    N_p1, m_p1, u_p1_last, T_p1,
                    Y1_dict
                )
                sol_last, x_sonic_last, y_sonic_last, reached_last, q_plus_max_last, q_minus_max_last = mf.integrate_to_sonic(
                    model, y0_last, x_start=0.0, x_end=x_end,
                    target_Ma2=mf.TARGET_MA2,
                    atol=atol, rtol=rtol, max_step=max_step
                )
                
                if sol_last.success and reached_last:
                    num_abs_last = model.sonic_residual(y_sonic_last, relative=False)
                    num_rel_last = model.sonic_residual(y_sonic_last, relative=True,
                                                        q_plus_max=q_plus_max_last, q_minus_max=q_minus_max_last)
                    
                    if verbose:
                        print(f"[refine] 找到有解到无解过渡，将最后一个有解点作为候选解: u1={u1_last_reached:.6g}, "
                              f"num_abs={num_abs_last:.4e}, num_rel={num_rel_last:.4e}")
                    
                    roots.append(u1_last_reached)
                    solutions.append((sol_last, x_sonic_last, y_sonic_last))
                    break  # 只取第一个过渡点
    
    return roots, solutions, scan_results


def identify_refinement_intervals(scan_results, target_num_rel=1e-5):
    """
    根据扫描结果识别需要进一步加密搜索的子区间。
    
    策略：
    1. 寻找 num_rel 的局部最小值附近（最小值两侧各取一个点）
    2. 寻找从 reached=True 到 reached=False 的过渡点
    
    参数:
        scan_results: 扫描结果列表，每个元素包含 u1, num_rel, reached 等
    
    返回:
        refinement_intervals: list of (u1_left, u1_right, reason)
    """
    refinement_intervals = []
    n = len(scan_results)
    
    # 提取有效数据
    u1_list = [r['u1'] for r in scan_results]
    num_rel_list = [r['num_rel'] if np.isfinite(r['num_rel']) else np.nan for r in scan_results]
    reached_list = [r['reached'] for r in scan_results]
    
    # 策略1: 寻找 num_rel 的局部最小值附近
    # 找到最小值，然后在最小值两侧各取一个点作为搜索区间
    for i in range(1, n - 1):
        if not (np.isfinite(num_rel_list[i-1]) and np.isfinite(num_rel_list[i]) and 
                np.isfinite(num_rel_list[i+1])):
            continue
        
        # 检查是否是局部最小值：中间值小于左右两侧
        if (num_rel_list[i] < num_rel_list[i-1] and 
            num_rel_list[i] < num_rel_list[i+1]):
            # 找到局部最小值，在其两侧各取一个点作为搜索区间
            u1_left = u1_list[i-1]
            u1_right = u1_list[i+1]
            refinement_intervals.append((u1_left, u1_right, 
                                       f"局部最小值在 u1={u1_list[i]:.6f} (num_rel={num_rel_list[i]:.6e})"))
    
    # 策略2: 寻找从 reached=True 到 reached=False 的过渡点
    for i in range(n - 1):
        if reached_list[i] and not reached_list[i + 1]:
            # 从有解到无解的过渡（更可能包含根）
            u1_left = u1_list[i]
            u1_right = u1_list[i + 1]
            refinement_intervals.append((u1_left, u1_right, 
                                       f"有解到无解过渡在 u1={u1_list[i]:.6f}-{u1_list[i+1]:.6f}"))
    
    # 去重和合并重叠区间
    if refinement_intervals:
        # 按左端点排序
        refinement_intervals.sort(key=lambda x: x[0])
        
        # 合并重叠区间
        merged = []
        current = refinement_intervals[0]
        for interval in refinement_intervals[1:]:
            if interval[0] <= current[1] * 1.01:  # 允许小的重叠
                # 重叠，合并
                current = (current[0], max(current[1], interval[1]), 
                          f"{current[2]}; {interval[2]}")
            else:
                merged.append(current)
                current = interval
        merged.append(current)
        
        refinement_intervals = merged
    
    return refinement_intervals


def refine_in_subinterval(
    model,
    rho1, p1,
    N_p1, m_p1, u_p1, T_p1,
    Y1_dict,
    u1_left, u1_right,
    n_refine=11,
    x_end=0.05,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True,
    use_relative_residual=True,
    recursion_depth=0,
    max_recursion_depth=2
):
    """
    在指定的子区间内进行加密搜索，寻找最优解。
    
    返回:
        u1_best: 最佳 u1
        sol_best: 最佳解
        x_sonic_best: 最佳声点位置
        y_sonic_best: 最佳声点状态
        num_rel_best: 最佳相对残差
        如果失败则返回 None
    """
    if verbose:
        print(f"[子区间加密搜索] 在 [{u1_left:.6f}, {u1_right:.6f}] 内搜索...")
    
    # 在子区间内进行加密扫描
    u1_refine = np.linspace(u1_left, u1_right, n_refine)
    resid_refine = []
    u1_valid = []
    reached_valid = []
    
    # 记录所有点的 Ma_max（即使 reached=False），用于判断是否需要继续搜索
    u1_ma_max_list = []  # (u1, Ma_max) 列表
    ma_max_threshold = 0.99  # Ma_max 接近1的阈值
    
    # 提前检测：如果连续多个点都 reached=False，提前停止
    consecutive_failed = 0
    max_consecutive_failed = 11  # 连续11个点都失败，提前停止
    
    for u1 in u1_refine:
        try:
            # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
            model.u_CJ_for_wall = u1
            u_p1_local = u1
            y0 = mf.make_post_shock_initial_state(
                model, rho1, p1, u1,
                N_p1, m_p1, u_p1_local, T_p1,
                Y1_dict
            )
            sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max = mf.integrate_to_sonic(
                model, y0, x_start=0.0, x_end=x_end,
                target_Ma2=mf.TARGET_MA2,
                atol=atol, rtol=rtol, max_step=max_step
            )
            
            if not sol.success:
                if verbose:
                    print(f"[子区间加密搜索] u1={u1:.6f}: 积分失败: {sol.message}")
                reached_valid.append(False)
                consecutive_failed += 1
                if consecutive_failed >= max_consecutive_failed and len(u1_valid) == 0:
                    # 如果连续多个点都失败，且还没有找到任何有效点，提前停止
                    if verbose:
                        print(f"[子区间加密搜索] 连续 {consecutive_failed} 个点都失败，提前停止扫描")
                    break
                continue
            
            if not reached:
                # 计算最大 Ma
                Ma_max = -1.0
                for i in range(sol.y.shape[1]):
                    aux_i = model._aux_from_state(sol.y[:, i])
                    Ma_i = aux_i["Ma"]
                    if Ma_i > Ma_max:
                        Ma_max = Ma_i
                
                # 记录 Ma_max 接近1的点
                if Ma_max > ma_max_threshold:
                    u1_ma_max_list.append((u1, Ma_max))
                
                if verbose:
                    print(f"[子区间加密搜索] u1={u1:.6f}: 成功积分到 x={sol.t[-1]:.6e}，"
                          f"但 Ma^2 始终未达到 {mf.TARGET_MA2:g}；Ma_max = {Ma_max:.12f}")
                reached_valid.append(False)
                consecutive_failed += 1
                if consecutive_failed >= max_consecutive_failed and len(u1_valid) == 0:
                    # 如果连续多个点都失败，且还没有找到任何有效点，提前停止
                    if verbose:
                        print(f"[子区间加密搜索] 连续 {consecutive_failed} 个点都失败，提前停止扫描")
                    break
                continue
            
            # 找到有效点，重置连续失败计数
            consecutive_failed = 0
            reached_valid.append(True)
            num_rel = model.sonic_residual(y_sonic, relative=use_relative_residual,
                                          q_plus_max=q_plus_max, q_minus_max=q_minus_max)
            resid_refine.append(num_rel)
            u1_valid.append(u1)
        except Exception as e:
            if verbose:
                print(f"[子区间加密搜索] u1={u1:.6f}: 出错 {e}")
            reached_valid.append(False)
            consecutive_failed += 1
            if consecutive_failed >= max_consecutive_failed and len(u1_valid) == 0:
                # 如果连续多个点都失败，且还没有找到任何有效点，提前停止
                if verbose:
                    print(f"[子区间加密搜索] 连续 {consecutive_failed} 个点都失败，提前停止扫描")
                break
            continue
    
    # 如果有效点不足，但存在 Ma_max 接近1的点，应该在 Ma_max 最大的点附近继续搜索
    if len(u1_valid) < 2:
        if u1_ma_max_list:
            # 找到 Ma_max 最大的点
            u1_ma_max_list.sort(key=lambda x: x[1], reverse=True)  # 按 Ma_max 降序排序
            best_u1_ma, best_ma_max = u1_ma_max_list[0]
            
            if verbose:
                print(f"[子区间加密搜索] 虽然所有点都 reached=False，但发现 Ma_max 接近1的点："
                      f"u1={best_u1_ma:.6f} 处 Ma_max={best_ma_max:.12f}")
                print(f"[子区间加密搜索] 建议在 u1={best_u1_ma:.6f} 左侧（更小的 u1 值）继续搜索")
            
            # 在 Ma_max 最大的点左侧继续搜索（更小的 u1 值）
            # 创建一个新的搜索区间：从 best_u1_ma 左侧开始
            search_range_left = (u1_right - u1_left) * 0.5  # 搜索范围
            u1_new_left = max(u1_left, best_u1_ma - search_range_left)
            u1_new_right = best_u1_ma
            
            if u1_new_left < u1_new_right and recursion_depth < max_recursion_depth:
                if verbose:
                    print(f"[子区间加密搜索] 在新区间 [{u1_new_left:.6f}, {u1_new_right:.6f}] 内继续搜索...")
                
                # 递归调用，在新区间内继续搜索
                u1_refined, sol_refined, x_sonic_refined, y_sonic_refined, num_rel_refined = refine_in_subinterval(
                    model, rho1, p1, N_p1, m_p1, u_p1, T_p1, Y1_dict,
                    u1_new_left, u1_new_right, n_refine=n_refine,
                    x_end=x_end, atol=atol, rtol=rtol, max_step=max_step,
                    verbose=verbose, use_relative_residual=use_relative_residual,
                    recursion_depth=recursion_depth + 1, max_recursion_depth=max_recursion_depth
                )
                
                if u1_refined is not None:
                    return u1_refined, sol_refined, x_sonic_refined, y_sonic_refined, num_rel_refined
            elif recursion_depth >= max_recursion_depth:
                if verbose:
                    print(f"[子区间加密搜索] 已达到最大递归深度 {max_recursion_depth}，停止递归搜索")
        
        if verbose:
            print(f"[子区间加密搜索] 区间内有效点不足，无法精修")
        return None, None, None, None, None
    
    # 寻找最小残差点
    best_idx = np.argmin([abs(r) for r in resid_refine])
    best_u1 = u1_valid[best_idx]
    best_resid = resid_refine[best_idx]
    
    # 尝试在最小值附近用 brentq 进一步精修
    if best_idx > 0 and best_idx < len(u1_valid) - 1:
        u1_left_local = u1_valid[best_idx - 1]
        u1_right_local = u1_valid[best_idx + 1]
        
        # 检查是否有变号
        r_left = resid_refine[best_idx - 1]
        r_right = resid_refine[best_idx + 1]
        
        if r_left * r_right <= 0.0:  # 有变号，可以用 brentq
            if verbose:
                print(f"[子区间加密搜索] 在 [{u1_left_local:.6f}, {u1_right_local:.6f}] 内做 brentq")
            
            def residual_local(u1_val):
                # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
                model.u_CJ_for_wall = u1_val
                u_p1_local = u1_val
                y0 = mf.make_post_shock_initial_state(
                    model, rho1, p1, u1_val,
                    N_p1, m_p1, u_p1_local, T_p1,
                    Y1_dict
                )
                sol, x_sonic, y_sonic, reached, q_plus_max, q_minus_max = mf.integrate_to_sonic(
                    model, y0, x_start=0.0, x_end=x_end,
                    target_Ma2=mf.TARGET_MA2,
                    atol=atol, rtol=rtol, max_step=max_step
                )
                if not sol.success:
                    raise RuntimeError(
                        f"residual_local: u1={u1_val:.12f} 积分失败: {sol.message}"
                    )
                if not reached:
                    raise RuntimeError(
                        f"residual_local: u1={u1_val:.12f} 成功积分到 x={sol.t[-1]:.4e} "
                        f"但未到 Ma^2={mf.TARGET_MA2:g}"
                    )
                return model.sonic_residual(y_sonic, relative=use_relative_residual,
                                            q_plus_max=q_plus_max, q_minus_max=q_minus_max)
            
            try:
                u1_refined = brentq(residual_local, u1_left_local, u1_right_local,
                                   xtol=1e-5, rtol=1e-6, maxiter=50)
                best_u1 = u1_refined
            except Exception as e:
                if verbose:
                    print(f"[子区间加密搜索] brentq 失败: {e}，使用扫描得到的最佳值")
    
    # 用最佳 u1 再积分一遍，保存完整解
    model.u_CJ_for_wall = best_u1
    u_p1_best = best_u1
    y0_best = mf.make_post_shock_initial_state(
        model, rho1, p1, best_u1,
        N_p1, m_p1, u_p1_best, T_p1,
        Y1_dict
    )
    sol_best, x_sonic_best, y_sonic_best, reached_best, q_plus_max_best, q_minus_max_best = mf.integrate_to_sonic(
        model, y0_best, x_start=0.0, x_end=x_end,
        target_Ma2=mf.TARGET_MA2,
        atol=atol, rtol=rtol, max_step=max_step
    )
    
    if not sol_best.success or not reached_best:
        if verbose:
            print(f"[子区间加密搜索] u1_best={best_u1:.12f} 解不合法")
        return None, None, None, None, None
    
    num_rel_best = model.sonic_residual(y_sonic_best, relative=use_relative_residual,
                                       q_plus_max=q_plus_max_best, q_minus_max=q_minus_max_best)
    
    if verbose:
        num_abs_best = model.sonic_residual(y_sonic_best, relative=False)
        print(f"[子区间加密搜索] 最佳结果: u1={best_u1:.12f}, "
              f"num_abs={num_abs_best:.6e}, num_rel={num_rel_best:.6e}")
    
    return best_u1, sol_best, x_sonic_best, y_sonic_best, num_rel_best


def iterative_refine_until_converged(
    model,
    rho1, p1,
    N_p1, m_p1, u_p1, T_p1,
    Y1_dict,
    u1_initial,
    sol_initial,
    x_sonic_initial,
    y_sonic_initial,
    target_num_rel=1e-5,
    max_iterations=10,
    search_range=20.0,
    n_scan=30,
    n_refine=11,
    x_end=0.05,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True,
    use_relative_residual=True
):
    """
    迭代地精准搜索，直到 num_rel 降至目标值以下。
    
    策略：在当前解附近扫描，识别需要进一步搜索的子区间（最小值附近、有解到无解的过渡），
    然后在这些子区间内进行加密搜索。
    
    参数:
        u1_initial: 初始解
        sol_initial, x_sonic_initial, y_sonic_initial: 初始解的完整信息
        target_num_rel: 目标相对残差（默认 1e-5）
        max_iterations: 最大迭代次数
        search_range: 每次迭代的搜索范围（在当前解两侧各扩展多少）
        n_scan: 每次迭代的扫描点数
        n_refine: 子区间内的加密点数
    
    返回:
        u1_final: 最终精修后的 u1
        sol_final: 最终精修后的解
        x_sonic_final: 最终精修后的声点位置
        y_sonic_final: 最终精修后的声点状态
        num_rel_final: 最终相对残差
        iteration_count: 迭代次数
    """
    u1_current = u1_initial
    sol_current = sol_initial
    x_sonic_current = x_sonic_initial
    y_sonic_current = y_sonic_initial
    
    # 重新积分一次以获取正确的全局最大值（用于计算相对残差）
    if use_relative_residual:
        u_p1_local = u1_current
        y0_recalc = mf.make_post_shock_initial_state(
            model, rho1, p1, u1_current,
            N_p1, m_p1, u_p1_local, T_p1,
            Y1_dict
        )
        sol_recalc, x_sonic_recalc, y_sonic_recalc, reached_recalc, q_plus_max_init, q_minus_max_init = mf.integrate_to_sonic(
            model, y0_recalc, x_start=0.0, x_end=x_end,
            target_Ma2=mf.TARGET_MA2,
            atol=atol, rtol=rtol, max_step=max_step
        )
        if sol_recalc.success and reached_recalc:
            sol_current = sol_recalc
            x_sonic_current = x_sonic_recalc
            y_sonic_current = y_sonic_recalc
            q_plus_max = q_plus_max_init
            q_minus_max = q_minus_max_init
        else:
            # 如果重新积分失败，使用传入的解，但计算可能不准确
            q_plus_max, q_minus_max = model.compute_q_plus_minus(y_sonic_current)
    else:
        q_plus_max = None
        q_minus_max = None
    
    # 计算初始残差
    num_rel_current = model.sonic_residual(y_sonic_current, relative=use_relative_residual,
                                         q_plus_max=q_plus_max, q_minus_max=q_minus_max)
    
    iteration_count = 0
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"开始迭代精准搜索（目标: num_rel < {target_num_rel:.1e}）")
        print(f"{'='*60}")
        print(f"初始解: u1={u1_current:.6f}, num_rel={num_rel_current:.6e}")
    
    while num_rel_current >= target_num_rel and iteration_count < max_iterations:
        iteration_count += 1
        
        if verbose:
            print(f"\n--- 迭代 {iteration_count}/{max_iterations} ---")
        
        # 在当前解附近进行扫描
        u1_left = u1_current - search_range
        u1_right = u1_current + search_range
        u1_scan = np.linspace(u1_left, u1_right, n_scan)
        
        scan_results = []
        for u1 in u1_scan:
            try:
                # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
                model.u_CJ_for_wall = u1
                u_p1_local = u1
                y0 = mf.make_post_shock_initial_state(
                    model, rho1, p1, u1,
                    N_p1, m_p1, u_p1_local, T_p1,
                    Y1_dict
                )
                sol, x_sonic, y_sonic, reached, q_plus_max_scan, q_minus_max_scan = mf.integrate_to_sonic(
                    model, y0, x_start=0.0, x_end=x_end,
                    target_Ma2=mf.TARGET_MA2,
                    atol=atol, rtol=rtol, max_step=max_step
                )
                
                if not sol.success:
                    scan_results.append({
                        'u1': u1,
                        'num_rel': np.nan,
                        'reached': False,
                    })
                    continue
                
                if not reached:
                    scan_results.append({
                        'u1': u1,
                        'num_rel': np.nan,
                        'reached': False,
                    })
                    continue
                
                num_rel = model.sonic_residual(y_sonic, relative=use_relative_residual,
                                             q_plus_max=q_plus_max_scan, q_minus_max=q_minus_max_scan)
                scan_results.append({
                    'u1': u1,
                    'num_rel': num_rel,
                    'reached': True,
                })
            except Exception as e:
                scan_results.append({
                    'u1': u1,
                    'num_rel': np.nan,
                    'reached': False,
                })
        
        # 识别需要进一步搜索的子区间
        refinement_intervals = identify_refinement_intervals(scan_results, target_num_rel)
        
        if not refinement_intervals:
            if verbose:
                print(f"[迭代] 未找到需要进一步搜索的子区间，缩小搜索范围继续尝试")
            # 即使没找到子区间，也缩小搜索范围继续迭代
            search_range *= 0.5
            if search_range < 0.5:
                if verbose:
                    print(f"[迭代] 搜索范围过小，停止迭代")
                break
            continue
        
        if verbose:
            print(f"[迭代] 识别出 {len(refinement_intervals)} 个子区间需要加密搜索")
        
        # 在每个子区间内进行加密搜索
        best_u1 = None
        best_sol = None
        best_x_sonic = None
        best_y_sonic = None
        best_num_rel = num_rel_current
        
        for u1_left_sub, u1_right_sub, reason in refinement_intervals:
            if verbose:
                print(f"[迭代] 处理子区间: [{u1_left_sub:.6f}, {u1_right_sub:.6f}] - {reason}")
            
            u1_refined, sol_refined, x_sonic_refined, y_sonic_refined, num_rel_refined = refine_in_subinterval(
                model, rho1, p1, N_p1, m_p1, u_p1, T_p1, Y1_dict,
                u1_left_sub, u1_right_sub, n_refine=n_refine,
                x_end=x_end, atol=atol, rtol=rtol, max_step=max_step,
                verbose=verbose, use_relative_residual=use_relative_residual
            )
            
            if u1_refined is not None and num_rel_refined < best_num_rel:
                best_u1 = u1_refined
                best_sol = sol_refined
                best_x_sonic = x_sonic_refined
                best_y_sonic = y_sonic_refined
                best_num_rel = num_rel_refined
        
        # 检查是否找到更好的解
        if best_u1 is not None and best_num_rel < num_rel_current:
            num_rel_old = num_rel_current
            u1_current = best_u1
            sol_current = best_sol
            x_sonic_current = best_x_sonic
            y_sonic_current = best_y_sonic
            num_rel_current = best_num_rel
            
            if verbose:
                print(f"[迭代] 改进: num_rel 从 {num_rel_old:.6e} 降至 {num_rel_current:.6e}")
            
            # 如果已达到目标，停止
            if num_rel_current < target_num_rel:
                if verbose:
                    print(f"[迭代] 达到目标！num_rel={num_rel_current:.6e} < {target_num_rel:.1e}")
                break
        else:
            if verbose:
                print(f"[迭代] 未找到更好的解，缩小搜索范围继续尝试")
        
        # 缩小搜索范围，准备下一次迭代
        search_range *= 0.5
        if search_range < 0.5:
            if verbose:
                print(f"[迭代] 搜索范围过小，停止迭代")
            break
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"迭代精准搜索完成（共 {iteration_count} 次迭代）")
        print(f"最终解: u1={u1_current:.6f}, num_rel={num_rel_current:.6e}")
        if num_rel_current < target_num_rel:
            print(f"✓ 已达到目标 (num_rel < {target_num_rel:.1e})")
        else:
            print(f"✗ 未达到目标 (num_rel >= {target_num_rel:.1e})")
        print(f"{'='*60}\n")
    
    return u1_current, sol_current, x_sonic_current, y_sonic_current, num_rel_current, iteration_count


def auto_search_CJ_solutions(
    model,
    rho1, p1,
    N_p1, m_p1, u_p1, T_p1,
    Y1_dict,
    u1_min, u1_max,
    n_scan=40,
    n_refine=20,
    x_end=0.05,
    atol=1e-8, rtol=1e-6, max_step=1e-4,
    verbose=True,
    use_relative_residual=True
):
    """
    自动搜索 CJ 解：先粗扫描识别拐点，再在拐点附近加密搜索。
    
    返回:
        all_roots: list of u1_root
        all_solutions: list of (sol_root, x_sonic_root, y_sonic_root)
    """
    print("=" * 60)
    print("第一步：粗扫描识别拐点...")
    print("=" * 60)
    
    # 第一步：粗扫描
    scan_results = scan_with_residual_tracking(
        model, rho1, p1, N_p1, m_p1, u_p1, T_p1, Y1_dict,
        u1_min, u1_max, n_scan=n_scan, x_end=x_end,
        atol=atol, rtol=rtol, max_step=max_step,
        verbose=verbose, use_relative_residual=use_relative_residual
    )
    
    print("\n" + "=" * 60)
    print("第二步：识别有希望的区间...")
    print("=" * 60)
    
    # 第二步：识别有希望的区间
    promising_intervals = identify_promising_intervals(scan_results)
    
    if not promising_intervals:
        print("未找到有希望的区间")
        # 尝试从粗扫描结果中找到最佳解（即使没有明显的拐点）
        valid_results = [r for r in scan_results if r.get('reached', False) and np.isfinite(r.get('num_rel', np.nan))]
        if valid_results:
            print(f"从粗扫描结果中找到 {len(valid_results)} 个有效解，选择 num_rel 最小的...")
            # 选择 num_rel 最小的解
            best_result = min(valid_results, key=lambda r: abs(r.get('num_rel', np.inf)))
            u1_best = best_result['u1']
            num_rel_best = best_result['num_rel']
            print(f"最佳解: u1 = {u1_best:.6f} m/s, num_rel = {num_rel_best:.6e}")
            
            # 重新积分以获取完整解
            model.u_CJ_for_wall = u1_best
            u_p1_local = u1_best
            y0 = mf.make_post_shock_initial_state(
                model, rho1, p1, u1_best,
                N_p1, m_p1, u_p1_local, T_p1,
                Y1_dict
            )
            sol_root, x_sonic_root, y_sonic_root, reached_root, q_plus_max_root, q_minus_max_root = mf.integrate_to_sonic(
                model, y0, x_start=0.0, x_end=x_end,
                target_Ma2=mf.TARGET_MA2,
                atol=atol, rtol=rtol, max_step=max_step
            )
            
            if sol_root.success and reached_root:
                return [u1_best], [(sol_root, x_sonic_root, y_sonic_root)]
            else:
                print("警告：重新积分失败")
                return [], []
        else:
            print("粗扫描结果中也没有有效解")
            # 提供诊断信息
            reached_count = sum(1 for r in scan_results if r.get('reached', False))
            valid_num_rel_count = sum(1 for r in scan_results if np.isfinite(r.get('num_rel', np.nan)))
            print(f"诊断信息: 粗扫描共 {len(scan_results)} 个点，其中 reached=True 的点有 {reached_count} 个，")
            print(f"          num_rel 有效的点有 {valid_num_rel_count} 个")
            if reached_count == 0:
                print("          → 所有点都未能到达声点，可能需要扩大波速搜索范围或检查模型参数")
            elif valid_num_rel_count == 0:
                print("          → 所有点的 num_rel 都是 NaN，可能是计算过程中出现问题")
            return [], []
    
    print(f"\n找到 {len(promising_intervals)} 个有希望的区间：")
    for idx, (u1_left, u1_right, reason) in enumerate(promising_intervals):
        print(f"  区间 {idx+1}: [{u1_left:.6f}, {u1_right:.6f}] - {reason}")
    
    print("\n" + "=" * 60)
    print("第三步：在识别出的区间内进行加密搜索...")
    print("=" * 60)
    
    # 第三步：在每个有希望的区间内加密搜索
    all_roots = []
    all_solutions = []
    
    for idx, (u1_left, u1_right, reason) in enumerate(promising_intervals):
        print(f"\n--- 处理区间 {idx+1}: [{u1_left:.6f}, {u1_right:.6f}] ---")
        roots, solutions, scan_results = refine_in_interval(
            model, rho1, p1, N_p1, m_p1, u_p1, T_p1, Y1_dict,
            u1_left, u1_right, n_refine=n_refine, x_end=x_end,
            atol=atol, rtol=rtol, max_step=max_step,
            verbose=verbose, use_relative_residual=use_relative_residual
        )
        
        # 对每个找到的根，根据扫描结果进行二次精准搜索
        # 目标范围：num_rel 在 1e-5 到 3e-5 之间
        target_num_rel_min = 1e-5
        target_num_rel_max = 3e-5
        target_num_rel_center = (target_num_rel_min + target_num_rel_max) / 2.0  # 2e-5
        
        for root_idx, (u1_root, (sol_root, x_sonic_root, y_sonic_root)) in enumerate(
            zip(roots, solutions)
        ):
            # 计算当前残差（使用整个积分过程中的全局最大值）
            q_plus_max_init = 0.0
            q_minus_max_init = 0.0
            for i in range(sol_root.y.shape[1]):
                q_plus, q_minus = model.compute_q_plus_minus(sol_root.y[:, i])
                q_plus_max_init = max(q_plus_max_init, q_plus)
                q_minus_max_init = max(q_minus_max_init, q_minus)
            
            num_rel_init = model.sonic_residual(y_sonic_root, relative=True,
                                                q_plus_max=q_plus_max_init, q_minus_max=q_minus_max_init)
            
            # 如果已经在目标范围内，接受并跳过进一步优化
            if target_num_rel_min <= num_rel_init <= target_num_rel_max:
                if verbose:
                    print(f"[二次精准搜索] 解 {root_idx+1} 已在目标范围内 ({target_num_rel_min:.1e} <= num_rel={num_rel_init:.6e} <= {target_num_rel_max:.1e})，接受")
                all_roots.append(u1_root)
                all_solutions.append((sol_root, x_sonic_root, y_sonic_root))
                continue
            
            # 如果 num_rel 过小，标记但暂时接受（用户说"过小的也不好"，但先保留）
            if num_rel_init < target_num_rel_min:
                if verbose:
                    print(f"[二次精准搜索] 解 {root_idx+1} num_rel={num_rel_init:.6e} < {target_num_rel_min:.1e} (过小)，但仍接受")
                all_roots.append(u1_root)
                all_solutions.append((sol_root, x_sonic_root, y_sonic_root))
                continue
            
            # 根据扫描结果识别需要进一步搜索的子区间
            refinement_intervals = identify_refinement_intervals(scan_results, target_num_rel=target_num_rel_center)
            
            if not refinement_intervals:
                if verbose:
                    print(f"[二次精准搜索] 解 {root_idx+1} 未找到需要进一步搜索的子区间")
                all_roots.append(u1_root)
                all_solutions.append((sol_root, x_sonic_root, y_sonic_root))
                continue
            
            if verbose:
                print(f"[二次精准搜索] 解 {root_idx+1}: 识别出 {len(refinement_intervals)} 个子区间需要加密搜索")
            
            # 在每个子区间内进行加密搜索，迭代直到达到目标范围
            u1_current = u1_root
            sol_current = sol_root
            x_sonic_current = x_sonic_root
            y_sonic_current = y_sonic_root
            num_rel_current = num_rel_init
            iteration_count = 0
            max_iterations = 8
            
            # 迭代条件：如果 num_rel 不在目标范围内，继续迭代
            while not (target_num_rel_min <= num_rel_current <= target_num_rel_max) and iteration_count < max_iterations:
                iteration_count += 1
                
                if verbose:
                    print(f"[二次精准搜索] 解 {root_idx+1}, 迭代 {iteration_count}/{max_iterations}: num_rel={num_rel_current:.6e}")
                
                # 在每个子区间内进行加密搜索
                best_u1 = None
                best_sol = None
                best_x_sonic = None
                best_y_sonic = None
                best_num_rel = num_rel_current
                # 计算当前解与目标范围中值的距离
                best_distance = abs(num_rel_current - target_num_rel_center)
                
                for u1_left_sub, u1_right_sub, reason_sub in refinement_intervals:
                    if verbose:
                        print(f"[二次精准搜索] 处理子区间: [{u1_left_sub:.6f}, {u1_right_sub:.6f}] - {reason_sub}")
                    
                    u1_refined, sol_refined, x_sonic_refined, y_sonic_refined, num_rel_refined = refine_in_subinterval(
                        model, rho1, p1, N_p1, m_p1, u_p1, T_p1, Y1_dict,
                        u1_left_sub, u1_right_sub, n_refine=11,
                        x_end=x_end, atol=atol, rtol=rtol, max_step=max_step,
                        verbose=verbose, use_relative_residual=use_relative_residual
                    )
                    
                    if u1_refined is not None:
                        # 计算与目标范围中值的距离
                        distance = abs(num_rel_refined - target_num_rel_center)
                        # 优先选择在目标范围内的解，其次选择距离目标中值更近的解
                        in_target_range = target_num_rel_min <= num_rel_refined <= target_num_rel_max
                        current_in_range = target_num_rel_min <= best_num_rel <= target_num_rel_max
                        
                        is_better = False
                        if in_target_range and not current_in_range:
                            # 新解在目标范围内，当前解不在，选择新解
                            is_better = True
                        elif not in_target_range and current_in_range:
                            # 新解不在目标范围内，当前解在，保持当前解
                            is_better = False
                        elif in_target_range and current_in_range:
                            # 两者都在目标范围内，选择距离中值更近的
                            is_better = distance < best_distance
                        else:
                            # 两者都不在目标范围内，选择距离中值更近的
                            is_better = distance < best_distance
                        
                        if is_better:
                            best_u1 = u1_refined
                            best_sol = sol_refined
                            best_x_sonic = x_sonic_refined
                            best_y_sonic = y_sonic_refined
                            best_num_rel = num_rel_refined
                            best_distance = distance
                
                # 检查是否找到更好的解（更接近目标范围）
                if best_u1 is not None and best_distance < abs(num_rel_current - target_num_rel_center):
                    num_rel_old = num_rel_current
                    u1_current = best_u1
                    sol_current = best_sol
                    x_sonic_current = best_x_sonic
                    y_sonic_current = best_y_sonic
                    num_rel_current = best_num_rel
                    
                    if verbose:
                        print(f"[二次精准搜索] 改进: num_rel 从 {num_rel_old:.6e} 变为 {num_rel_current:.6e}")
                    
                    # 如果已达到目标范围，停止
                    if target_num_rel_min <= num_rel_current <= target_num_rel_max:
                        if verbose:
                            print(f"[二次精准搜索] 达到目标范围！{target_num_rel_min:.1e} <= num_rel={num_rel_current:.6e} <= {target_num_rel_max:.1e}")
                        break
                    
                    # 在更小的范围内重新扫描，识别新的子区间
                    # 缩小搜索范围到当前解附近（使用找到最佳解的子区间范围的一半）
                    # 找到包含最佳解的子区间
                    best_interval_range = None
                    for u1_left_sub, u1_right_sub, reason_sub in refinement_intervals:
                        if u1_left_sub <= best_u1 <= u1_right_sub:
                            best_interval_range = (u1_right_sub - u1_left_sub) * 0.5
                            break
                    
                    if best_interval_range is None:
                        # 如果找不到，使用默认范围
                        best_interval_range = 1.0
                    
                    u1_left_new = u1_current - best_interval_range
                    u1_right_new = u1_current + best_interval_range
                    
                    # 重新扫描以识别新的子区间
                    n_scan_new = 20
                    u1_scan_new = np.linspace(u1_left_new, u1_right_new, n_scan_new)
                    scan_results_new = []
                    
                    for u1 in u1_scan_new:
                        try:
                            # 设置当前尝试的波速为 u_CJ_for_wall（用于壁面项计算）
                            model.u_CJ_for_wall = u1
                            u_p1_local = u1
                            y0 = mf.make_post_shock_initial_state(
                                model, rho1, p1, u1,
                                N_p1, m_p1, u_p1_local, T_p1,
                                Y1_dict
                            )
                            sol, x_sonic, y_sonic, reached, q_plus_max_scan, q_minus_max_scan = mf.integrate_to_sonic(
                                model, y0, x_start=0.0, x_end=x_end,
                                target_Ma2=mf.TARGET_MA2,
                                atol=atol, rtol=rtol, max_step=max_step
                            )
                            
                            if not sol.success or not reached:
                                scan_results_new.append({
                                    'u1': u1,
                                    'num_rel': np.nan,
                                    'reached': False,
                                })
                                continue
                            
                            num_rel = model.sonic_residual(y_sonic, relative=use_relative_residual,
                                                         q_plus_max=q_plus_max_scan, q_minus_max=q_minus_max_scan)
                            scan_results_new.append({
                                'u1': u1,
                                'num_rel': num_rel,
                                'reached': True,
                            })
                        except Exception as e:
                            scan_results_new.append({
                                'u1': u1,
                                'num_rel': np.nan,
                                'reached': False,
                            })
                    
                    # 根据新的扫描结果识别子区间
                    refinement_intervals = identify_refinement_intervals(scan_results_new, target_num_rel=target_num_rel_center)
                    
                    if not refinement_intervals:
                        if verbose:
                            print(f"[二次精准搜索] 未找到新的子区间，停止迭代")
                        break
                else:
                    if verbose:
                        print(f"[二次精准搜索] 未找到更好的解，停止迭代")
                    break
            
            all_roots.append(u1_current)
            all_solutions.append((sol_current, x_sonic_current, y_sonic_current))
    
    return all_roots, all_solutions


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
    u_p1 = 0.0             # 实验室系中颗粒初始静止，但已经失去作用，因为函数中强制执行了 u_p1 = u1
    
    # 固相密度
    rho_Al = 2700.0        # [kg/m^3]
    rho_Al2O3 = 4000.0     # [kg/m^3] 近似
    
    # ================== 构造模型 ==================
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
    
    model = mf.DFDModel(
        mech="h2o2.yaml",
        gamma=1.29,  # 生效
        # ====== 壁面摩擦 / 热损失参数 ======
        lambda_w=lambda_w,
        T0_wall=T0_wall,
        u_CJ_for_wall=u_CJ_for_wall,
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
        c_p_solid=c_Al,  # Al 的比热
        c_Al2O3=c_Al2O3,  # Al2O3 的比热
        q_surf=3.5e7,
        d_p0=d_p0_input,
        T_ignition=T_ignition,  # 点火温度阈值
        # 固相内部初始组成：全是 Al
        Y_Al0=0.085,
        Y_Al2O30=0.915,
        rho_Al=rho_Al,
        rho_Al2O3=rho_Al2O3,
    )
    
    # ================== 由输入参数自动生成上游条件 ==================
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
    
    # 打印一下，便于你核对
    print("===== 上游初始条件（由输入参数自动计算）=====")
    print(f"rho1 = {rho1:.4f} kg/m^3")
    print(f"p1   = {p1:.4e} Pa")
    print(f"T1   = {T1:.1f} K")
    print(f"Y1(H2) = {Y1_dict['H2']:.5f}, Y1(O2) = {Y1_dict['O2']:.5f}, Y1(N2) = {Y1_dict['N2']:.5f}")
    print(f"m_p1  = {m_p1:.3e} kg, N_p1 = {N_p1:.3e} 1/m^3, d_p0 = {d_p0_input:.3e} m")
    print("==========================================\n")
    
    
    # ================== 自动搜索 ==================
    u1_min = 1657.1
    u1_max = 1657.6
    x_end  = 0.05
    atol = 1e-9
    rtol = 1e-7
    max_step = 1e-4
    
    all_roots, all_solutions = auto_search_CJ_solutions(
        model,
        rho1, p1,
        N_p1, m_p1, u_p1, T_p1,
        Y1_dict,
        u1_min, u1_max,
        n_scan=51,          # 粗扫描点数
        n_refine=21,        # 每个有希望区间内的加密点数
        x_end=x_end,
        atol=atol, rtol=rtol, max_step=max_step,
        verbose=True,
        use_relative_residual=True,
    )
    
    print("\n" + "=" * 60)
    print("最终结果")
    print("=" * 60)
    if not all_roots:
        print("在给定区间内没有找到任何声点正则根")
    else:
        print(f"找到 {len(all_roots)} 个精修后的解：")
        for idx, (u1_root, (sol_root, x_sonic_root, y_sonic_root)) in enumerate(
            zip(all_roots, all_solutions)
        ):
            print(f"  [解 {idx+1}] u1_CJ = {u1_root:.6g} m/s, x_sonic = {x_sonic_root:.4e} m")
            
            # 计算解的详细信息
            aux_sonic = model._aux_from_state(y_sonic_root)
            num_abs = model.sonic_residual(y_sonic_root, relative=False)
            
            # 计算整个积分过程中的 q_plus_max 和 q_minus_max（全局最大值）
            q_plus_max = 0.0
            q_minus_max = 0.0
            for i in range(sol_root.y.shape[1]):
                q_plus, q_minus = model.compute_q_plus_minus(sol_root.y[:, i])
                q_plus_max = max(q_plus_max, q_plus)
                q_minus_max = max(q_minus_max, q_minus)
            
            # 使用全局最大值计算相对残差
            num_rel = model.sonic_residual(y_sonic_root, relative=True,
                                          q_plus_max=q_plus_max, q_minus_max=q_minus_max)
            print(f"        num_abs = {num_abs:.6e}, num_rel = {num_rel:.6e}")
            print(f"        Tc = {aux_sonic['T_c']:.2f} K, Tp = {aux_sonic['T_p']:.2f} K")
            print(f"        uc = {aux_sonic['u_c']:.2f} m/s, up = {aux_sonic['u_p']:.2f} m/s")
            print(f"        d_p = {aux_sonic['d_p']:.6e} m")
            # 检查是否在目标范围内
            target_num_rel_min = 1e-5
            target_num_rel_max = 3e-5
            if target_num_rel_min <= num_rel <= target_num_rel_max:
                print(f"        ✓ 满足精度要求 ({target_num_rel_min:.1e} <= num_rel <= {target_num_rel_max:.1e})")
            elif num_rel < target_num_rel_min:
                print(f"        ⚠ num_rel 过小 (num_rel < {target_num_rel_min:.1e})")
            else:
                print(f"        ✗ num_rel 超出目标范围 (num_rel > {target_num_rel_max:.1e})")
