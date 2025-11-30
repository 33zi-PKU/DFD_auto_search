"""
高效计算 H2/air 诱导期 (ignition delay) 的工具

特点：
- 使用 Cantera 自带的 ReactorNet.step() 自适应步长
- 默认只返回一个标量 t_ind（温升达到 dT 的时间），可选返回时间-温度历史
- 机理文件只加载一次，适合扫 (T, P, phi) 网格生成 t_ind 查找表
"""

import numpy as np
import cantera as ct


class InductionTimeCalculator:
    """
    诱导期计算器：给定 (phi, O2_fraction, T0, P0) 计算温升 ΔT 对应的点火延迟时间。

    使用方式：
        calc = InductionTimeCalculator(mech="h2o2.yaml", const_p=True)
        t_ind, hist = calc.ignition_delay_Trise(phi=0.6, O2_fraction=0.21,
                                                T0=1500.0, P0=20*ct.one_atm,
                                                dT=50.0, t_end=1e-2,
                                                return_history=True)
    """

    def __init__(
        self,
        mech: str = "h2o2.yaml",
        const_p: bool = True,
        rtol: float = 1e-6,
        atol: float = 1e-15,
        inert_species: str = "N2",
    ):
        """
        参数:
            mech:       Cantera 机理文件名
            const_p:    True 用定压反应器 (IdealGasConstPressureReactor)
                        False 用定容反应器 (IdealGasReactor)
            rtol, atol: ReactorNet 的相对 / 绝对误差容差
            inert_species: 惰性气体名称，默认 'N2'
        """
        self.gas = ct.Solution(mech)
        self.const_p = const_p
        self.rtol = rtol
        self.atol = atol
        self.inert_species = inert_species

        # 检查惰性物种是否存在
        if inert_species not in self.gas.species_names:
            raise ValueError(
                f"机理 {mech} 中不存在惰性物种 '{inert_species}'，"
                f"可改用其它名称或修改 inert_species 参数。"
            )

    # ------------------------------------------------------------------
    # 混合物组成：给定 phi 和 氧在氧化剂中的摩尔分数
    # ------------------------------------------------------------------
    def calculate_mixture_composition(
        self,
        phi: float,
        O2_fraction: float,
    ):
        """
        计算 H2/air 混合物的初始摩尔分数 (X).

        假定氧化剂只有 O2 + 惰性（默认 N2）两种：
            air = O2_fraction * O2 + (1 - O2_fraction) * inert

        对应化学计量：2 H2 + O2 -> 2 H2O
        phi = (H2/O2) / (H2/O2)_stoich = (H2/O2) / 2
        => H2/O2 = 2*phi

        为了简单，我们令 O2_moles = 1，则 H2_moles = 2*phi，
        惰性摩尔数由空气组成和 O2_moles 推出。
        """
        if not (0.0 < O2_fraction < 1.0):
            raise ValueError("O2_fraction 必须在 (0,1) 之间，例如空气为 0.21")

        inert_fraction = 1.0 - O2_fraction

        # 氧化剂（O2 + inert）中各组分比例
        oxidizer_total = O2_fraction + inert_fraction
        O2_ratio = O2_fraction / oxidizer_total
        inert_ratio = inert_fraction / oxidizer_total

        # 设 O2_moles = 1，则 H2_moles = 2*phi（按化学计量）
        O2_moles = 1.0
        H2_moles = 2.0 * phi
        inert_moles = O2_moles / O2_ratio * inert_ratio

        total_moles = H2_moles + O2_moles + inert_moles

        X_H2 = H2_moles / total_moles
        X_O2 = O2_moles / total_moles
        X_inert = inert_moles / total_moles

        return {
            "H2": X_H2,
            "O2": X_O2,
            self.inert_species: X_inert,
        }

    # ------------------------------------------------------------------
    # 单点诱导期计算：温升 ΔT 判据
    # ------------------------------------------------------------------
    def ignition_delay_Trise(
        self,
        phi: float,
        O2_fraction: float,
        T0: float,
        P0: float,
        dT: float = 50.0,
        t_end: float = 1.0,
        return_history: bool = False,
        max_steps: int = 100000,
    ):
        """
        计算在 (phi, O2_fraction, T0, P0) 下，温升达到 dT 所需时间。

        参数:
            phi:           氢气当量比
            O2_fraction:   氧气在空气中的摩尔分数 (例如 0.21)
            T0:            初始温度 [K]
            P0:            初始压强 [Pa]
            dT:            诱导期判据：温度相对初始升高 dT [K]
            t_end:         最大积分时间 [s]，超过则认为未点火，返回 None
            return_history:是否返回时间-温度历史（用于画图/调试）
            max_steps:     保护用的最大步数，防止某些极端情况死循环

        返回:
            t_ind:   诱导时间 [s]，若在 t_end 内未达到 dT 则为 None
            history: 若 return_history=True，则为 dict:
                      {
                        "times": np.ndarray,
                        "temperatures": np.ndarray
                      }
                      否则为 None
        """
        gas = self.gas

        # 设置混合物初始状态
        comp = self.calculate_mixture_composition(phi, O2_fraction)
        gas.TPX = T0, P0, comp

        # 选择定压 / 定容反应器
        if self.const_p:
            reactor = ct.IdealGasConstPressureReactor(gas)
        else:
            reactor = ct.IdealGasReactor(gas)

        sim = ct.ReactorNet([reactor])
        sim.rtol = self.rtol
        sim.atol = self.atol

        T_init = T0
        t = 0.0
        t_prev = 0.0
        T_prev = T_init

        if return_history:
            t_hist = [0.0]
            T_hist = [T_init]
            # 记录各物质浓度（摩尔分数）
            species_names = gas.species_names
            species_concentrations = {name: [] for name in species_names}
            # 记录初始各物质浓度
            for name in species_names:
                idx = gas.species_index(name)
                species_concentrations[name].append(gas.X[idx])
        else:
            t_hist = T_hist = None
            species_names = None
            species_concentrations = None

        t_ind = None

        for step_count in range(max_steps):
            # ReactorNet.step() 由 CVODE 决定内部步长
            try:
                t_prev = t
                T_prev = reactor.T

                t = sim.step()
                T_curr = reactor.T
            except Exception as e:
                # 发生数值问题，返回 None
                print(f"[ignition_delay_Trise] CVODE 积分失败: {e}")
                t_ind = None
                break

            if return_history:
                t_hist.append(t)
                T_hist.append(T_curr)
                # 记录各物质浓度
                for name in species_names:
                    idx = gas.species_index(name)
                    species_concentrations[name].append(gas.X[idx])

            if t >= t_end:
                # 在最大时间内未达到温升阈值
                t_ind = None
                break

            # 检查是否跨过了 ΔT 阈值
            dT_prev = T_prev - T_init
            dT_curr = T_curr - T_init

            if dT_prev < dT <= dT_curr:
                # 为了精度，用一次线性插值估算 t_ind
                if dT_curr > dT_prev + 1e-12:
                    frac = (dT - dT_prev) / (dT_curr - dT_prev)
                    t_ind = t_prev + frac * (t - t_prev)
                else:
                    t_ind = t
                break

        else:
            # 正常循环结束但 max_steps 用完，视为失败
            print("[ignition_delay_Trise] 达到 max_steps 仍未完成，视为未点火")
            t_ind = None

        if return_history:
            # 转换为numpy数组
            species_concentrations_array = {}
            for name in species_names:
                species_concentrations_array[name] = np.array(species_concentrations[name])
            
            history = {
                "times": np.array(t_hist),
                "temperatures": np.array(T_hist),
                "species_concentrations": species_concentrations_array,
                "species_names": species_names,
            }
        else:
            history = None

        return t_ind, history


# ----------------------------------------------------------------------
# 扫描参数网格，生成 t_ind(T, P) 查找表（Zaev 风格表的雏形）
# ----------------------------------------------------------------------
def build_TP_table(
    calc: InductionTimeCalculator,
    T_list,
    P_list,
    phi: float,
    O2_fraction: float = 0.21,
    dT: float = 50.0,
    t_end: float = 1.0,
):
    """
    基于 InductionTimeCalculator 扫描 (T,P) 网格，生成 t_ind(T,P) 表。

    参数:
        calc:        已初始化好的 InductionTimeCalculator 对象
        T_list:      一维温度数组 [K] (升序)
        P_list:      一维压力数组 [Pa] (升序)
        phi:         固定当量比
        O2_fraction: O2 摩尔分数，默认 0.21 (空气)
        dT:          温升阈值 [K]
        t_end:       单个点的最大积分时间 [s]

    返回:
        table: dict 包含
            {
                "T_grid": np.ndarray,   # shape(nT,)
                "P_grid": np.ndarray,   # shape(nP,)
                "t_ind":  np.ndarray,   # shape(nT, nP), 未点火则为 np.nan
                "phi":    phi,
                "O2_fraction": O2_fraction,
                "dT": dT,
                "t_end": t_end,
            }
    """
    T_grid = np.asarray(T_list, dtype=float)
    P_grid = np.asarray(P_list, dtype=float)

    nT = T_grid.size
    nP = P_grid.size

    t_ind_table = np.full((nT, nP), np.nan)

    for i, T0 in enumerate(T_grid):
        for j, P0 in enumerate(P_grid):
            print(
                f"计算 t_ind: phi={phi:.3f}, O2={O2_fraction:.3f}, "
                f"T0={T0:.1f}K, P0={P0/ct.one_atm:.2f} atm ..."
            )
            t_ind, _ = calc.ignition_delay_Trise(
                phi=phi,
                O2_fraction=O2_fraction,
                T0=T0,
                P0=P0,
                dT=dT,
                t_end=t_end,
                return_history=False,
            )
            if t_ind is not None:
                print(f"  -> t_ind = {t_ind*1e3:.4f} ms")
                t_ind_table[i, j] = t_ind
            else:
                print("  -> 未在 t_end 内达到温升阈值，记为 NaN")

    table = {
        "T_grid": T_grid,
        "P_grid": P_grid,
        "t_ind": t_ind_table,
        "phi": phi,
        "O2_fraction": O2_fraction,
        "dT": dT,
        "t_end": t_end,
    }
    return table


# ----------------------------------------------------------------------
# 示例 main：单点计算 + 简单扫描
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("=== 示例：单点诱导期计算（温升 ΔT=50K） ===")

    phi = 0.6
    O2_fraction = 0.21
    T0 = 1560.4       # K
    P0 = 2516.32e3    # Pa (~ 24.9 atm)

    calc = InductionTimeCalculator(
        mech="h2o2.yaml",
        const_p=True,     # 你也可以改成 False 看定容结果
        rtol=1e-6,
        atol=1e-15,
        inert_species="N2",
    )

    t_ind, history = calc.ignition_delay_Trise(
        phi=phi,
        O2_fraction=O2_fraction,
        T0=T0,
        P0=P0,
        dT=50.0,
        t_end=5e-3,        # 例如最多算 5 ms
        return_history=True,
    )

    if t_ind is not None:
        print(f"\n诱导时间 t_ind = {t_ind*1e3:.4f} ms")
    else:
        print("\n在 t_end 内未达到 50K 温升阈值（视为未点火）")

    # 如需画温度-时间曲线和各物质浓度：
    try:
        import matplotlib.pyplot as plt

        t_ms = history["times"] * 1e3
        T_hist = history["temperatures"]
        species_concentrations = history["species_concentrations"]
        species_names = history["species_names"]
        
        # 如果达到阈值，截断时间轴到诱导时间
        if t_ind is not None:
            mask = t_ms <= t_ind * 1e3
            t_ms_truncated = t_ms[mask]
            T_hist_truncated = T_hist[mask]
        else:
            t_ms_truncated = t_ms
            T_hist_truncated = T_hist

        plt.figure(figsize=(14, 10))
        
        # 子图1：温度随时间变化
        plt.subplot(3, 1, 1)
        plt.plot(t_ms_truncated, T_hist_truncated, "-", linewidth=2)
        plt.axhline(T0 + 50.0, ls="--", label="T0 + 50 K", color='r')
        if t_ind is not None:
            plt.axvline(t_ind * 1e3, ls=":", label=f"t_ind={t_ind*1e3:.3f} ms", color='r')
        plt.xlabel("时间 [ms]")
        plt.ylabel("温度 [K]")
        plt.title("温度随时间变化")
        plt.legend()
        plt.grid(alpha=0.3)
        if t_ind is not None:
            plt.xlim(left=0, right=t_ind*1e3*1.01)
        
        # 子图2：温升随时间变化
        plt.subplot(3, 1, 2)
        temperature_rise = T_hist_truncated - T0
        plt.plot(t_ms_truncated, temperature_rise, "g-", linewidth=2)
        plt.axhline(50.0, ls="--", label="50K阈值", color='r')
        if t_ind is not None:
            plt.axvline(t_ind * 1e3, ls=":", label=f"t_ind={t_ind*1e3:.3f} ms", color='r')
        plt.xlabel("时间 [ms]")
        plt.ylabel("温升 [K]")
        plt.title("温升随时间变化")
        plt.legend()
        plt.grid(alpha=0.3)
        if t_ind is not None:
            plt.xlim(left=0, right=t_ind*1e3*1.01)
        
        # 子图3：归一化的各物质浓度随时间变化
        plt.subplot(3, 1, 3)
        # 使用截断后的时间轴
        if t_ind is not None:
            times_ms_plot = t_ms_truncated
        else:
            times_ms_plot = t_ms
        
        # 计算每个物质的最大浓度，用于归一化
        # 只绘制有显著浓度变化的物质（最大浓度 > 1e-10 且变化幅度 > 1%）
        max_concentrations = {}
        for name in species_names:
            conc = species_concentrations[name]
            # 如果达到阈值，截断浓度数据
            if t_ind is not None:
                conc = conc[:len(times_ms_plot)]
            max_conc = np.max(conc)
            min_conc = np.min(conc)
            # 只显示有显著浓度且有一定变化的物质
            if max_conc > 1e-10 and (max_conc - min_conc) / (max_conc + 1e-30) > 0.01:
                max_concentrations[name] = max_conc
        
        # 按最大浓度排序，优先显示主要物质
        sorted_species = sorted(max_concentrations.items(), key=lambda x: x[1], reverse=True)
        
        # 绘制归一化后的浓度
        n_species = len(sorted_species)
        if n_species > 0:
            colors = plt.cm.tab20(np.linspace(0, 1, min(n_species, 20)))
            if n_species > 20:
                colors = np.concatenate([colors, plt.cm.Set3(np.linspace(0, 1, n_species - 20))])
            
            for i, (name, max_conc) in enumerate(sorted_species):
                normalized_conc = species_concentrations[name] / max_conc
                # 如果达到阈值，截断浓度数据
                if t_ind is not None:
                    normalized_conc = normalized_conc[:len(times_ms_plot)]
                # 只绘制归一化浓度 > 1e-6 的部分，避免噪声
                mask = normalized_conc > 1e-6
                if np.any(mask):
                    plt.plot(times_ms_plot[mask], normalized_conc[mask], label=name, 
                            linewidth=1.5, color=colors[i], alpha=0.8)
            
            plt.xlabel("时间 [ms]")
            plt.ylabel("归一化浓度 (C/C_max)")
            plt.title(f"各物质归一化浓度随时间变化 (显示 {n_species} 种物质)")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=7, ncol=2)
            plt.grid(alpha=0.3)
            plt.yscale('log')  # 使用对数坐标，更好地显示不同数量级
            plt.ylim(bottom=1e-6)  # 设置最小显示值
            if t_ind is not None:
                plt.xlim(left=0, right=t_ind*1e3*1.01)
                plt.axvline(x=t_ind*1e3, color='r', linestyle=':', alpha=0.5)
        else:
            plt.text(0.5, 0.5, '没有检测到显著的物质浓度变化', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.xlabel("时间 [ms]")
            plt.ylabel("归一化浓度 (C/C_max)")
            plt.title("各物质归一化浓度随时间变化")
        
        plt.tight_layout()
        plt.savefig("induction_example.png", dpi=150, bbox_inches='tight')
        print("温度-时间曲线和各物质浓度图已保存为 induction_example.png")
        # plt.show()
    except Exception as e:
        print(f"绘图失败（可能是 matplotlib 未安装）：{e}")

    # 如果你想快速测一小块 (T,P) 表，可示例用：
    # T_grid = np.linspace(1200.0, 1800.0, 4)
    # P_grid = np.array([10, 20, 30]) * ct.one_atm
    # table = build_TP_table(calc, T_grid, P_grid, phi=phi, O2_fraction=O2_fraction,
    #                        dT=50.0, t_end=5e-3)
    # np.savez("t_ind_table_phi0p6.npz", **table)
    # print("t_ind 表已保存为 t_ind_table_phi0p6.npz")
