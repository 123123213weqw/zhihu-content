#!/usr/bin/env python3
"""文章里的数都在这里算一遍。每个输入都标了出处和证据等级。

  【官方】   沐曦招股说明书 (2025 年 4 月申报稿) 和首轮审核问询的回复 (上交所, 2025-08-27)。
             引文和页码沿用 articles/metax-c500/calc.py 里已经核对过的原话。
  【真卡】   MetaX C550 上 macainfo 的读数 (bench/macainfo_c550.txt, 2026-12-14 读, MACA 3.10.1.11)。只读查询。
  【工具链】 节点上 /opt/maca/include/mctlass/arch/maca_mma.h 的片段类型; mxcc -S --emit-llvm 的输出 (bench/probe_ir.txt)
  【文档】   沐曦开发者文档: 曦思 N260 的 macainfo 输出 (《运行时API编程指南》, 转引自 articles/metax-mxmaca)
  【平台】   模力方舟 (moark.com) 的 C500 文档, 自称引自官方数据的理论峰值, 对象是 OAM 形态
  【待补】   用户转述的一个数 (568.4 TOPS), 没找到脚本和原始输出, 只能做自洽性检验
  【第三方】 沐曦开发者社区上的转载文章《从手写DSP汇编到GPU算子》系列 (原文来自公众号「AI新手学习笔记」,
             2026-09-19 起, 由「沐曦软件开源」官方账号 2026-09-30 转载; 是第三方作者的文章, 不是沐曦的规格书):
             (三) 硬核摸底沐曦C500  developer.metax-tech.com/blog/ety3li6iwtgqhzjlb1g11ct2
                  用 mcGetDeviceProperties 在 C500 上读到: 每个 AP 131072 个寄存器, 2048 个线程, 64 KB 共享内存;
                  文中把 XCORE 的三类单元写作 Scalar Unit / Vector Unit / Tensor Unit, 说的是照"沐曦C500的系统架构图"
             (四) 解剖C500编译链路  developer.metax-tech.com/blog/w41wptpgwba1x7twjctj8kk8
                  mxcc -resource-usage 的输出格式: "Used 6 MTregisters, 12 STregisters, 0 bytes shared mem", "MaxWarps/PEU : 8"
             两篇都没有 568.4 这个数, 也没有任何 TOPS 数字。
  推算      这里的计算, 前提写在注释里

Run:  python3 calc.py  ->  bench/calc_summary.json
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}

# ---------------------------------------------------------------- 1. 设备: 真卡和官方文档的 N260 放在一起
c550 = {                                    # 【真卡】
    "chip": "XCORE1002", "aps": 104, "peus_per_ap": 4, "wave": 64,
    "max_waves_per_ap": 32, "max_workitems_per_ap": 2048, "workgroup_max": 1024,
    "lds_kb": 64, "l1_kb": 32, "l2_kb": 8192, "max_clock_mhz": 1600,
    "fast_f16": True, "dpcs": 8, "chip_id": "0x4000", "cacheline_b": 128,
}
n260 = {                                    # 【文档】曦思 N260 的 macainfo
    "chip": "XCORE1020", "aps": 56, "peus_per_ap": 4, "wave": 64,
    "max_waves_per_ap": 32, "max_workitems_per_ap": 2048, "workgroup_max": 1024,
    "lds_kb": 64, "l1_kb": 32, "l2_kb": 8192, "max_clock_mhz": 1600,
    "fast_f16": False,
}
out["device"] = {
    "c550": c550, "n260": n260,
    "same_keys": sorted(k for k in n260 if c550[k] == n260[k]),
    "diff_keys": {k: {"c550": c550[k], "n260": n260[k]} for k in n260 if c550[k] != n260[k]},
    "aps_ratio": round(c550["aps"] / n260["aps"], 3),
    "threads_per_ap": c550["max_waves_per_ap"] * c550["wave"],
    "waves_per_peu": c550["max_waves_per_ap"] // c550["peus_per_ap"],
    "threads_per_peu": c550["max_workitems_per_ap"] // c550["peus_per_ap"],
    "aps_per_dpc": c550["aps"] / c550["dpcs"],
}

# ---------------------------------------------------------------- 2. 一条矩阵指令
M, N, K16 = 16, 16, 16
mac_instr = M * N * K16
out["instruction"] = {
    "shape": "16x16x16", "macs": mac_instr, "ops": 2 * mac_instr,
    "macs_per_thread": mac_instr // c550["wave"],
    "accumulators_per_thread": 4, "accumulators_total": 4 * c550["wave"], "accumulators_cover": f"{M}x{N}={M*N}",
    "a_elems_total": 4 * c550["wave"], "b_elems_total": 4 * c550["wave"],
    "nvidia_ampere_m16n8k16_macs": 16 * 8 * 16, "nvidia_macs_per_thread": 16 * 8 * 16 // 32,
    "threads_per_instruction_c550": c550["wave"], "threads_per_instruction_nvidia": 32,
}

# ---------------------------------------------------------------- 3. 峰值和它隐含的结构
aps = c550["aps"]
peak_oam = {"bf16_tflops": 280, "tf32_tflops": 140, "int8_tops": 560, "fp32_vector_tflops": 18, "fp32_matrix_tflops": 36}   # 【平台】
peak_card = {"fp32_tflops": 15, "fp16_tflops": 240, "int8_tops": 512}                                                      # 另一组流传的数
ASSUME_BF16_MAC_PER_CYCLE = 1024        # 推算的前提: 每个 AP 每周期 1024 次 BF16 乘加, 即一条 16x16x16 指令占 4 个周期
ASSUME_INT8_MAC_PER_CYCLE = 2048        # INT8 是 BF16 的两倍
ASSUME_VECTOR_LANES = 64                # 推算的前提: 每个 AP 有 64 条 FP32 通路
def mac_per_s(x):                       # 峰值换成每个 AP 每秒多少次乘加
    return x * 1e12 / 2 / aps
out["peak"] = {
    "assumptions": {"bf16_mac_per_cycle_per_ap": ASSUME_BF16_MAC_PER_CYCLE, "int8_mac_per_cycle_per_ap": ASSUME_INT8_MAC_PER_CYCLE,
                    "vector_lanes_per_ap": ASSUME_VECTOR_LANES},
    "mac_per_s_per_ap": {k: f"{mac_per_s(v):.4e}" for k, v in peak_oam.items()},
    # 让各峰值成立的频率 (按上面每周期乘加数的前提; FP32 矩阵没有自然的前提, 不反推)
    "ghz_implied": {"bf16": round(mac_per_s(280) / ASSUME_BF16_MAC_PER_CYCLE / 1e9, 3),
                    "tf32": round(mac_per_s(140) / (ASSUME_BF16_MAC_PER_CYCLE / 2) / 1e9, 3),
                    "int8": round(mac_per_s(560) / ASSUME_INT8_MAC_PER_CYCLE / 1e9, 3),
                    "fp32_vector": round(mac_per_s(18) / ASSUME_VECTOR_LANES / 1e9, 3)},
    # 换个方向: 取 BF16 反推出来的频率 (约 1.315 GHz), 每个峰值等于每个 AP 每周期多少次乘加
    "mac_per_cycle_at_bf16_clock": {k: round(mac_per_s(v) / (mac_per_s(280) / ASSUME_BF16_MAC_PER_CYCLE), 1) for k, v in peak_oam.items()},
    # 真卡的最高频率是 1600 MHz: 峰值要成立, 每个 AP 每周期至少做这么多次乘加 (下限, 再向上取到 2 的幂)
    "min_mac_per_cycle_at_1600mhz": {k: {"raw": round(mac_per_s(v) / 1.6e9, 1),
                                         "pow2": 2 ** math.ceil(math.log2(mac_per_s(v) / 1.6e9))}
                                     for k, v in peak_oam.items()},
    "card_set_ghz": {"fp32": round(peak_card["fp32_tflops"] * 1e12 / 2 / aps / ASSUME_VECTOR_LANES / 1e9, 3),
                     "fp16": round(peak_card["fp16_tflops"] * 1e12 / 2 / aps / ASSUME_BF16_MAC_PER_CYCLE / 1e9, 3)},
    "tensor_over_vector": {"bf16": round(280 / 18, 1), "int8": round(560 / 18, 1)},
    "int8_over_bf16": round(560 / 280, 2), "bf16_over_tf32": round(280 / 140, 2), "bf16_over_fp32_matrix": round(280 / 36, 2),
    # 在上面每周期乘加数的前提下, 一条 16x16x16 指令在一个 AP 上平均占几个周期
    "cycles_per_instruction_assumed": {"bf16": round(mac_instr / ASSUME_BF16_MAC_PER_CYCLE, 2),
                                       "int8": round(mac_instr / ASSUME_INT8_MAC_PER_CYCLE, 2),
                                       "fp32_matrix_16x16x4": round(16 * 16 * 4 / (ASSUME_BF16_MAC_PER_CYCLE / 4), 2)},
}

# ---------------------------------------------------------------- 4. 568.4 TOPS: 只能做自洽性检验 【待补]
tops_user = 568.4
ghz_if_int8_2048 = tops_user * 1e12 / 2 / aps / ASSUME_INT8_MAC_PER_CYCLE / 1e9
out["user_figure_568"] = {
    "value_tops": tops_user, "status": "出处待补: 没找到脚本和原始输出",
    "over_spec_560": round(tops_user / 560, 4),
    "mac_per_s_per_ap": f"{tops_user * 1e12 / 2 / aps:.4e}",
    "ghz_if_2048_mac_per_cycle": round(ghz_if_int8_2048, 3),
    "ghz_if_1024_mac_per_cycle": round(tops_user * 1e12 / 2 / aps / 1024 / 1e9, 3),
    "exceeds_max_clock_if_1024": tops_user * 1e12 / 2 / aps / 1024 / 1e9 > c550["max_clock_mhz"] / 1e3,
    "min_mac_per_cycle_at_1600mhz": round(tops_user * 1e12 / 2 / aps / 1.6e9, 1),
    # 同一个频率下, 其余峰值会是多少 (和平台文档的 280 / 18 对比)
    "bf16_tflops_at_same_clock": round(aps * ASSUME_BF16_MAC_PER_CYCLE * 2 * ghz_if_int8_2048 * 1e9 / 1e12, 1),
    "fp32_vector_tflops_at_same_clock": round(aps * ASSUME_VECTOR_LANES * 2 * ghz_if_int8_2048 * 1e9 / 1e12, 2),
    "cycles_per_instruction_if_2048": round(mac_instr / ASSUME_INT8_MAC_PER_CYCLE, 2),
    "instructions_per_s_per_ap": f"{tops_user * 1e12 / 2 / mac_instr / aps:.4e}",
}

# ---------------------------------------------------------------- 5. 和 A100 放在一起 (A100 的数是 NVIDIA Ampere 白皮书的)
a100 = {"sms": 108, "bf16_mac_per_cycle": 1024, "boost_ghz": 1.41, "int8_tops": 624}
out["a100"] = {
    "bf16_tflops": round(a100["sms"] * a100["bf16_mac_per_cycle"] * 2 * a100["boost_ghz"] / 1e3, 1),
    "c550_over_a100": {"bf16": round(280 / 312, 3), "int8": round(560 / a100["int8_tops"], 3)},
    "tensor_cores_per_sm": 4, "peus_per_ap": c550["peus_per_ap"],
}

# ---------------------------------------------------------------- 6. 寄存器堆: 第三方的读数和沐曦算子库注释对不对得上
REGS_PER_AP = 131072                      # 【第三方】(三) 篇: prop.regsPerMultiprocessor
WAVES_ON_ONE_PEU = 4                      # 【官方-代码】mcoplib GPTQ 核函数文件头的注释: 块大小 256 (4 条波前) 要落在同一个 PEU 上,
MTREG_LIMIT_IN_COMMENT = 128              #   共享内存不超过 16K, MTRegisters 小于 128
SMEM_LIMIT_KB_IN_COMMENT = 16
regs_per_peu = REGS_PER_AP // c550["peus_per_ap"]
out["register_file"] = {
    "regs_per_ap_third_party": REGS_PER_AP,
    "regs_per_thread_at_full_occupancy": REGS_PER_AP // c550["max_workitems_per_ap"],
    "regs_per_peu_if_split_evenly": regs_per_peu,
    "comment_check": {
        "4_waves_x_64_threads_x_128_regs": WAVES_ON_ONE_PEU * c550["wave"] * MTREG_LIMIT_IN_COMMENT,
        "fits_one_peu": WAVES_ON_ONE_PEU * c550["wave"] * MTREG_LIMIT_IN_COMMENT <= regs_per_peu,
        "smem_4_waves_x_16kb": WAVES_ON_ONE_PEU * SMEM_LIMIT_KB_IN_COMMENT, "smem_per_ap_kb": c550["lds_kb"],
    },
    "8_waves_per_peu_x_64_threads_x_64_regs": (c550["max_waves_per_ap"] // c550["peus_per_ap"]) * c550["wave"] * (REGS_PER_AP // c550["max_workitems_per_ap"]),
}

# ---------------------------------------------------------------- 7. 568 TOPS 摊到每个 AP, 每个周期
f_read = tops_user * 1e12 / 2 / aps / ASSUME_INT8_MAC_PER_CYCLE / 1e9
per_ap = tops_user * 1e12 / 2 / aps
out["breakdown_568"] = {
    "tops_per_ap": round(tops_user / aps, 3),
    "mac_per_s_per_ap": f"{per_ap:.4e}", "mac_per_s_per_peu": f"{per_ap / c550['peus_per_ap']:.4e}",
    "mac_per_s_per_thread_slot": f"{per_ap / c550['max_workitems_per_ap']:.4e}",
    "instr_per_s_per_ap": f"{per_ap / mac_instr:.4e}",
    "ghz_at_2048_mac_per_cycle": round(f_read, 4),
    "cycles_per_instruction_int8": round(mac_instr / ASSUME_INT8_MAC_PER_CYCLE, 2),
    "instr_per_cycle_per_ap": round(per_ap / mac_instr / (f_read * 1e9), 4),
    # 三套数放在一起: PCIe 板卡那一套, OAM 那一套, 这个读数
    "three_sets": {
        "pcie_card": {"bf16": 240, "int8": 480, "fp32_vector": 15, "ghz": 1.127},
        "oam_module": {"bf16": 280, "int8": 560, "fp32_vector": 18, "ghz": round(mac_per_s(280) / ASSUME_BF16_MAC_PER_CYCLE / 1e9, 3)},
        "reading": {"bf16_same_clock": round(aps * ASSUME_BF16_MAC_PER_CYCLE * 2 * f_read * 1e9 / 1e12, 1), "int8": tops_user,
                    "fp32_vector_same_clock": round(aps * ASSUME_VECTOR_LANES * 2 * f_read * 1e9 / 1e12, 2), "ghz": round(f_read, 3)},
    },
    # 同一频率下算出的 BF16 / FP32 峰值, 和平台文档的 280 / 18 差多少
    "bf16_same_clock_over_spec": round(aps * ASSUME_BF16_MAC_PER_CYCLE * 2 * f_read * 1e9 / 1e12 / 280, 4),
    "fp32_same_clock_over_spec": round(aps * ASSUME_VECTOR_LANES * 2 * f_read * 1e9 / 1e12 / 18, 4),
    "clock_headroom_to_1600mhz": round(1600 / (f_read * 1e3), 3),
    "int8_tops_at_1600mhz_if_2048": round(aps * ASSUME_INT8_MAC_PER_CYCLE * 2 * 1.6e9 / 1e12, 1),
}

# ---------------------------------------------------------------- 8. 峰值阶梯: 每条通路每个 AP 每周期做多少次乘加
rate = out["peak"]["mac_per_cycle_at_bf16_clock"]
shapes = {"int8": 16 * 16 * 16, "bf16": 16 * 16 * 16, "tf32": 16 * 16 * 8, "fp32_matrix": 16 * 16 * 4}
out["ladder"] = {
    "clock_ghz": out["peak"]["ghz_implied"]["bf16"],
    "mac_per_cycle_per_ap": {k: round(v) for k, v in rate.items()},
    "mac_per_cycle_per_peu_if_split": {k: round(v / c550["peus_per_ap"]) for k, v in rate.items()},
    "cycles_per_instruction": {k: round(shapes[k] / rate[k + ("_tflops" if k != "int8" else "_tops")], 2) for k in shapes},
    "peak_ratio_over_fp32_vector": {k: round(peak_oam[k] / peak_oam["fp32_vector_tflops"], 1) for k in peak_oam},
}

# ---------------------------------------------------------------- 9. 这个峰值什么时候用得上
W_INT8 = 27e9                               # 推算: 27B 模型按每个参数 1 字节估, 约 27 GB 权重
BW_READ = 1654e9                            # 第三方在 C500 上量的读带宽上限 (沿用 articles/metax-c500)
def util(m, flops, bytes_per_param):        # 权重流式读一遍的 GEMM: 每个权重字节做 2M/bytes 次运算
    return min(1.0, 2 * m / bytes_per_param / (flops / BW_READ))
ms = [1, 8, 32, 64, 128, 256, 512, 2048]
out["when_it_matters"] = {
    "weights_bytes_int8_27b": W_INT8, "read_bw_bps_third_party": BW_READ,
    "t_read_ms": round(W_INT8 / BW_READ * 1e3, 2),
    "t_compute_ms_m1": round(2 * W_INT8 / (tops_user * 1e12) * 1e3, 4),
    "util_m1": round(2 * W_INT8 / (tops_user * 1e12) / (W_INT8 / BW_READ), 4),
    "ridge_int8_flop_per_byte": round(tops_user * 1e12 / BW_READ, 1),
    "ridge_bf16_flop_per_byte": round(280e12 / BW_READ, 1),
    "m_saturation_int8": math.ceil(tops_user * 1e12 / BW_READ / 2),      # INT8: 每个参数 1 字节
    "m_saturation_bf16": math.ceil(280e12 / BW_READ / 2 * 2),            # BF16: 每个参数 2 字节
    "util_by_m": {m: {"int8": round(util(m, tops_user * 1e12, 1), 3), "bf16": round(util(m, 280e12, 2), 3)} for m in ms},
    "tok_s_upper_bound_m1_int8": round(1 / (W_INT8 / BW_READ), 1),
    "one_4096_gemm_ms": {k: round(2 * 4096 ** 3 / (v * 1e12) * 1e3, 3) for k, v in (("int8", tops_user), ("bf16", 280))},
}

# ---------------------------------------------------------------- 10. 寄存器墙: 每线程寄存器数和驻留波前数
def waves_by_regs(r):
    return min(REGS_PER_AP // (c550["wave"] * r), c550["max_waves_per_ap"])
out["occupancy"] = {
    "by_regs": {r: {"waves": waves_by_regs(r), "occupancy": round(waves_by_regs(r) / c550["max_waves_per_ap"], 3)}
                for r in (16, 32, 48, 64, 96, 128, 192, 256, 512, 1024)},
    "add_example": {"mtregs": 6, "waves_if_register_limited": REGS_PER_AP // (c550["wave"] * 6), "cap": c550["max_waves_per_ap"]},
}

# ---------------------------------------------------------------- 11. 一条波前算多大的块,每个线程要多少寄存器
# 片段大小是官方的 (文档和 mctlass 头文件): 每条指令每线程 4 个累加器; A 和 B 各 4 个数,
# BF16 打包成 2 个 32 位寄存器, INT8 是 1 个。只数主循环里的累加器和两个片段。
def frag_regs(r, c, regs_per_ab):
    mr, nc = r // 16, c // 16
    return 4 * mr * nc + regs_per_ab * mr + regs_per_ab * nc
blocks = [(32, 32), (64, 64), (128, 64), (128, 128)]
def waves_for(r):
    return min(REGS_PER_AP // (c550["wave"] * r), c550["max_waves_per_ap"])
out["fragment_budget"] = {
    "formula": "R = 4*(r/16)*(c/16) + p*(r/16) + p*(c/16), p = 2 for BF16, 1 for INT8",
    "rows": [{"block": f"{r}x{c}", "bf16_regs": frag_regs(r, c, 2), "bf16_waves_per_ap": waves_for(frag_regs(r, c, 2)),
              "int8_regs": frag_regs(r, c, 1), "int8_waves_per_ap": waves_for(frag_regs(r, c, 1))} for r, c in blocks],
}

# ---------------------------------------------------------------- 12. 摊到每个线程槽位,每个周期轮到几次乘加
slots = c550["max_workitems_per_ap"]
out["per_thread_slot"] = {
    "slots_per_ap": slots, "vector_lanes_per_ap": ASSUME_VECTOR_LANES,
    "mac_per_cycle_per_slot": {k: round(v / slots, 4) for k, v in rate.items()},
    "vector_share": f"1/{slots // ASSUME_VECTOR_LANES}",
    "ratio_int8_over_vector": round(rate["int8_tops"] / rate["fp32_vector_tflops"], 1),
}

os.makedirs(os.path.join(HERE, "bench"), exist_ok=True)
with open(os.path.join(HERE, "bench", "calc_summary.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
