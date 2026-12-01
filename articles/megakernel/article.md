---
title: Megakernel:把一次 decode 收进一个 kernel。DeepSeek 的 Mega MoE,1.96 倍的账怎么算
topics: []
status: published
url: https://zhuanlan.zhihu.com/p/2111178690939839497
id: 2111178690939839497
created: 2026-12-01
published: 2026-12-01
tags: [megakernel, deepseek, moe, cuda, inference, kernel-fusion]
column: c_2105626406768199400
---

DeepSeek-V4 的技术报告里有一句话:"we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access"。

他们把这个实现开源在 DeepGEMM 里,叫 MegaMoE。8 路专家并行、每个 rank 只送一个 token 的时候,它比不融合快 1.96 倍。

这篇讲这个 kernel 的来龙去脉:为什么会出现,省下的钱怎么算,DeepSeek 自己的门槛是多少,以及怎么接到自己的系统里。

资料分三类,文中分开写。DeepSeek 的报告和 DeepGEMM 的代码,逐句核过。其它系统的论文和博客。由这些推算的数。

## 一、一次 decode 里有几百个 kernel

Hazy Research 在 2025 年 5 月拆过 Llama-3.2-1B:16 层,每层 7 个 kernel,一次前向 112 次发射。

发射本身要钱。他们的测量里,一次发射在 CUDA stream 上约 2.1 微秒,用 CUDA Graph 也只能压到 1.3 微秒。

112 乘 2.1 是 235 微秒。他们算的另一笔更狠:每次 kernel 切换平均停滞 5 微秒,112 次就是 0.56 毫秒。而按 3.35 TB/s 带宽、2.48 GB 权重算,一次前向的理论下限是 0.741 毫秒,实测只有 770 次每秒,也就是 1.299 毫秒。差出来的 0.558 毫秒,和 0.56 几乎一样。

还有尾部。一个 kernel 512 个线程块,在 148 个 SM 的 B200 上要跑 4 波,最后一波只放得下 68 个块,80 个 SM 空转:

$$148 \times \lceil 512 / 148 \rceil - 512 = 80$$

这是单序列、低延迟的场景。时间不是花在算上,是花在等上。

## 二、megakernel 是什么

把整段前向塞进一个 kernel,一次发射,剩下的调度在设备里做。这就是 megakernel,也叫 persistent kernel、monokernel。

名字不统一,做法有三类。

**整网格屏障。** 用 cooperative launch 起一个常驻内核,块之间用 `grid.sync()` 对齐。写法简单,但每次同步都是全员等,和原来 kernel 之间的边界差不多。

**计数器握手。** 每个 SM 拿一串预先排好的指令,靠全局内存里的计数器传递完成信号。谁的数据齐了谁就算,不用全员等。Hazy 的 Llama megakernel 是这一种。

**程序化依赖发射(PDL)。** 不合并 kernel,只让后一个的头部提前跑,和前一个的尾部重叠。CUDA 里是 `cudaTriggerProgrammaticLaunchCompletion` 和 `cudaGridDependencySynchronize` 这一对。

![一张对比示意图。上排是分开发射:七个 kernel 依次排开,标着 RMSNorm、QKV、RoPE、Attn、O、MLP、Add,每个之间有一段灰色间隔,标着 2.1 微秒,每个 kernel 末尾有斜纹表示最后一批线程块跑完、其余 SM 空转。下排是一个 kernel:整段只有一个大方框,里面两行,上行绿色是六个波次的计算,标着第 1 波到第 6 波,下行橙色是 dispatch 和 combine 的通信,两行在时间上错开重叠;框内右上角写着绿色是计算、橙色是通信;中间一个向上箭头标着计数器握手。图注说明这是示意图,不按比例,发射间隔取 H100 上的测量值](images/fig1_timeline.png)

打个比方,分开发射像每个工位干完都要重新排队报到;megakernel 是把工单一次交给车间,工位之间用对讲机。

## 三、省下的三笔钱

**第一笔,发射。** 设一次前向的总计算时间是 $T_{\text{work}}$,$N$ 个 kernel,每次发射 $L$:

$$T_{\text{multi}} = T_{\text{work}} + N L, \qquad T_{\text{mega}} = T_{\text{work}} + L$$

两者一比,加速比是

$$S = \frac{T_{\text{work}} + N L}{T_{\text{work}} + L}$$

Hazy 的数代进去:$N = 112$,$L = 2.1$ 微秒,分子比一次发射多出 111 次,也就是 233 微秒。对一次 1 毫秒的前向,这就是差不多四分之一。

**第二笔,显存往返。** 每两个相邻算子之间,中间结果要写回显存再读出来,一来一回是 $2S$ 字节:

$$\Delta T_{\text{mem}} = \sum_i \frac{2 S_i}{\beta}$$

$\beta$ 是显存带宽。用 DeepSeek V4-Flash 在 batch 512 的一行算:每个 rank 512 个 token,隐藏维 4096,BF16,一个边界是 4.19 MB:

$$S = 512 \times 4096 \times 2 = 4.19\ \text{MB}, \qquad \frac{2S}{3.35\ \text{TB/s}} = 2.5\ \mu\text{s}$$

四个边界十微秒。这一行融合后省下的时间是 106.9 微秒,显存往返只占 9.4%。所以大头不在这里。

**第三笔,重叠。** 设通信时间 $a$,计算时间 $b$。串行是 $a + b$,完全重叠是

$$T_{\text{overlap}} = \max(a, b) \le a + b$$

$a = b$ 时上界正好 2 倍。DeepSeek 实测 1.5 到 1.96 倍,落在这个上界之内。

把三笔拆开看 Flash 在 batch 512 那一行。省下的 106.9 微秒里,五次并成一次省掉四次发射,约 8.4 微秒,占 7.9%;四个边界的显存往返约 10 微秒,占 9.4%;剩下 88.5 微秒,占 82.8%,是通信被计算盖住的收益。三笔里重叠是主项。

## 四、DeepSeek 的门槛:2d

重叠不是免费的,要看算力和带宽的比值。DeepSeek 的报告把它推成了一个很干净的式子。

每个 token 经过一个专家,计算量是 $6hd$:门、上、下三个投影,每个 $h \times d$ 的矩阵乘,一次乘加算两个 FLOP。通信量是 $3h$ 字节:FP8 的 dispatch 一个字节,BF16 的 combine 两个字节。

所以这段计算的算术强度是

$$I = \frac{V_{\text{comp}}}{V_{\text{comm}}} = \frac{6hd}{3h} = 2d$$

$d$ 是中间维。V4-Pro 的 $d = 3072$,强度门槛就是 6144 FLOP/byte;V4-Flash 的 $d = 2048$,门槛 4096。

机器这边,峰值算力 $C$ 除以互连带宽 $B$,是机器平衡。通信被计算完全盖住的条件是

$$\frac{C}{B} \le \frac{V_{\text{comp}}}{V_{\text{comm}}} = 2d$$

换成好用的形式:给定实测算力,需要的互连带宽是

$$B_{\text{req}} = \frac{C_{\text{achieved}}}{2d}$$

V4-Pro 那台机器,每 GB/s 互连能盖住 6.1 TFLOP/s 的计算,报告的原话是 "each GBps of interconnect bandwidth suffices to hide the communication for 6.1 TFLOP/s of compute"。

拿基准表核对。V4-Flash 在 batch 8192 时算力 1928 TFLOPS、互连 499 GB/s,强度是 3864 FLOP/byte,是 4096 门槛的 94.3%。需要 470.7 GB/s,实测 499,是它的 106%。

每一行都贴着门槛:强度是门槛的 94% 到 98%,实测带宽是所需带宽的 102% 到 106%。

![一张柱状图,六根柱子,横轴是 Flash 和 Pro 各自的三个 batch 512、8192、32768,纵轴是实测互连带宽除以所需带宽的百分比,从 90 到 110。六根柱子分别是 103%、106%、106%、102%、105%、105%,都刚刚高过 100 那条红色虚线,虚线标着刚好盖住通信所需](images/fig3_headroom.png)

这就是这个 kernel 的设计位置:带宽再多是浪费,少一点通信就露出来。报告的说法是 "Once bandwidth meets this threshold, it ceases to be the bottleneck"。

## 五、DeepSeek 怎么用

Mega MoE 融合五段:EP dispatch、第一个线性层、SwiGLU、第二个线性层、EP combine。按 PR 的描述,是 "fusing & overlapping dispatch/linear 1/SwiGLU/linear 2/combine into a single mega-kernel, overlapping NVLink communication and tensor core computation"。

两个模型的形状不一样:

| 模型 | 专家数 | top-k | 隐藏维 | 中间维 | 强度门槛 |
|---|---|---|---|---|---|
| V4-Flash | 256 | 6 | 4096 | 2048 | 4096 |
| V4-Pro | 384 | 6 | 7168 | 3072 | 6144 |

流水是按波次做的。专家分成若干波,当前波在算,下一波的数据在搬,算完的专家同时把结果发回去。报告的原话是 "In steady state, computation of current wave, token transfer for the next wave, and result sending of completed experts all proceed concurrently"。

8 路专家并行下的实测:

| 模型 | batch | 时间 (µs) | 算力 (TFLOPS) | 互连 (GB/s) | 加速比 |
|---|---|---|---|---|---|
| Flash | 1 | 56.5 | 5 | 1 | 1.96 |
| Flash | 512 | 146.5 | 1056 | 266 | 1.73 |
| Flash | 8192 | 1283.1 | 1928 | 499 | 1.56 |
| Flash | 32768 | 4855.5 | 2038 | 529 | 1.62 |
| Pro | 1 | 108.1 | 7 | 1 | 1.61 |
| Pro | 512 | 369.6 | 1098 | 182 | 1.54 |
| Pro | 8192 | 2818.5 | 2304 | 393 | 1.50 |
| Pro | 32768 | 10655.2 | 2438 | 417 | 1.54 |

![一张折线图,横轴是每个 rank 的 token 数取对数,从 1 到 32768,纵轴是相对不融合的加速比,从 1.0 到 2.08。蓝线是 V4-Flash,从 1.96 一路降到 1.56,最后回到 1.62;绿线是 V4-Pro,从 1.61 降到 1.50,再回到 1.54。两条线在大 batch 都稳在 1.5 附近,蓝线在小 batch 更高](images/fig2_speedup.png)

读这张表有三点。

小 batch 收益最大,1.96 和 1.61。这时固定开销占比最高,融合省下的发射和握手最值钱。

大 batch 回落到 1.5 倍左右,但没归零。这时计算已经吃满,1.5 倍主要来自通信被计算盖住,以及不再有中间结果的显存往返。报告把这段叫 "1.50~1.73× speedup for general inference workloads"。

省下的绝对时间随 batch 涨。Flash 在 batch 1 省 54.2 微秒,在 32768 省 3.0 毫秒;Pro 在 32768 省 5.75 毫秒。小 batch 省的是比例,大 batch 省的是总量。

## 六、自己怎么接

**DeepGEMM,三步。** README 给的调用是这样:

```python
buffer = deep_gemm.get_symm_buffer_for_mega_moe_inference(
    group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
    mma_type='fp8xfp4',  # Or 'fp8xfp8'
)
l1, l2 = deep_gemm.transform_weights_for_mega_moe_inference(l1_weights, l2_weights)
buffer.x[:num_tokens].copy_(x[0])
buffer.x_sf[:num_tokens].copy_(x[1])
buffer.topk_idx[:num_tokens].copy_(topk_idx)
buffer.topk_weights[:num_tokens].copy_(topk_weights)
deep_gemm.fp8_fp4_mega_moe_inference(y, l1, l2, buffer)
```

先建对称缓冲,把权重换成它要的排布,再把输入和路由结果拷进去,最后调一次。几件事要注意:输入和权重都是 `(data, scale)` 元组;`y` 由调用方预分配成 BF16;要传一个专家并行的通信组;PR 发布时只支持 FP8 x FP4,现在的接口有 `fp8xfp4` 和 `fp8xfp8` 两种。

环境要求:SM90 或 SM100,CUDA 12.9 以上,CUTLASS 4.0 以上;Mega MoE 那个 PR 要求 PyTorch 2.9 以上。

**TensorRT-LLM,一个开关。** 把 `moe_backend` 设成 `MEGAMOE_DEEPGEMM`,底层调的就是 `deep_gemm.fp8_fp4_mega_moe`。它有四条硬约束:

- `sm == 100`,只在 Blackwell 上开;
- 量化必须是 `W4A8_MXFP4_MXFP8`,激活是 SwiGLU;
- 只支持专家并行,`moe_tp_size == 1` 且 `cluster_size == 1`;
- `hidden_size` 和 `intermediate_size` 都要能被 128 整除。

它与原来的 `TRTLLMGenFusedMoE` 输出等价,是"同一套数学、不同 kernel"。有一条不满足就自动回退,不硬跑。

**SGLang,一个 flag。** v0.5.23 起有 `--enable-nvidia-megakernel`,把 DeepSeek-V4.1-Flash 的 decode 换成融合的常驻 kernel。官方给的数是 GB300 上单用户 decode 最高快 44%,MI350X 上快 75%。默认不开。

**自己写,三条路。** 整网格屏障最省事,适合阶段少、依赖简单的图;计数器握手更细,但要自己排指令、自己防死锁;不想重写就用 PDL,把相邻 kernel 的头尾叠起来。

自己写这类 kernel,最难的不是性能,是死锁。AutoMegaKernel 那篇的做法值得抄:把调度写成中间表示,发射前做静态检查,7160 条对抗性的调度零误收,360 条真实 lowering 全过。

## 七、怎么分析一个 megakernel 的性能

分五步。前两步看时间线,第三步拆账,第四步看上限,第五步做消融。

**第一步,数气泡。** 用 Nsight Systems 抓时间线,数一次前向有多少个 kernel,量相邻 kernel 之间的间隔,量每个 kernel 末尾的尾巴。间隔接近 2 微秒,说明发射没被藏住;尾波里 SM 空着,说明块数不是 SM 数的整数倍。

气泡占比这样算:

$$f_{\text{bubble}} = \frac{T_{\text{measured}} - T_{\text{ideal}}}{T_{\text{measured}}}$$

Hazy 那组数代进去,1.299 毫秒对 0.741 毫秒,气泡占 43%。再跑一次 CUDA Graph,间隔应该从 2.1 降到 1.3 微秒左右,剩下的就是图也压不掉的部分。

**第二步,算尾波效率。** 设一个 kernel 有 $W$ 个线程块,机器同时最多放 $W_{\max}$ 个:

$$\eta_w = \frac{W}{\lceil W / W_{\max} \rceil \cdot W_{\max}}$$

512 个块、148 个 SM,四波,容量 592,效率 86.5%。每多一个 kernel 就多一次这样的尾波,叠起来就是时间线上的锯齿。

**第三步,拆账。** 把融合前后的时间差分成发射、显存、重叠三份。发射是边界数乘单次成本,显存是边界数乘 $2S/\beta$,剩下归重叠。Flash 在 batch 512 那一行,106.9 微秒拆成 8.4、10.0、88.5。

要更细,就把 compute-only 和 comm-only 各跑一遍,拿到 $a$ 和 $b$,再定义重叠效率:

$$\eta_o = \frac{a + b - T}{\min(a, b)}$$

完全重叠时是 1,串行时是 0。这个数比加速比更能说明实现质量,因为它把"活多活少"约掉了。

**第四步,看上限。** Roofline 给的是下界,一条 kernel 不可能低于

$$T \ge \max\left(\frac{V_{\text{comp}}}{C_{\text{peak}}}, \frac{V_{\text{comm}}}{B_{\text{peak}}}\right)$$

横轴是算术强度,$V_{\text{comp}}/V_{\text{comm}}$,纵轴是可达算力,脊线在 $C_{\text{peak}}/B_{\text{peak}}$。DeepSeek 的 2d 门槛就是这条脊线在 MoE 上的具体值。

**第五步,消融。** 换 batch,看收益是否按模型移动;关掉 PDL,看差多少;换并行度,看带宽还够不够。收益不按模型走,说明测到的不是你以为的那一笔。

工具和判据:

| 看什么 | 用什么 | 判据 |
|---|---|---|
| 气泡 | Nsight Systems 时间线 | 间隔接近 2 µs,说明发射没藏住 |
| 尾波 | 块数除以 SM 数 | 尾波利用率低于 90% 就有浪费 |
| 访存 | Nsight Compute 的 Memory Throughput | 接近峰值说明带宽受限 |
| 算力 | Compute (SM) Throughput | 接近峰值说明计算受限 |
| 停顿 | Warp State Statistics | long scoreboard 多,说明在等显存 |
| 重叠 | 分开跑 compute 和 comm | 时间接近两者的最大值,说明重叠好 |

![两张图。左边是瀑布图,Flash 在 batch 512 融合后省下的 106.9 微秒拆成三份:发射 8.4、显存往返 10.0、重叠 88.5,三根柱子依次叠上去,右侧一根灰柱是合计 106.9。右边是折线图,横轴是每个 rank 的 token 数取对数,纵轴是融合抹掉的时间占比,等于 1 减加速比的倒数:Flash 从 49% 降到 36% 再回到 38%,Pro 从 38% 降到 33% 再回到 35%](images/fig4_attribution.png)

这些判据都要在同一精度、同一 batch、同一拓扑下比。跨配置比出来的数,归因会错。

## 八、什么时候不该用

大 batch 下收益收窄。1.5 倍还是正的,但如果你的 kernel 本来就没有通信、也不缺发射开销,融合的空间就小。

更要紧的是 2026 年 10 月那篇批评:**Understanding GPU Megakernels: Why Residency Can Mislead**。作者用原始算子代码把 ThunderKittens 和 VDCores 重建成独立 kernel 加 PDL,结果 TK 的 decode 只快了 5.7%。

他们的结论是 "CTA residency can misrepresent opportunities for useful overlap in both directions"。翻译过来:常驻不等于能重叠,能不能重叠要看瓶颈资源有没有空闲。给通信预留 SM,可能反而多出几波 GEMM,把重叠的收益吃回去。

还有维护成本。单核里出错,没有 kernel 边界可以下断点;形状、专家数、并行度一变,调度就得重排。TensorRT-LLM 那四条约束,就是这些代价的明码。

## 九、一张决策表

| 你的情况 | 用什么 |
|---|---|
| 单序列或小 batch 的 decode,有专家并行通信 | 收益最大,DeepSeek 这里到 1.96 倍 |
| 大 batch 的预填或训练 | 仍可能 1.5 倍,但先量算力与带宽比 |
| 只想去掉发射气泡,不想重写 | PDL,把相邻 kernel 的头尾叠起来 |
| 形状和专家数经常变 | 用支持动态的编译方案,别手写死 |
| 多机跨节点 | 单核方案也有,复杂度上一个台阶 |

## 十、面试里会问的

**1. megakernel 省的是哪三笔钱?**

答:发射、显存往返、重叠。发射是每个 kernel 几微秒的固定开销,一次前向几百次;显存往返是相邻算子之间把中间结果写回再读出;重叠是把通信塞进计算的时间里。DeepSeek 这个例子里,前两笔只占小头,大头是第三笔。

**2. 为什么 DeepSeek 的门槛化简成 2d?**

答:每个 token 过一个专家,计算是门、上、下三个投影共 6hd FLOP,通信是 FP8 dispatch 加 BF16 combine 共 3h 字节。两者一比,h 消掉,剩下 2d。d 是中间维,Pro 的 3072 给出 6144 FLOP/byte 的门槛,也就是每 GB/s 互连盖住 6.1 TFLOP/s。

**3. 为什么小 batch 收益最大,大 batch 还有 1.5 倍?**

答:小 batch 时固定开销占比高,省下的发射和握手最值钱,所以到 1.96。大 batch 计算吃满,但通信仍被计算盖住,中间结果也不再往返显存,所以还留 1.5 倍。

**4. 整网格屏障、计数器握手、PDL,什么时候用哪个?**

答:阶段少、依赖简单,用整网格屏障最省事。依赖细、想压榨重叠,用计数器握手,代价是自己防死锁。已有代码不想重写,用 PDL 把相邻 kernel 的头尾叠起来,收益最小但改动也最小。

**5. 什么情况下 megakernel 反而更慢?**

答:瓶颈资源没有空闲的时候。为通信预留 SM 会挤掉计算波次,重叠的收益被抵消;形状或并行度一变,调度失效;单核里的死锁和竞态也比多核难查。有论文把成熟的 megakernel 重建成 PDL 版本,decode 只快 5.7%,就是这个原因。

**6. 拿到一个融合 kernel,你怎么判断它快在哪里?**

答:先量再拆。Nsight Systems 数 gap 和尾巴,算出气泡和尾波效率;再把融合前后的差拆成发射、显存、重叠三份,用 compute-only 和 comm-only 两个版本算重叠效率;最后拿 roofline 对上限,看算术强度离脊线多远。四步都对上,才敢说收益来自哪里。

## 十一、哪些是实测,哪些是推算

实测来自原始表:DeepGEMM PR #316 的八行基准,Hazy 博客的发射成本和带宽,Hazy 的 78% 带宽利用率,SGLang 的 44% 和 75%,TensorRT-LLM 的四条约束。

DeepSeek 的式子、原话和门槛,取自 V4 技术报告第 3 章:6hd FLOP、3h 字节、2d 门槛、6.1 TFLOP/s 每 GB/s,以及 1.50 到 1.96 倍的区间。

推算有四个。算力强度是算力除以互连带宽;所需带宽是算力除以 2d;headroom 是实测带宽除以所需带宽;每行省下的时间是时间乘加速比再减时间。

还有一个假设要说明:显存往返那笔按四个融合边界估,每个边界写一次读一次。算出来 10 微秒,只占该行节省的 9.4%,所以这个假设松一点不影响结论。

分析那一节里,气泡 43% 是 1 减 0.741 除以 1.299;尾波效率 86.5% 是 512 除以 592;图 4 右边那条曲线是 1 减加速比的倒数。这三项都是推算。

batch 1 那两行的互连带宽是 1 GB/s,显然是四舍五入,不参与强度和 headroom 的计算。

## 十二、总结

**1. megakernel 是时代的产物。** 低延迟 decode 里,时间花在等,不花在算。

**2. 它省三笔钱。** 发射、显存往返、通信与计算的重叠。前两笔小,第三笔大。

**3. 重叠有条件。** 算术强度要不低于机器平衡。DeepSeek 把它推成 2d,Pro 是 6144 FLOP/byte。

**4. 他们的实现贴着门槛。** 实测强度是门槛的 94% 到 98%,带宽是所需的 102% 到 106%,多一点浪费,少一点露馅。

**5. 小 batch 吃到 1.96 倍,大 batch 稳在 1.5 倍。** 省下的绝对时间随 batch 涨。

**6. 不是所有场景都值。** 瓶颈资源没空闲时,融合可能只换来 5.7%,还要付上维护成本。

如果这个系列对你有用,点个赞或关注专栏,更新会持续。

---

*DeepSeek: DeepSeek-V4 技术报告, arXiv 2606.19348, 第 3 章 (6hd/3h 的推导, 2d 门槛, 1.50-1.96 倍); DeepGEMM, github.com/deepseek-ai/DeepGEMM, PR #304 (2026-04-16) 与 PR #316 (2026-04-24), README (主分支, 2026-11-26 推送)。*

*接入: TensorRT-LLM 的 perf-optimization casebook, `kernel-and-fusion/mega-fuse-moe-deepgemm.md` (MEGAMOE_DEEPGEMM 的四条约束与回退); SGLang v0.5.23 发布说明 (`--enable-nvidia-megakernel`)。*

*背景与对照: Hazy Research, Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B, 2025-05-27; Understanding GPU Megakernels: Why Residency Can Mislead, arXiv 2611.00495; Event Tensor, arXiv 2604.13327; MPK, arXiv 2512.22219 (OSDI 2026); FlashMoE, arXiv 2506.04667; AutoMegaKernel, arXiv 2606.09682。*

*性能分析方法: Williams, Waterman, Patterson, Roofline: An Insightful Visual Performance Model for Multicore Architectures, Communications of the ACM, 52(4), 2009; Amdahl, Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities, AFIPS 1967; NVIDIA Nsight Compute 文档 (Speed of Light, Memory Workload Analysis, Warp State Statistics) 与 Nsight Systems 文档; CUDA C Programming Guide 的 Programmatic Dependent Launch 一节。*

*推算的过程在 `calc.py` 里, 结果在 `bench/calc_summary.json`; 原始数字在 `bench/megakernel.json`。文中数字截至 2026 年 12 月 1 日。*
