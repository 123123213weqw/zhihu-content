---
title: Profile 是排序,不是探险:从 8K prefill 的 1.68 秒里找出 218 毫秒
topics: []
status: published
url: https://zhuanlan.zhihu.com/p/2113716112953184661
id: 2113716112953184661
created: 2026-12-08
published: 2026-12-08
tags: [profiling, llm-inference, performance, nsight, vllm]
column: c_2108645240148185763
---

一个 8K 的冷 prefill,基线 4,873 tok/s,折合 1.681 秒。盯着这 1.681 秒,能改的地方很多;要先回答的是改哪一个。

SAGE2.1(GLM-5 Next 家族)这一轮把一次 step 拆成算子,按毫秒排序:218.1、124.7、121.7、36.2、13.8。占比最大的 attention 先动,代码看起来最该优化的 KDA 排第三。

这篇讲排序怎么做:三个尺度各看什么,单个 kernel 怎么判断瓶颈类型,改完为什么必须重新排序。

## 一、先看那 218 毫秒

8K 上下文、11 层稀疏 attention,Masked MHA 合计 218.1 ms。五个算子加起来 514.5 ms,它占 42.4%。

它不是算力不够。每个 query tile 都把整段 KV 扫了一遍,被 mask 掉的 64-token KV tile 照样进 MMA 循环。top-k 是 2048,上下文 8192,活着的 KV 只占四分之一,理论上限就是 4 倍。

改法用一句话说:把每行 query 的 top-k 展开成 64-token tile 的位图,按 128 行 query tile 合并,用 ballot 和 popc 压成 active 列表,kernel 的 K 循环只跑这个列表。

结果 57.5 ms,3.79x,max_out_err 0.0036。218 毫秒的坑,先被看见,才可能被填掉。

## 二、三个尺度,三个问题

| 尺度 | 看什么 | 工具 | 回答 |
|---|---|---|---|
| 服务级 | tok/s、TTFT、TPOT | benchmark client、vLLM 的 torch profiler | 慢是真的吗,慢在 P 还是 D |
| 步级 | 每个 kernel 或层的占比、kernel 之间的 gap | torch profiler 加 layerwise 表、nsys | 先改谁 |
| 算子级 | pipe、occupancy、stall、tail | ncu、event timing | 这个 kernel 为什么慢 |

顺序从上到下。先做占比排序,再进单 kernel;反过来,容易在一个只占 2.7% 的 kernel 上花一天。

![三层 profile 的示意图。从上到下是服务级、步级、算子级,每一层写着看什么和用什么工具;服务级看 tok/s、TTFT、TPOT,步级看每个 kernel 或层的占比和 gap,算子级看 pipe、occupancy、stall、tail](images/fig1_scales.png)

## 三、服务级:先把慢变成一个数

P/D 分离的部署,P 和 D 要分开测。prefill 的开关只开在 P worker 上,decode 的 CUDA Graph 和 paged decode 不碰,否则两边的账混在一起。

8,192 token 冷输入,基线 4,873 tok/s,优化后 8,185 tok/s,1.68x。32,768 token 从 5,208 到 8,532,1.64x。61,440 token 单跑 P worker 是 8,113 tok/s。

口径要固定:冷前缀缓存、固定输出长度、输出哈希一致。每个 arm 只跑一次冷请求,没有估计 run-to-run 方差;这些数只能当方向,不能当精确值。

服务级还会暴露一种慢:kernel 都正常,step 里有空洞。原因常在 host 侧,scheduler、metadata 构造、Python 循环,或者每层都重建一次的索引。

## 四、步级:把 step 拆成表

| 算子 | 基线 ms | 占比 | 优化后 ms | 占比 |
|---|---:|---:|---:|---:|
| Masked MHA | 218.1 | 42.4% | 57.5 | 32.7% |
| mHC post + prenorm | 124.7 | 24.2% | 76.0 | 43.3% |
| KDA intra-chunk KKT | 121.7 | 23.7% | 27.3 | 15.5% |
| Fused RMSNormGated | 36.2 | 7.0% | 4.2 | 2.4% |
| solve_tril 64 | 13.8 | 2.7% | 10.6 | 6.0% |
| 合计 | 514.5 | 100% | 175.6 | 100% |

改之前,attention 第一,占 42.4%;改之后,mHC 变成第一,占 43.3%。同一张表,两次排序不一样。

![横向条形图,五个算子的基线耗时从大到小排列。Masked MHA 218.1 毫秒,优化后 57.5;mHC post 加 prenorm 124.7,优化后 76.0;KDA KKT 121.7,优化后 27.3;RMSNormGated 36.2,优化后 4.2;solve_tril 13.8,优化后 10.6。合计从 514.5 降到 175.6 毫秒,2.93 倍](images/fig2_budget.png)

这就是为什么不能只做一轮。砍掉最大的一块,第二块就顶上来;不重新排序,下一刀会砍在 4.2 ms 的 RMSNorm 上。

命令行最小集:

```bash
nsys profile -t cuda,nvtx,osrt -o step --force-overwrite true <serve 命令>
ncu --set full -k regex:masked_mha -c 1 <单算子 fixture>
```

nsys 出 timeline,ncu 出单 kernel 的计数器;两个不要同时开,开销会互相污染。

## 五、先把几个词说清楚

这篇文章会反复用到几个词,按硬件到软件的顺序摆一遍。

**SM**。 GPU 的计算单元。一张卡有几十到上百个 SM,每个 SM 里有 CUDA core、tensor core、寄存器和共享内存。所有 kernel 的活最后都落到 SM 上。

**CTA**。 一个 thread block,调度器把它整体放到一个 SM 上。CTA 一旦上来,通常跑完才退;所以长 CTA 会把 SM 占住。

**warp**。 CUDA 的 warp 是 32 个线程,MACA 的 wave 是 64 个,一起执行一条指令。warp 是延迟隐藏的最小单位:一个 warp 等 HBM 时,另一个顶上。

**tile**。 一个 program 一次处理的数据块。矩阵乘里是 M、N、K 的一个子块;attention 里是 64 个 token 的 KV tile,或 128 行 query tile。切大了共享内存放不下,切小了 tensor core 喂不饱。

**grid 和 wave**。 grid 是一次 launch 的所有 CTA;wave 是能同时装进所有 SM 的一批 CTA。CTA 总数除以 SM 数与每 SM 可容纳 CTA 数的乘积,约等于 wave 数。最后一个 wave 装不满,这部分空转叫 tail。

![左图是一个 4x4 的矩阵切成 16 个 tile,其中一块标成蓝色,写着 128 行 query 乘 64 token;右图是 4 个 SM 上的 4 个 wave,前 3 个 wave 每个 SM 都有 CTA,第 4 个 wave 只有 2 个 CTA,另外 2 个 SM 画着红色斜线,标着 tail](images/fig4_concepts.png)

**occupancy**。 一个 SM 上实际驻留的 warp 数除以硬件上限。占用率高,才有足够的 warp 盖住 HBM 延迟;但占用率高不等于快,寄存器或共享内存用超了,占用率会掉。

**kernel 和 launch**。 一个 kernel 是一次 GPU 函数调用,launch 是 CPU 把它交给 GPU 的动作。小 kernel 多了,launch 开销会占大头。

**MMA**。 tensor core 的矩阵乘加指令。`tl.dot`、cuBLAS 的 GEMM、flash attention 里的 QK^T,最后都落成 MMA。一个 kernel 里没有 MMA,基本就是标量或向量在跑。

**HBM 和 L2**。 HBM 是显存,C500 的带宽是 1.84 TB/s;L2 是片上缓存,带宽高、容量小。看到 memory throughput 到顶,先问是 HBM 还是 L2。

**roofline**。 横轴是算术强度,单位 FLOP/byte;纵轴是性能。斜线是带宽上限,横线是算力上限,交点是脊线。点在斜线一侧是带宽受限,在横线一侧是算力受限。

**pipe 和 stall**。 ncu 里的 pipe 指某类执行单元的利用率,比如张量、向量、访存;stall 指 warp 为什么没发出下一条指令,常见的是 long scoreboard 和 barrier。

放回 SAGE2.1 的例子:Masked MHA 的 64-token KV tile 是 tile,基线不判断整块是否全被 mask,全 mask 的 tile 也进 MMA;KDA 的 16x16 块是 tile,基线用标量循环而不是 MMA;RMSNorm 的 36 ms 是一串 eager 小 kernel 的发射和访存开销;tail 是最后一个 wave 没装满。

## 六、单 kernel 的五个判断

**数有效工作。** Masked MHA 的 218 ms,一半以上是被 mask 的 tile。先数 mask 密度,再决定要不要改 kernel;密度低的时候,优化空间在跳过,不在 MMA。

**看有没有 MMA。** KDA 的 KKT 基线是 `for j in range(BC)` 里做 `tl.sum(b_k * b_ktg, 1)`,标量乘加,tensor core 闲着。这种 kernel 调 block size 没用,要换算法。

**看读写趟数。** mHC 的 4 路 residual 被读一遍、写一遍,sqrsum 再读一遍,prenorm 的 `fn` 还是 FP32 GEMM。memory throughput 接近峰值、compute 很低,说明瓶颈在搬数据。

**看 kernel 数量和 gap。** RMSNormGated 的 36.2 ms 摊在很多个 eager 小 kernel 上,单个不到 10 µs,timeline 上是一片小块加间隙。这是发射受限,融合成一个 Triton kernel 就够。

**看 tail。** CTA 数不是 SM 数的整数倍时,最后一个 wave 只有一部分 SM 在工作。fixture 里把 grid 和 SM 数对一遍,tail 超过 20% 就调块大小或 CTA 数。

ncu 里对应四张表:Speed Of Light 看 compute 和 memory 谁先到顶,Occupancy 看 achieved 和 theoretical 的差,Warp State Statistics 看 stall 是 long scoreboard 还是 barrier,Memory Workload Analysis 看 L2 和 HBM 的命中。

## 七、一张速查表

| 现象 | 判断 | 改法 |
|---|---|---|
| 循环次数远大于有效 tile | 做了无效工作 | 压缩工作列表,整块跳过 |
| 标量指令多,tensor pipe 低 | 没用 tensor core | 重写为 tl.dot 或 MMA 分块 |
| memory throughput 高,compute 低 | 带宽受限 | 融合多趟、降精度、缓存常量 |
| 很多小于 10 µs 的 kernel,间隙大 | 发射受限 | 融合、CUDA Graph、PDL |
| 最后一个 wave 明显短 | 尾部 | 调 CTA 数或块大小 |
| kernel 正常,step 有洞 | host 侧 | NVTX 包住 scheduler 和 metadata |

## 八、算子级怎么测才可信

```python
def bench_us(fn, warmup=30, iters=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters
```

四条纪律。先 parity 再 timing,一个快 2 倍但结果错的 kernel 没有意义;`c550_autotune.py` 里每个候选先算 `diff`,超过 1e-3 直接抛异常。

冷 L2。小算子反复跑会命中 L2,测到的是缓存带宽;换输入或在两次之间刷一块大 buffer,才测到 HBM。

中位数,不是平均。单次冷请求方差大,至少五次取中位;服务级还要看 P95。

同进程 A/B。基线和候选在同一张卡、同一时钟、同一输入上交替跑;跨进程、跨机器、跨天的数字不要直接比。

迭代次数由两个条件定:总时长至少 1 秒,单次耗时至少是计时器分辨率的 100 倍。

$$N \ge \max\left(100,\ \frac{1\ \text{s}}{t_{\text{iter}}}\right)$$

57.5 ms 的算子跑 200 次是 11.5 秒,足够。

## 九、改完必须重新排序

五个算子从 514.5 降到 175.6 ms,2.93x。新的 bottom 是 mHC 的 76.0 ms,不是已经改过的 attention。

![哑铃图,每个算子的基线耗时到优化后耗时用箭头连接。Masked MHA 从 218.1 到 57.5,mHC 从 124.7 到 76.0,KDA 从 121.7 到 27.3,RMSNorm 从 36.2 到 4.2,solve_tril 从 13.8 到 10.6。红色标注指出 mHC 的 76.0 毫秒是新的 bottom](images/fig3_reorder.png)

服务级从 1.681 秒降到 1.001 秒。算子省下的 0.339 秒,大约占 e2e 省下 0.680 秒的一半;另一半在 MoE GEMM、投影、TP4 通信里。把算子 speedup 直接当 e2e speedup,会高估一倍。

按这五个算子的账套 Amdahl,上限约 1.25x:

$$S = \frac{1}{(1-p) + p/s}$$

实测 1.68x,差额在没有逐项归因的其他路径上。所以 1.68x 不能全记在这五个 kernel 头上。

还有一层:同一个改动在不同负载上方向可能相反。KPool 的 paged decode 在 B=1 上 +4.50%,在 C32 混合负载上 -1.77%,P95 TTFT 还涨了 2.61%。所以它只开在单行 batch 上,不写成通用加速。

## 十、瓶颈有时不是 kernel,是并行策略

五个 kernel 改完,新的 bottom 是 mHC;再往下改,账单会转到另一个地方:每张卡的 KV 放不下,或者 prefill 的 TTFT 压不下来。这时候换的不是 kernel,是并行策略。

**DCP 切 decode 的 KV。** 每个 rank 只存一段序列的 KV;Q 先 all-gather 到整个 DCP 组,每个 rank 用自己的 KV 分片算 partial attention,得到 partial O 和 LSE;再 all-gather LSE、算全局加权 O,最后 reduce_scatter 把 head 切片分回各 rank。通信量只跟 batch、head 数、head 维有关,不随上下文长度涨。

**PCP 切 prefill 的 token。** 每个请求切成 2N 块,N 等于 PCP 大小;rank r 拿第 r 块和倒数第 r 块,zigzag 把 causal 的工作量摊平;每个 rank 只算自己的 chunk,但 KV 输入会 all-gather 到所有 PCP rank,所以每个 rank 有一份完整 KV 副本,attention 在本地跑;最后 hidden states 再 all-gather 回全局顺序。

**一个复制 KV,一个分片 KV。** PCP-only 的代价是 KV 显存乘 PCP 倍,换 prefill 并行;DCP 的代价是每层 Q/O 的 all-gather 和 reduce-scatter,换每卡只存 1/DCP 的 KV。把 PCP 放到 decode 池,或者把 DCP 放到 prefill 池,都是白付通信。

| 8 卡方案 | P 侧 | D 侧 | 适合 |
|---|---|---|---|
| 4P 加 4D,先上 DCP | TP4 PCP1 | TP4 DCP4 | 64K decode,TPOT 和容量 |
| 4P 加 4D,再加 PCP | TP2 PCP2 | TP4 DCP4 | 32K 以上 TTFT 瓶颈 |
| 单池 8 卡 | TP8 PCP1 | TP8 DCP4 | 不做 PD,decode 为主 |

硬约束:卡数等于 TP 乘 PCP,再乘 PP 和 DP,DCP 不加卡;PCP 等于 1 时 TP 要能被 DCP 整除;PCP 大于 1 时 DCP 只能是 1、PCP 或 TP 乘 PCP;PCP 目前要求 DP 等于 1。BF16 稀疏 DCP 只支持 `ag_rs`;PCP 加 DCP 只支持 `fp8_ds_mla`,还要算 workspace。

顺序是先 D 后 P。D 侧先 DCP4,看 64K 的 TPOT 和 8K 是否回退;回退就退 DCP2。P 侧只在 TTFT 仍是瓶颈时上 PCP2,权重放不下就停。DCP 和 PCP 组放在节点内;varlen decode 用 `cp_kv_cache_interleave_size=1`;MTP 与 DCP 一起开要重新跑输出哈希。

这也是 profile 的一部分:先量出瓶颈是 KV 容量、TPOT 还是 TTFT,再决定切哪个轴。切完再跑同一张表,新的 bottom 可能又回到某个 kernel。

## 十一、性能和精度是两条链

性能链回答哪个 kernel 慢:torch profiler 拿 layerwise JSON,nsys 看 timeline 和 gap,ncu 看单 kernel 的 pipe、occupancy、stall,event timing 做 A/B。

精度链回答结果从哪层开始不对:msprobe dump 每个 op 的统计量,和基准跑 compare,看 cosine 第一次掉下去的位置。

两条链在服务级汇合。性能改完要跑输出哈希、varlen、needle,确认没把结果改坏;精度修完也要跑一遍性能,确认没引入多余的拷贝。

## 十二、一轮完整的流程

1. 服务级:冷 prefill 1.681 秒,4,873 tok/s。
2. 步级:layerwise 表,五算子 514.5 ms,attention 占 42.4%。
3. 算子级:mask 密度 25%,判断是无效工作;KDA 看标量循环;mHC 看读写趟数;RMSNorm 看 kernel 数量。
4. 改:active tile 压缩、10 块 tl.dot、单趟 mHC 加 BF16 缓存、单 kernel RMSNorm、W4A8 融合量化。
5. 再测:175.6 ms,8,185 tok/s,新 bottom 是 mHC。
6. 验证:max_out_err、mean_diff、qdiff、graph replay、3/3 哈希、2x4K varlen、35.7K 和 54.5K needle。

## 十三、总结

**1. Profile 是排序,不是探险。** 先用占比找到最大的那块,再解释它为什么慢。

**2. 三个尺度分工明确。** 服务级确认慢,步级决定先改谁,算子级解释为什么慢。

**3. 单 kernel 五看。** 有效工作、MMA、读写趟数、kernel 数与 gap、tail。

**4. 算子级测量四纪律。** 先 parity、冷 L2、中位数、同进程 A/B。

**5. 改完重排。** 不重排,下一刀会砍错。

**6. 性能和精度两条链。** 最后在服务级汇合,缺一条都不算改完。

**7. 瓶颈也可能在并行策略。** DCP 切 decode 的 KV,PCP 切 prefill 的 token;一个分片,一个复制,别配反。

如果这个系列对你有用,点个赞或关注专栏,更新会持续。

---

*仓内记录: kernvane 的 `docs/developing/model/glm5next-prefill-kernels.md` 与 `.json`, `glm5next-production-decode-profile.md`, `kpool-paged-decode-b1.md`, `glm5next-h32-long-prefill.md`; 代码在 `vllm_metax/models/glm5next/metax/`。*

*vLLM: profiler 与 layerwise profile 的 JSON 输出, `tools/profiler/print_layerwise_table.py`。*

*工具: NVIDIA Nsight Systems 与 Nsight Compute 文档; CUDA event timing 的用法见 `c550_autotune.py`。*

*精度: msprobe 指南, `docs/developing/msprobe/msprobe_guide.md`。*

*方法: Amdahl, Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities, AFIPS 1967; Williams, Waterman, Patterson, Roofline, CACM 52(4), 2009; Gregg, Systems Performance, 2nd ed., 2020。*

*文中数字截至 2026 年 12 月 8 日, 推算过程在 `calc.py`, 结果在 `bench/calc_summary.json`。*
