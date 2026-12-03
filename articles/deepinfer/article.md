---
title: 一天 155 万亿 token:拆开 DeepSeek 刚开源的推理引擎
topics: []
status: published
url: https://zhuanlan.zhihu.com/p/2111791100952429301
id: 2111791100952429301
created: 2026-12-03
published: 2026-12-03
column: c_2108645240148185763
tags: []
---

先看三个数。

155 万亿。这是 DeepSeek 一个推理集群一天处理的 token 数,官方部署文档里写的。摊到每秒,是 17.9 亿个 token。

17.6 和 47.5。这是闲时价下,每加速器小时能挣回的美元数,前者是昇腾 950DT-PC16,后者是 SM100。

98.5%。这是 FlashMLA 在昇腾 950 上做 prefill 时,达到硬件峰值的比例。

这三个数放在一起,能看出这次开源的定位:不是实验室里的推理框架,是把线上那套系统里能公开的部分拿出来了。

## 一、它是什么,不是什么

先说名字。这次开源的是 **DeepInfer**,不是 DeepInfra。DeepInfra 是另一家 2022 年成立的推理服务商,按 token 卖 API,也托管 DeepSeek 的模型,跟这次开源没关系。

DeepInfer 的仓库介绍只有一句话:支撑 DeepSeek 大规模线上服务的推理框架。仓库 2026 年 10 月 16 日建,10 月 20 日随一份 374 行的部署 Q&A 一起公布,Apache-2.0 许可。到今天 2.7 万 star。

范围收得很紧。

- 只支持一个模型:DeepSeek-V4.1-Flash;
- 只支持两类硬件:NVIDIA SM100,华为昇腾 950(aarch64 主机);
- 只给离线推理:README 明说,一个完整的推理服务还缺 KV 缓存系统、P/D 拆分编排、跨副本负载均衡。

源码里第一行注释很有意思,`deepinfer/config.py:2`:

```python
# SPDX-License-Identifier: Apache-2.0
# Derived from vLLM; modified by DeepSeek.
```

它自己承认,最初主要基于 vLLM 搭,另外借鉴了 SGLang 和 TensorRT-LLM。所以这不是"又一个从零写的引擎",是从一个成熟底座上长出来、再按自家模型和集群改出来的东西。

![系统形状:请求先到入口做前缀匹配,再经负载均衡分到视觉编码器、prefill 和 decode 三段;prefill 用 8 卡机,decode 用 64 到 128 卡的超节点;prefill 把 KV 传给 decode;块 KV 存在 3FS 上,SWA 留在产生它的机器内存里](images/fig1_arch.png)

## 二、为什么 decode 要 64 到 128 张卡

这套系统的部署形状,一句话:prefill 用小机器,decode 用大机器。

- Prefill:EP2–8 / DP2–8,取 HBM 装得下的最小并行度;
- Decode:EP64–128 / DP64–128 的 wide-EP,取装得下的最大并行度;
- 视觉编码器:一个实例一张卡就够;
- TP 和 CP 都不用。CP 他们量过,端到端反而慢最多 5%。

为什么 decode 要 wide-EP?因为 decode 每一步只算一个 token,是**访存受限**:权重从 HBM 读一遍,算的活很少。把专家分散到更多卡上,每个专家分到的 batch 变大,单步读权重的次数就少了。

反过来说,prefill 为什么要取最小并行度?因为 prefill 一次要算几千上万个 token,batch 本来就大,每个专家分到的活已经够多。这时候再加大 EP,收益很小,反而会让 DP 和 EP 的负载更难均衡,也多吃 NVLink 带宽。

所以两段的并行度是反着来的:一段尽量小,一段尽量大。判断依据不是"哪种并行更先进",而是"这一段受什么限制"。

代价是负载不均。MoE 的专家热度天然不均匀,分到热点专家的卡会拖慢整步。

他们配了一个 EPLB:每张卡除了自己负责的专家,再放几个冗余槽位承载热点专家的副本,按最近若干步的统计定期重排。官方给的设置是 prefill 每卡 4 个冗余、100 步统计、1000 步重排;decode 每卡 1 个冗余、1000 步统计、10000 步重排。

效果用 `moe_lb` 衡量,也就是最慢卡除以平均值。官方数字:prefill 1.074(EP4DP4)、1.045(EP2DP2),decode 1.090。

选哪几个专家复制,仓库里有参考实现,`deepinfer/model_executor/layers/tilelang_ops/eplb_schedule.py:14`:

```python
def eplb_replicate_ref(tokens_per_expert, num_physical_experts):
    """Torch reference of greedy redundant expert replication."""
    num_redundant_experts = num_physical_experts - num_logical_experts
    ...
    for i in range(num_redundant_experts):
        score = tokens_per_expert_all_diff / logical_count
        score_added = tokens_per_expert / (logical_count + 1)
        values, indices = score.max(-1, keepdim=True)
        values = values.expand_as(score).contiguous()
        score.scatter_(-1, indices, score_added.gather(-1, indices))
        values.scatter_(-1, indices, score.max(-1, keepdim=True).values)
        redundancy_indices = values.sum(0).argmin(-1)
```

逻辑是贪心:每个专家的分数是"它的 token 数除以它现在的副本数"。每加一个冗余槽位,就试一遍"把哪个专家的分数压得最低",选那个让全局最高分降得最多的。

拿一组合成负载试这份算法:128 个专家、16 张卡、每卡 8 个槽位,负载按 Zipf 分布,前几个专家特别热。不加冗余时 `moe_lb` 是 6.94,每卡 4 个冗余降到 1.56,8 个降到 1.29。

![左图:合成负载下,不加冗余和每卡 4 个冗余时,最慢卡/平均的对比,6.94 对 1.56。右图:冗余专家从 0 加到 8,不均衡度从 6.94 一路降到 1.29,前几个冗余收益最大](images/fig2_eplb.png)

第一次复制的是 0 号专家,然后 1 号,再复制一次 0 号,然后是 2 号、0 号、3 号。最热的专家被复制得最多,这符合直觉。

注意,这是合成负载,不是线上数据,只用来看算法怎么选。官方的 1.09 是在真实流量上量的。

打个比方,食堂打饭。有的窗口排长队,有的窗口没人。EPLB 干的事,是从空闲窗口调一个人,到热门窗口旁边再开一个一模一样的窗口,而不是让所有人重新排队。

## 三、KV 缓存为什么搬出了显存

这套系统最反直觉的一处,是 KV 缓存不放本地,放到了一个专用存储集群上。

表格是这样的:

| 内容 | 放在哪 | 谁管 |
|---|---|---|
| 在飞的块 KV + 状态 KV | 推理卡显存 | prefill / decode 实例 |
| SWA KV | 本地主机内存 | 实例自己,跨机命中走 400G VLAN |
| 分页块 KV | 3FS 存储集群 | kvcache-store |

3FS 上大约 100 PiB 的 SSD,逻辑上每张 GPU 摊 14.4 TB。TTL 分两种:agent 流量 3 天,chatbot 7 天。官方给的经验是,3 天 TTL 会让 chatbot 少 0.5% 到 1% 的命中率,7 天能覆盖绝大部分可复用的缓存。

为什么不放本地?官方给了两条理由,都很实在。

一是**前缀亲和和负载均衡会打架**。如果缓存只在本地,新请求为了命中缓存,必须路由到"有这段前缀的那台机器";可那台机器可能正忙。放到共享存储上,任何一台 prefill 都能命中任何前缀,路由就自由了。

二是**故障域分开**。计算节点的故障率比存储节点高一个数量级以上,缓存放在存储集群,计算节点挂了缓存还在。

命中策略有一个细节,叫"L − 134":

- 输入长度 L,最多只能命中 L − 134 个 token;
- 134 是 128 的滑动窗口加上 6 个投机解码回溯余量;
- 先查块 KV 得到命中长度 L1(128 的整数倍),再查 L1−128 到 L1 这段 SWA 缓存;有就命中 L1,没有就退一个块,命中 L1−128。

这 134 个 token 的余量,就是下一节要讲的重放窗口。

## 四、SWA 只重算 128 个 token

V4.1 是混合结构,有一半左右的层用滑动窗口注意力(SWA)。这部分缓存的麻烦在于:它不进分页块,而且丢了一块,后面的就接不上。

朴素做法是精确重算。官方给的数字是:要让 decoder 的 SWA 缓存完全重建,得把最后 **2,560 个 token** 跑过 20 层 decoder。这是一笔和上下文长度无关、但绝对值很大的开销。

他们的做法叫 SWA bounded replay:只重放最近 **128 个 token**,把注意力窗口截在重放段里。位置 i 的 query,只和 max(s, i−127) 到 i 这段 key 算。得到的是一份近似的 SWA 缓存,但够用。

成本对比很直观:

- 精确重算:20 层 × 2,560 token × 528 字节 = 27.0 MB;
- 只重放:20 层 × 134 token × 528 字节 = 1.4 MB;
- 差 19.1 倍。官方原话是,这一步让 decoder 的 prefill 计算"几乎减半"。

代码里有一条断言,把窗口和回溯余量的关系写死了,`deepinfer/worker/model_runner.py:117`:

```python
assert self.window_size + envs.DEEPINFER_MAX_BACKTRACKING_TOKENS <= envs.DEEPINFER_YOCO_PREFILL_KEEP_TOKENS, (
    f"window_size ({self.window_size}) + business backtracking limit "
```

翻译过来:保留的 token 数,必须至少覆盖"滑动窗口 + 最大回溯长度"。默认 V4.1 是 140,窗口 128,回溯 6,正好卡着。

截断本身的元数据在 `deepinfer/model_executor/input_metadata/yoco.py` 里,头部注释写得很清楚:compaction 模式和 mask 模式二选一,两种模式下 SWA 的可见域用同一个公式算,所以保留区间内的注意力数值一致。

![左图:精确重算 2,560 个 token 要 27.0 MB,只重放 128 个要 1.4 MB,差 19.1 倍。右图:三段示意,前缀从缓存读,中间是 128 个窗口加 6 个回溯余量,后面是新来的后缀](images/fig4_swa.png)

打个比方,对账。发现上个月的账错了一笔,不用把开户以来的流水全部重算,只要把最近一段重新对一遍,保证和前面的余额接得上就行。

## 五、投机解码:把固定的 5 改成挑着验

投机解码的老问题是:草稿模型一次出 5 个 token,验证时全验。可这 5 个 token 的接受率并不一样,越靠后越低,固定验 5 个会在低概率 token 上浪费算力。

DeepInfer 的做法叫 DSpark,变长验证:

1. 草稿模型照常出 5 个;
2. 一个 Confidence Head 预测每个草稿 token 的接受率;
3. 按"边际收益"排序,只验前缀里最划算的那一段。

置信率在代码里是一个张量,`deepinfer/sequence.py:90`:

```python
confidence_rates: torch.Tensor | None = None
"""confidence head 预测的每个 draft token 的 accept rate. shape [bs, nextn], 值域 [0, 1]. 无 confidence head 时为 None."""
```

官方给了一张表,在 Open-PerfectBlend 上,65K 上下文,EP64/DP64:

| 每卡并发 | 固定验几个 | 变长验几个 | 固定接受 | 变长接受 | 吞吐变化 |
|---|---|---|---|---|---|
| 16 | 5.00 | 4.44 | 3.32 | 3.24 | -1.5% |
| 32 | 5.00 | 3.65 | 3.25 | 3.17 | +1.6% |
| 48 | 5.00 | 3.94 | 3.30 | 3.26 | +3.6% |
| 60 | 5.00 | 3.58 | 3.30 | 3.21 | +5.4% |
| 72 | 5.00 | 3.24 | 3.29 | 3.12 | +6.7% |
| 96 | 5.00 | 3.24 | 3.30 | 3.15 | +11.0% |

读法很关键:变长验证省的是**验证的草稿 token 数**(生产点 60 并发时从 5 降到 3.58,少 28.4%),接受长度几乎没掉(3.30 到 3.21,少 2.7%)。所以吞吐是涨的。

低并发时反而亏 1.5%,因为验证算力不是瓶颈,排序本身的开销盖过了收益。并发越高越划算,96 并发时 +11%。

![左图:横轴是每卡并发,四条线分别是固定验 5 个、变长验几个、固定接受几个、变长接受几个。变长那条从 4.44 降到 3.24,接受的两条几乎贴着 3.2。右图:吞吐变化,16 并发时 -1.5%,96 并发时 +11%](images/fig3_dspark.png)

打个比方,考试检查。做完 5 道题,不是每道都从头验算,而是先估一下哪几道最可能错,只验那几道。错得多的科目,这套办法省得最多。

## 六、把 CPU 的活藏到 GPU 后面

一步推理是四段:`schedule(N) → forward(N) → sample(N) → post-process(N)`。

其中 schedule 和 post-process 是纯 CPU 逻辑,而 post-process 之前必须等 GPU 把 sample 算完。结果是 GPU 在 post-process 和下一轮 schedule 期间空转。

异步调度(ZOS)把这四段重排成:

```
schedule(N+1) → launch forward(N+1) → post-process(N) → launch sample(N+1)
```

post-process(N) 和 forward(N+1) 重叠,GPU 的空转就填掉了。代码在 `deepinfer/worker/worker.py:188`:

```python
        # ZOS defers both prefill and decode post-processing to overlap the next forward.
        if not envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING:
            sample_end_evt.synchronize()
            request_outputs = self._post_process_step(curr_step_state, skip_sync=True)
        else:
            self.prev_step_state = curr_step_state
```

代价是 CPU 侧的序列长度会滞后一步。代码里专门有一个 `_correct_seqlens_qk`,当这一步的 batch 和上一步有交集时,按上一步的采样结果在 GPU 上修正长度。异步不是免费的,省的是等待,换的是状态管理复杂度。

prefill 侧还有一处细节:在飞的 prefill 分块,会按已缓存长度计入调度和 KV 预留;最后一个分块采样出的 token 和占位的草稿 token,直接通过设备端输入交给第一个 decode step。这样 prefill 和 decode 之间不用停下来对齐一次。

配置里也留了账:`deepinfer/config.py:14` 把这一步的长度开销算进了最大长度:

```python
nextn = envs.DEEPINFER_USE_NEXTN_DECODE
scheduler_overhead = nextn + (nextn + 1 if envs.DEEPINFER_ZERO_OVERHEAD_SCHEDULING else 0)
```

打个比方,炒菜。锅里在炒这一道,手上已经在备下一道的料。菜不会更快熟,但等锅的时间没了。

## 七、确定性和融合算子,只能选一个

MoE 的归约顺序会随 batch 组成变。同一个 prompt、temperature=0,放在不同 batch 里跑,输出可能不一样。这对评测和复现是灾难。

DeepInfer 给了 `DEEPINFER_BATCH_INVARIANT=1`,打开后不同 batch 组成结果一致。再配 `MTP_VARLEN=0` 和固定的 `seq_seed`,就是完全确定性采样。

代价写在代码里,`deepinfer/model_executor/models/v4_modules/v41f_projections.py:40`:

```python
    attn.use_v41f_wv_o_proj = (
        not envs.DEEPINFER_BATCH_INVARIANT
        and num_sms > 0
        and hasattr(exp, "v41f_wv_o_proj")
        ...
```

`v41f_qkv_lora` 也一样。也就是说,打开确定性,两个融合算子会被关掉。原因不难猜:融合会改变归约的分块和顺序,而 batch 无关性要求顺序固定。

还有一个细节:这个开关**默认是关的**。README 写的是"Enable with",不是"enabled by default"。所以拿它做评测之前,先想清楚要不要开。

低精度那边也有讲究:主 KV 用 per-16 的 e4m3(像 NVFP4 但没有全局 scale),indexer KV 和 MoE 路由专家权重用 per-32、ue8m0 的 MXFP4。粒度不同,是因为对精度敏感的部分不一样。

## 八、结构化输出:编译和推理分开

结构化输出要求模型按 JSON Schema、正则或 EBNF 生成。常见做法是在采样时逐 token 算合法集合,把不合法的 token 屏蔽掉。

DeepInfer 把这件事拆成两段:

- 编译:在专用机器上,把格式约束编译成语法自动机;
- 运行:每个 decode step 推进自动机,算出合法 token 集合,mask 掉其余的。

编译是异步的,请求进引擎之前先取编译结果,所以不进关键路径。实现用的是第三方库 xgrammar,`deepinfer/structure_output/compiler.py:6`:

```python
from xgrammar import CompiledGrammar, TokenizerInfo
from xgrammar import GrammarCompiler as InnerCompiler
```

代码里还留了一个 kill switch 注释:早期版本的缓存出过生产事故,所以缓存默认带开关。这类注释比任何宣传都更能说明"这是线上跑过的代码"。

## 九、昇腾这条线:六个仓库怎么分工

这次开源不是单个仓库,是一条栈。分工是这样的:

| 仓库 | 管什么 | 这批更新 |
|---|---|---|
| FlashMLA | 注意力算子 | 11-26 昇腾融合算子 + head128 |
| DeepGEMM-Ascend | 矩阵乘 | 11-26 Public Release 2026/11 |
| DeepEP-Ascend | 专家并行通信 | 11-27 V1.1 |
| DeepSelect | DSA 的 TopK 和采样 | 11-26 加 FP32 TopK |
| TileKernels | TileLang 写的算子库 | 11-27 v2.2.0 |
| DeepInfer | 推理引擎 | 12-01 补齐昇腾运行时,259 个文件 |

节奏很像一次 release train:11 月 26 到 27 日六个仓库集中发版,12 月 1 日 DeepInfer 把子模块 pin 到对应 commit,12 月 2 日修两个当天暴露的 bug。

数字上,FlashMLA 是最好读的:

- 9 月 30 日第一次放昇腾算子:prefill 410 TFLOPS(95% 峰值),decode 360(83%);
- 11 月 26 日优化后:prefill 425(98.5%),decode 372(86.1%)。

把百分比反推一下:425 / 0.985 = 431.5,372 / 0.861 = 432.1;9 月那组是 431.6 和 433.7。四个数都落在 431.5 到 433.7 之间,说明这块硬件的峰值大约是 **432 TFLOPS**,两组百分比用的是同一个分母。这也说明 98.5% 是算子级的峰值利用率,不是端到端。

到了 98.5%,再抠算子的空间已经很小。剩下的瓶颈在通信、调度和缓存,这也是为什么 12 月 1 日那次 DeepInfer 的提交,补的几乎全是运行时:sampler、投机验证、SWA、结构化输出、EPLB 的昇腾实现。

![时间线:2025 年 2 月 DeepEP、FlashMLA、3FS 等组件开源;2025 年 9 月 FlashMLA 第一次放昇腾算子;2026 年 10 月 DeepInfer 开源;2026 年 11 月 FlashMLA 昇腾融合算子、DeepEP-Ascend V1.1、DeepGEMM-Ascend 发版;2026 年 12 月 DeepInfer 补昇腾运行时](images/fig6_timeline.png)

限制也要说清楚:只支持昇腾 950,不含 910B/910C;要 CANN 9.3 和 aarch64 主机;FlashMLA 从 9 月 30 日那版起就移除了 Hopper 和前代模型的支持。手里是 H100 的,用不了这套。

## 十、和别人不一样的地方

通用的推理引擎,比如 vLLM、SGLang、TensorRT-LLM,第一目标是"什么模型都能跑":模型描述、注意力后端、量化方案都做成可插拔的,支持列表几百个模型、几十种硬件。

DeepInfer 反过来:只为 V4.1-Flash 写,硬件只认两种。这个选择带来五个不一样。

**一、引擎跟着模型改。** SWA 重放、YOCO 截断、DSpark 验证,都是按 V4.1 的结构定制的。通用引擎很难这么做,它不能为某一个模型的某一层结构去改调度器。

**二、KV 缓存当基础设施,不是引擎里的一个模块。** 通用引擎的前缀缓存以显存和本地内存为主,卸载到外部存储是插件;DeepInfer 把块 KV 直接放到 3FS 上,单独一套服务。于是任何 prefill 都能命中任何前缀,路由不必为缓存让路。

**三、wide-EP 是 decode 的默认姿势。** 通用引擎把 TP、EP、PP 都做成可选项,默认配置往往还是 TP;DeepInfer 的 decode 默认 EP64–128,还配了冗余专家和 UDMA 重排。

**四、投机解码不是固定长度。** 多数实现固定草稿长度,常见 4 到 5;DeepInfer 用置信头预测每个草稿 token 的接受率,按边际收益挑着验。低并发下这套会亏,高并发下才赚,它敢把"看情况"写进默认。

**五、昇腾是并列目标,不是"适配"。** 同一套引擎、同一套接口,SM100 和昇腾 950 都在支持列表里,算子各自做到峰值。多数开源引擎对国产卡的支持来自社区补丁,版本一对就散。

这五条都有代价。只支持一个模型,换模型要改不少东西;KV 放共享存储,依赖一整套 3FS;wide-EP 要 64 卡以上的超节点;变长验证在低并发下是负收益;双硬件意味着关键 kernel 要写两遍。

所以"不一样"不等于"更好"。它是一套为自家负载做的取舍,换到别的场景,很多前提不成立。

| 维度 | 通用引擎(vLLM 等) | DeepInfer |
|---|---|---|
| 支持的模型 | 几百个 | 1 个 |
| KV 缓存 | 以显存和本地为主,外置靠插件 | 3FS 共享存储,独立服务 |
| decode 并行 | TP/EP/PP 可选 | wide-EP 默认,64–128 |
| 投机验证 | 固定草稿长度 | 按置信度变长 |
| 国产卡 | 社区适配 | 并列支持,算子到峰值 |

打个比方,通用引擎是宜家家具,零件标准化,谁都能装;DeepInfer 是定制橱柜,严丝合缝,但只能装进那间厨房。

## 十一、开了什么,留了什么,数字怎么读

![左栏是开源的:引擎运行时、五个算子库、EPLB 的贪心参考实现、变长投机验证和 SWA 重放。右栏是没开的:KV 缓存系统、VE/Prefill/Decode 拆分编排、跨数据并行副本的负载均衡](images/fig5_scope.png)

README 明确列了三样没开:KV 缓存系统、E/P/D 拆分编排、跨副本负载均衡。这三块恰好是把"能跑"变成"能扛线上流量"的部分。第三方要落地,单实例引擎可以直接用,集群这一层得自己补。

具体缺什么,可以从 Q&A 里倒推。

KV 那一层要有:按哈希链做前缀匹配的元数据服务、把 KV 从 3FS 异步搬到主机共享内存的进程、用 GDR 做 H2D 拷贝以避免占 SM 的换入路径。

编排那一层要有:P/D 之间的 KV 传输链路、VE 的独立部署、按未缓存 token 数给 prefill 定机器数、按运行请求数给 decode 定机器数。

负载均衡那一层要有:按"请求数 + 总 KV 长度"两个维度路由的 decode 均衡器。

这些做出来,才算把 DeepInfer 从"单实例引擎"补成"在线服务"。社区已经有人在做:有人写了在线服务框架,有人把它往 SM80 上移植。

数字怎么读,有三条:

- **都是自报。** 155 万亿 token/天、17.6 和 47.5 美元、1.09 的 moe_lb,都来自官方文档,没有第三方复现。
- **分清算子级和端到端。** 98.5% 是 FlashMLA 在特定形状下的峰值利用率;端到端还要乘上通信、调度、缓存的效率。
- **看清前提。** 155 万亿是"一个集群"的数,绑定了 V4.1-Flash 这个模型和 DeepSeek 自己的流量形态;换模型、换流量,数会变。

## 十二、来历:一张时间线

| 时间 | 发生了什么 | 解决了什么 |
|---|---|---|
| 2025 年 2 月 | DeepEP、FlashMLA、3FS、DualPipe 等一批组件开源 | 训练和推理的底层积木先公开 |
| 2025 年 9 月 | FlashMLA 第一次放昇腾 950 算子 | 国产卡有了可用的注意力算子 |
| 2026 年 10 月 | DeepInfer 开源,配套 deepseek-recipe | 引擎这一层公开,API 行为可对齐 |
| 2026 年 11 月 | FlashMLA 昇腾融合算子;DeepEP-Ascend V1.1;DeepGEMM-Ascend 发版 | 算子贴到 98.5% 峰值 |
| 2026 年 12 月 | DeepInfer 补昇腾运行时,次日修 bug | 昇腾从"能跑算子"到"能跑整条服务" |

## 十三、一条道理:它在消灭四种浪费

把这套东西拆完,会发现它一直在做同一件事:把贵的重复,换成便宜的一次;把空着的,填上。

- **重复的 prefill**,用 KV 缓存消灭:算过的前缀不再算,100 PiB 的 SSD 就是为这个准备的。
- **重复的验证**,用变长投机消灭:低接受率的草稿 token 不验。
- **空转的 GPU**,用异步调度消灭:CPU 的活挪到 GPU 后面做。
- **闲置的卡**,用 EPLB 消灭:热点专家多开副本,别让一张卡拖住一整步。

这四件事没有一件是"让单卡算得更快"。它们都是**让同样的卡少做无用功**。到了 98.5% 峰值这个阶段,能抠的也就只剩这些了。

打个比方,一家餐厅。菜做得快不快,一半看灶,一半看配菜、传菜、排班。灶已经到了极限,再提翻台率,只能从"少做一遍、少等一会、别让一个厨师忙死"里找。

## 十四、面试里会问的

每个问题给一段能直接说出口的回答。先结论,再机制,最后一个数。

**1. DeepInfer 是什么?为什么只支持一个模型?**

答:DeepSeek 的线上推理框架,Apache-2.0 开源,只支持 V4.1-Flash 和两类硬件。

它是按自家模型和集群定制的,不是通用引擎。换模型要改的东西不少,所以范围收得很紧。

**2. 为什么 decode 用 wide-EP,prefill 不用?**

答:两段的瓶颈不同。prefill 的 batch 已经够大,小 EP 组的负载更均衡、NVLink 流量更少;decode 是访存受限,EP 越大,每个专家分到的 batch 越大,单步读权重越少。

官方配置:prefill EP2–8,decode EP64–128。

**3. EPLB 怎么选冗余专家?**

答:贪心。每个专家的分数是 token 数除以副本数,每加一个槽位,选那个"复制之后全局最高分降得最多"的专家。

官方 moe_lb:prefill 1.045–1.074,decode 1.090。

**4. KV 缓存为什么放 3FS,不放本地?**

答:为了路由自由和故障隔离。放本地的话,新请求为了命中缓存必须路由到有缓存的那台机器,和负载均衡打架;放共享存储,任何 prefill 都能命中任何前缀。

规模:约 100 PiB SSD,agent TTL 72 小时,chatbot 7 天。

**5. SWA 重放为什么是常数成本?**

答:它只重放最近 128 个 token,把注意力窗口截在重放段里,重算量和上下文长度、层数都无关。

精确重算要跑 2,560 个 token、20 层,27.0 MB;重放只要 1.4 MB,差 19.1 倍。

**6. 命中策略为什么是 L 减 134?**

答:134 = 128 的滑动窗口 + 6 个投机回溯余量。命中长度最多到 L−134,保证最后一段能重放出来。

先查块 KV 得 L1,再查 L1−128 到 L1 的 SWA;没有就退一个 128 的块。

**7. 变长投机验证为什么高并发更划算?**

答:因为它省的是验证算力,而验证算力在高并发下才是瓶颈。

60 并发时验证的草稿 token 从 5 降到 3.58,少 28.4%,接受长度只少 2.7%,吞吐 +5.4%;96 并发 +11%。低并发时反而亏 1.5%。

**8. 异步调度省了什么?代价是什么?**

答:省的是 GPU 等 CPU 的时间。把 post-process(N) 挪到 forward(N+1) 后面,两段重叠。

代价是 CPU 侧的长度滞后一步,要按上一步的采样结果在 GPU 上修正。

**9. batch invariant 为什么和融合算子冲突?**

答:融合会改变归约的分块和顺序,而 batch 无关性要求顺序固定。

代码里打开 `DEEPINFER_BATCH_INVARIANT` 会关掉 `v41f_wv_o_proj` 和 `v41f_qkv_lora` 两个融合算子。所以这个开关默认是关的。

**10. 结构化输出为什么编译和推理分开?**

答:编译是把格式转成语法自动机,耗时且和请求无关;推理是每步推进自动机、算合法 token 集合。分开之后,编译异步做,不进关键路径。

实现用的是 xgrammar,代码里还留着缓存出过事故的 kill switch。

**11. 这套东西能直接跑别的模型或卡吗?**

答:不能。只支持 V4.1-Flash,只支持 SM100 和昇腾 950;FlashMLA 从 2025 年 9 月那版起就不支持 Hopper 了。

想在别的卡上跑,社区有往 SM80 移植的尝试,但要自己补不少东西。

**12. 155 万亿 token 一天怎么读?**

答:是一个集群、一个模型、一种流量形态下的自报数字,折合每秒 17.9 亿 token。

它能说明这套系统在 DeepSeek 自己的场景里跑通了,不能直接外推到别的模型或集群。

## 十五、总结

**1. 这不是通用引擎。** 单模型、双硬件、离线推理,范围收得很紧。

**2. 它的主战场是 decode。** wide-EP 加 EPLB,把访存受限的一段摊到更多卡上。

**3. KV 缓存搬出了显存。** 3FS 上约 100 PiB,换来任意前缀可命中和故障隔离。

**4. SWA 只重算 128 个 token。** 27.0 MB 降到 1.4 MB,差 19.1 倍。

**5. 投机解码从固定 5 改成挑着验。** 生产点省 28.4% 验证量,吞吐 +5.4%,96 并发 +11%。

**6. 异步调度填掉 GPU 的空转。** 代价是状态管理复杂一步。

**7. 昇腾这条栈已经能跑整条服务。** 算子到 98.5% 峰值,12 月 1 日补齐运行时。

**8. 集群那三层没开。** KV 系统、P/D 编排、跨副本负载均衡,要自己补。

如果对你有用,点个赞或关注,更新会持续。

---

*官方材料:DeepInfer 仓库的 README 和 doc/inference_deployment_qa.md(部署 Q&A,374 行),FlashMLA 的 README News 段,以及 DeepGEMM-Ascend、DeepEP-Ascend、DeepSelect、TileKernels 的提交记录。文中所有性能数字都来自这些材料,没有第三方复现,也没有本地实测:手上没有 SM100 和昇腾 950。*

*源码:代码摘录来自 DeepInfer 提交 68f0edb(2026-12-02),行号都指这个版本。调用链:`deepinfer/engine/llm_engine.py:889` 的 `step`,`deepinfer/worker/worker.py:90` 的 `execute_model_step`,`:188` 的异步调度分支,`:267` 的 `_post_process_step`。EPLB 参考实现在 `deepinfer/model_executor/layers/tilelang_ops/eplb_schedule.py:14`;置信率在 `deepinfer/sequence.py:90`;窗口校验在 `deepinfer/worker/model_runner.py:117`;确定性开关在 `deepinfer/model_executor/models/v4_modules/v41f_projections.py:40`;结构化输出在 `deepinfer/structure_output/compiler.py:6`。*

*数据说明:155 万亿 token/天、17.6 和 47.5 美元、moe_lb、TTL、2,560 与 128 个 token、DSpark 那张表,都抄自官方文档,原样保留。派生数是算的:每秒 17.9 亿 token = 155 万亿除以 86,400;昇腾峰值 432 TFLOPS 由 425/0.985、372/0.861、410/0.95、360/0.83 四次反推;SWA 的 27.0 MB 和 1.4 MB 按 20 层、528 字节每 token 算。EPLB 那张图是合成的:128 个专家、16 张卡、Zipf 负载,用仓库里那份贪心算法跑出来的,只演示算法,不是线上数据。*

*时间线里的日期取自各仓库的提交记录和发布说明;DeepInfer 建库 2026 年 10 月 16 日,首次公开 10 月 20 日,昇腾运行时补齐在 12 月 1 日,12 月 2 日修了 NPU 任务队列初始化。*
