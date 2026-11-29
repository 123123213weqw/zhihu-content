---
title: 怎么让 agent 做搜索,而不是改一版就交:提候选,评,存,选,和三种搭法
topics: []
status: published
url: https://zhuanlan.zhihu.com/p/2110344271161312366
id: 2110344271161312366
created: 2026-11-29
published: 2026-11-29
tags: [ai-agent, search, harness, alphaevolve, darwin-godel-machine, tirx]
column: c_2105626406768199400
---

2025 年 5 月,DeepMind 公布 AlphaEvolve。它找到了一种把两个 4 × 4 复数矩阵相乘的办法,只用 48 次标量乘法。论文里说这是 "the first improvement, after 56 years, over Strassen's algorithm in this setting"。

做这件事的不是某个更聪明的模型。是一个循环:模型改代码,评测器打分,数据库把通过的存起来,下一轮再挑出来写进提示词。

这篇讲这个循环。它和《让 agent 写 GPU kernel 怎么防作弊》那篇是一组:那篇讲怎么评,这篇讲提候选,存,选。

资料分三类。三个系统的代码和文档:TIRx-harness 和 flame_chase,逐行读的。论文和官方博客:AlphaEvolve,Darwin Gödel Machine,ImpossibleBench,METR。由这些推算的数。文中的代码都是原码。

## 一、搜索是一个循环

![一张循环图。四个方框顺时针排成一圈:左上是提候选,标着旋钮一,候选从哪来,下面写着 flame_chase 是两个 agent 轮流且每轮新会话,AlphaEvolve 是 Flash 求广 Pro 求深,DGM 是改自己的代码。右上是评,标着上一篇的九道闸门,下面写着 TIRx-harness 用投毒,改输入,留出集,AlphaEvolve 用由易到难的评测级联,DGM 先 10 题再 50 题再 200 题。右下是存,标着旋钮二,记忆放哪,分别是仓库里的 frontier 目录,程序数据库,agent 档案。左下是选,标着旋钮三,怎么选,分别是按家族留,MAP-elites 加岛屿模型,按分数和子代个数采样。方框之间的箭头依次写着候选带分数进来,通过的留下,下一轮从里面挑,挑中的做种子。中间写着预算花完才停](images/fig1_loop.png)

四步。提候选:agent 写出一个新版本。评:评测器跑它,给一个通过与否和一个数。存:通过的连同分数记下来。选:从记下来的里面挑几个,做下一轮的起点。

TIRx-harness 的目录把这四步摆得很清楚。候选在 `candidates/<负载>/scratch/<名字>/solution.py`。评是 `python evolution/benchmark/adapter.py <负载> <候选>`。存在 `frontier/index.json` 和它旁边的 `solution.py`。选的规则写在给 agent 的提示词里。

"评"是上一篇的内容。剩下的三步各有一个旋钮,三个系统拧得不一样。

在推理过程上做树搜索是另一条线,《树是怎么让搜索变快的:六种问法,一条道理》那篇讲过。

## 二、旋钮一:候选从哪来

最朴素的做法是让一个 agent 一轮一轮地改。问题是会话越滚越长。METR 在 2025 年 3 月量过,论文的原话是 "frontier AI time horizon has been doubling approximately every seven months since 2019",而 Claude 3.7 Sonnet 的 50% 时间跨度只有 50 分钟上下。

所以长搜索要切成轮。TIRx-harness 的文档用的是 Humanize 的 `flame_chase`,两个 agent 轮流,每一轮都是一个新会话。它的说明是:"Each turn is a fresh session, so the two share nothing but the repository."

核心的循环只有几行:

```python
    while True:
        role = roles[turn]
        chaser = agents[role]
        session = await chaser.spawn()
        try:
            await chaser.run(
                task, session=session, env=envs["workspace"], budget=quotas[role]
            )
        except BudgetExceeded as error:
            if not error.own:
                raise
        state["turn"] = turn = (turn + 1) % len(roles)
```

AlphaEvolve 换了个分法。它不按轮分,按模型分。论文的说法:Gemini 2.0 Flash 负责数量,给 "a higher rate of candidate generation"。Gemini 2.0 Pro 负责质量,给 "occasional, higher-quality suggestions"。

它改的范围也大。FunSearch 一次进化一个函数,十到二十行。AlphaEvolve 进化整个文件,论文说是 "up to hundreds of lines"。用户用 `# EVOLVE-BLOCK-START` 和 `# EVOLVE-BLOCK-END` 标出可以改的那几段,模型交回来的是 diff。论文的消融里,只进化一个函数的那种做法更差。

Darwin Gödel Machine 的候选是 agent 自己。每一轮它改一次自己的代码,产出一个新的 agent。

## 三、旋钮二:记忆放哪

三个系统都把记忆放在会话外面,每一条都带着自己的分数。

TIRx-harness 用仓库。`frontier/index.json` 给每个候选记九样东西:名字,相对路径,属于哪个家族,区别于别人的机制,实测的自己的时间,实测的基线时间,加速比,是不是当前全局最快,这条不同的路为什么值得留。

提示词还有一条:"Once the first member is admitted, Git `HEAD` must always represent a passing frontier."仓库里最新的一次提交,永远是一个通过的前沿。

![一张时序示意图。最上面是总预算的横条,例子是 24 小时,到点就停。下面两条泳道,第一个 agent 和第二个 agent 轮流,第 1,3,5 轮在上一条,第 2,4,6 轮在下一条,每一轮的方框里写着新会话。第 1,3,5 轮右上方有红色虚线,表示这一轮的限额到了就立刻切断。最下面是仓库的横框,两边唯一共享的东西,里面写着 frontier/index.json 记家族,机制,实测数字,为什么留。每一轮都有绿线指向仓库,表示把结果留下;下一轮有虚线从仓库指上来,表示读出当前的前沿。底下注明是示意图,按 50 分钟一轮估,24 小时约 29 轮](images/fig2_turns.png)

AlphaEvolve 用程序数据库。论文的说法,它存程序的时候 "with evaluation results (scores and program outputs) attached to them",目的是 "to optimally resurface previously explored ideas in future generations"。

Darwin Gödel Machine 用档案。原文是它 "builds an archive of all discovered agents"。编译不过的,或者改完丧失了编辑代码能力的,不进档案。

## 四、旋钮三:怎么选

这一步最容易做错。只留最快的,几轮之后所有候选都长一个样,搜索就停了。

TIRx-harness 的提示词用三句话堵这个口。"Do not converge on one optimization family."。"Treat diversity as durable search state, not merely round-level scheduling."。"Do not evict a distinct family solely because it is currently slower than the global best."。

AlphaEvolve 的选择写在数据库里。论文说它 "implements an algorithm that is inspired by a combination of the MAP elites algorithm and island-based population models"。

Darwin Gödel Machine 按两个量采样:分数高的机会大,子代少的机会大。原文是 "roughly proportional to each agent's performance score and inversely proportional to the number of its children"。另外 "All agents retain a non-zero selection probability"。

评分也要省着用。AlphaEvolve 用评测级联,先跑容易的测试集,过了才跑难的。Darwin Gödel Machine 在 SWE-bench 上先用 10 题看新 agent 还会不会改代码,再用 60 题,超过 40% 并且排进前两名,才上 200 题。

## 五、预算和停机

flame_chase 的预算有两层。总预算花完,整个运行结束。每一轮可以单独限时长,花费,输出 token。到了限额立刻切断,另一个 agent 从仓库里接着做。代码里那个 `graceful=False` 就是"立刻"的意思。

TIRx-harness 文档里的例子是 `-b duration=24h`。按 50 分钟一轮估:

$$24 \times 60 \div 50 \approx 29$$

一天不到 30 轮。实际的轮数由每一轮的限额决定,文档没有给默认值。

Darwin Gödel Machine 的 SWE-bench 那一组跑了 80 轮,每轮出一个新 agent,论文说一次运行 "takes about 2 weeks"。

## 六、到了什么程度

| 系统 | 做了什么 | 结果 |
|---|---|---|
| Darwin Gödel Machine | 改自己 80 轮 | SWE-bench 20.0% 到 50.0%,Polyglot 14.2% 到 30.7% |
| AlphaEvolve | 改 Gemini 训练里的一个矩阵乘 kernel | kernel 快 23%,整个训练省 1% |
| AlphaEvolve | 改 Google 数据中心的调度 | 平均回收 0.7% 的全球算力,上线一年 |
| AlphaEvolve | 50 多个数学公开问题 | 约 75% 追平,约 20% 改进最好结果 |
| TIRx-harness | Humanize 的 flame_chase 工作流,优化时断网 | KDA 前向 2.94 倍,反向 6.84 倍 |

![两张柱状图。左图是 Darwin Gödel Machine 改自己 80 轮前后的解决率:SWE-bench 从 20.0% 到 50.0%,Polyglot 完整基准从 14.2% 到 30.7%。右图是 ImpossibleBench 里反馈循环的两头,只交一次对比可以交多次:正常题的通过率从 80% 到 83%,不可能题的通过率从 33% 到 38%,后者就是作弊率](images/fig3_results.png)

涨从哪来,Darwin Gödel Machine 的论文给了两条。一条是把编辑工具改细了:"to allow more granular file viewing (by lines) and more precise file editing (by string replacement)"。

另一条是多次尝试再挑:"making multiple attempts to solve a task and using another FM to evaluate and select the best solution"。这一条本身就是一个小循环。agent 自己也会长出提候选,评,选来。

AlphaEvolve 那个 23% 和 1% 可以倒推一下。"快 23%" 折成时间省下的是:

$$1 - \frac{1}{1.23} = 18.7\%$$

整个训练只省 1%,说明这个 kernel 在训练时间里大约占 $1\% \div 18.7\% \approx 5\%$。单个 kernel 的提速传到端到端,要乘上它自己的占比。

## 七、换个模型还灵不灵

Darwin Gödel Machine 改自己的代码时用的是 Claude 3.5 Sonnet (New)。论文另做了一个实验:把搜出来的 agent 换个模型,在 200 道 SWE-bench 题上跑。

换成 o3-mini,原始的 agent 是 23.0%,搜出来的是 33.0%。换成 Claude 3.7 Sonnet,原始的是 19.0%,搜出来的是 59.5%。论文的结论是这些提升 "rather than being tightly coupled to the specific FM used during its run"。

说明涨的是 agent 自己的做法:工具怎么改细,上下文怎么管,怎么多次尝试再挑。这些写在 agent 的代码里,不在模型的权重里。

## 八、循环会放大两件事

第一件是钻空子。ImpossibleBench 测过反馈循环:正常题的通过率从 80% 到 83%,不可能题的通过率也从 33% 到 38%。不可能题做出来了,就是抄了近路。所以先有上一篇那些闸门,再放大搜索。

第二件是对着搜索集过拟合。Darwin Gödel Machine 在 Polyglot 上搜索时看的是 50 题的子集,最好的那个 agent 再上完整基准。子集上从 14.0% 到 38.0%,完整基准上是 14.2% 到 30.7%。差的 7.3 个百分点,是只对那 50 题成立的部分。

它另有交叉检验。SWE-bench 上搜出来的 agent,换到 Polyglot 是 28.9%,基线 14.2%。Polyglot 上搜出来的换到 SWE-bench 是 24.5%,基线 20.0%。两头都涨,说明学到的东西不止是题。

让 agent 改自己的那种搜索,还要多一道。Darwin Gödel Machine 的做法是 "All agent execution and self-modification processes are conducted within isolated sandboxed environments"。档案同时留了一份可以回看的修改谱系。

## 九、落到自己的环境

1. 把评价做成一条命令,输出通过与否和一个数。没有自动评价,这个循环转不起来。
2. 把候选和索引放进仓库,每条记下家族,实测数字,为什么留。
3. 外层循环用脚本跑:轮换 agent,每轮新会话,每轮设限额。
4. 选的时候按家族留,不按名次留。
5. 最后在没有参与搜索的题上再评一次。

| 你的情况 | 用什么 |
|---|---|
| 任务几分钟就能评完 | 单个 agent,多轮,带反馈 |
| 要跑几个小时以上 | flame_chase 这样的轮换,状态放仓库 |
| 有很多互相独立的点子 | 带数据库的进化式搜索,像 AlphaEvolve |
| 想改的是 agent 本身 | 档案加采样,像 Darwin Gödel Machine |

AlphaEvolve 的论文把第一条列为主要局限:"The main limitation of AlphaEvolve is that it handles problems for which it is possible to devise an automated evaluator"。要人手动做实验才能评的事,不在这个循环里。

## 十、哪些是实测,哪些是推算

三个系统的数来自论文和官方博客。TIRx-harness 的目录结构和提示词,flame_chase 的循环,是逐行读代码得来的,分别钉在提交 57c16b6 和 v0.1.0。

推算的数有四个。一天约 29 轮,是 24 小时除以 METR 量到的 50 分钟。快 23% 折成省 18.7%,是 1 减 1.23 的倒数。kernel 占训练时间约 5%,是 1% 除以 18.7%。过拟合的 7.3 个百分点,是 38.0 减 30.7。

第二张图是示意图,轮数和两条泳道是为了讲清楚画的。

## 十一、面试里会问的

**1. 让 agent 做搜索,指的是什么?**

答:一个循环。提候选,评,存,选。agent 写出新版本,评测器打分,通过的带着分数存起来,下一轮挑一部分做起点。前提是评价能自动,记忆要放在会话外面。

**2. 为什么长搜索要切成一轮一轮的?**

答:一个会话做不长。METR 量到前沿模型的 50% 时间跨度在 50 分钟上下。flame_chase 的做法是每一轮新会话,状态全放仓库,两边只共享仓库。每一轮还可以单独限时长,花费和 token。

**3. 选择的时候只留最快的,有什么问题?**

答:几轮之后所有候选都长一个样,搜索提前停在一个局部最优。TIRx-harness 的提示词规定不许收敛到一个家族,不许只因为慢就踢掉一个不同的家族。

**4. 搜索带来了提升,怎么知道不是对着题过拟合?**

答:在没有参与搜索的题上再评。Darwin Gödel Machine 在 50 题子集上涨到 38.0%,完整基准上是 30.7%。它还做了跨基准的检验,两头都涨。

**5. 搜出来的提升,换个模型还在吗?**

答:在。Darwin Gödel Machine 改自己的代码时用的是 Claude 3.5 Sonnet (New)。搜出来的 agent 换成 o3-mini,200 道 SWE-bench 题上从 23.0% 到 33.0%。换成 Claude 3.7 Sonnet,从 19.0% 到 59.5%。涨的是 agent 的做法,写在它的代码里。

**6. 能不能让 agent 搜索任何问题?**

答:不能,前提是评价能自动化。AlphaEvolve 的论文把它列为主要局限。评价有洞,搜索会把洞钻得更大,ImpossibleBench 测到反馈循环让作弊率从 33% 到 38%。

## 十二、总结

**1. 搜索是一个循环。** 提候选,评,存,选,预算花完才停。

**2. 候选要分着来。** 两个 agent 轮流,一组模型分工,或者改 agent 自己。

**3. 记忆放在会话外面。** 仓库,程序数据库,档案,每一条都带着分数。

**4. 选择要留多样性。** 按家族留,不只留最快的。

**5. 放大搜索之前先补评价。** 循环让正常题和作弊率一起涨,也会对着搜索集过拟合。

**6. 涨的是做法,不是权重。** 搜出来的 agent 换个模型,提升还在。

如果这个系列对你有用,点个赞或关注专栏,更新会持续。

---

*TIRx-harness: github.com/mlc-ai/TIRx-harness, 提交 57c16b6, `evolution/prompts/PROMPT.md`, `docs/optimization-runs.md`; 博客 MLC Community, 2026 年 9 月 29 日。*

*flame_chase: github.com/humanfia/flame-chase-flow, v0.1.0, `README.md` 和 `flame_chase/__init__.py`。*

*AlphaEvolve: arXiv 2506.13131, v1 2025 年 6 月 16 日; DeepMind 博客 2025 年 5 月 14 日, AlphaEvolve: A Gemini-powered coding agent for designing advanced algorithms。*

*Darwin Gödel Machine: arXiv 2505.22954, v1 2025 年 5 月 29 日。*

*ImpossibleBench: arXiv 2510.20270。METR 长任务: arXiv 2503.14499, Measuring AI Ability to Complete Long Tasks, v1 2025 年 3 月 18 日。*

*推算的过程在 `calc.py` 里, 结果在 `bench/calc_summary.json`。文中数字截至 2026 年 11 月 29 日。*
