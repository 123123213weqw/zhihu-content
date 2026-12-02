---
title: 一次提交里的文件是怎么绑在一起的:从复制整个目录,到内容就是名字
topics: []
status: published
url: https://zhuanlan.zhihu.com/p/2111493064850157880
id: 2111493064850157880
created: 2026-11-29
published: 2026-12-02
tags: []
---

每天 `git commit` 的人很多,能说清一次提交到底存了什么的,不多。

面试里问"git 的一次提交是什么",常见的回答是"一次改动"。再问一句:git 存的是改动,还是整个项目在那一刻的样子?改了一个文件,仓库里多了哪几个对象?不少人就卡住了。

这篇只讲一件事:git 靠什么保证一次提交里的文件互相配套,不会出现 A 是新版、B 是旧版。

## 一、最朴素的做法:每次都把目录复制一遍

想存一个版本,就把整个目录复制一份。拿 git 自己的仓库(v2.56.1)试:4,861 个文件,50.2 MB,导出一份要 1.02 秒。

这个仓库到现在有 82,454 次提交。每次都这么存,按抽样的每一版平均大小算下来是 1.85 TB。它的 `.git` 目录实际是 334 MB。

好处有一个:每一份都是完整的,一份里的文件一定互相配套。

麻烦有两个。一是占地方。只看主干上连着的 100 个提交,每次复制一份是 4.84 GB。git 为这 100 个提交(连同它们合并进来的分支)新增的对象,在盘上是 6.0 MB。

二是想知道两份之间改了什么,只能逐个文件比。v2.56.0 和 v2.56.1 之间改了 44 个文件,把两版都导出来用 `diff -rq` 比,要 90 毫秒。`git diff --name-only` 只要 3.1 毫秒。

![左图:三根柱子,主干上连着的 100 个提交两种记法各占多少,纵轴是对数。灰柱是每次都复制整个目录,100 份一共多少 GB;蓝柱是 git 为这 100 个提交新增的对象全部展开的大小;绿柱是这些对象在盘上的大小;灰柱是绿柱的多少倍写在上面。右图:从 v2.56.0 到 v2.56.1 改了 44 个文件,找出来要多久。灰柱是把两版都导出来逐个文件比(diff -rq),绿柱是 git diff --name-only,纵轴是对数](images/fig4_copy.png)

打个比方,交稿。每改一稿就把整本书复印一份存进柜子。哪一稿都是完整的,可柜子很快放不下。想知道第二稿和第三稿差在哪,得一页页对。

## 二、省空间的办法:只存改动

1975 年,Rochkind 在贝尔实验室做了 SCCS。它不再每个版本都整份留着:一个文件只存最早的版本,后面的版本存"相对前一版改了哪几行"。

1985 年,Tichy 的 RCS 把方向倒了过来:最新的版本存全文,旧的版本存"往回退要改哪几行"。最新的看得最多,取起来就最快。论文里的话是:"The most recent revision on the trunk is stored intact. All other revisions on the trunk are stored as reverse deltas."

实测。git 的 `Makefile` 在主干上有 1,500 个版本。每个版本都存全文是 88.7 MB。只存改动,是 654 KB,差 136 倍。

这 1,500 个版本交给 git:一个对象一个文件散着放,是 29.4 MB;打包之后是 1.64 MB,和补丁链是一个量级。git 省地方,靠的和补丁链是同一个办法:相似的版本只存差异。第六节再细说。

省了空间,代价在三处。

第一处,取版本要一路算。从第一版推到最新,要依次打 1,499 个补丁,14.3 毫秒。从最新退到最旧也一样,13.7 毫秒。git 取任意一版是 46 微秒,差 312 倍。

![左图:git 的 Makefile 的 1,500 个版本,四种存法各占多少字节,横轴是对数。灰柱是每个版本都存全文,橙柱是补丁链,蓝柱是 git 散着放(一个对象一个文件),绿柱是 git 打包之后。右图:取一个版本要多久,横轴是对数。两根橙柱是从第一版一路推到最新、从最新版一路退到最旧,浅橙是只推一半,绿柱是 git 直接取一版](images/fig3_patch.png)

第二处,坏了不报错。把中间一个补丁里的一行改掉,推出来的下一版就和真的差 1 行,没有任何提示。再一路推到最新,那一行又被后面的改动盖掉了,最后一版和真的一模一样,更查不出来。

git 那边,把中间那个版本的对象文件改掉一个字节,读的时候直接报错:

```
error: inflate: data stream error (invalid distance too far back)
fatal: unable to stream be1838953451f78443ab1a97f569428b2001fcfb to stdout
```

`git fsck` 也把它指了出来:`error: corrupt loose object 'be183895…'`。

第三处,文件和文件之间没有绑。每个文件一条链。"整个项目在第 100 版时的样子"是哪 4,861 个文件的哪一版,要另外记一张清单。清单记错了,就是 A 用了新版、B 用了旧版。

打个比方,记账。只留每一笔的流水,要知道某一天的余额,得从开户那天一笔笔加到那天。中间一笔抄错了,后面每天的余额都跟着错,账面上还看不出来。

## 三、git 的办法:内容就是名字

git 给每个文件的内容算一个 SHA-1,拿这个哈希当名字。算的时候不是只算内容:前面先拼一个头,依次是类型、一个空格、字节数、一个值为 0 的字节。

`hello world` 加一个换行,是 12 个字节。拼上头是 `blob 12\0hello world\n`,一共 20 个字节。对它算 SHA-1,得到 `3b18e512dba79e4c8300dd08aeb37f8e728b8dad`。

用 Python 的 hashlib 手算,和 `git hash-object --stdin` 的结果一样。提交和树也能这么算出来,三种都试过,全部一致。

git 里就是这几行,`object-file.c:459`,v2.56.1:

```c
void hash_object_file(const struct git_hash_algo *algo, const void *buf,
		      size_t len, enum object_type type,
		      struct object_id *oid)
{
	struct git_hash_ctx c;
	char hdr[MAX_HEADER_LEN];
	int hdrlen;

	hdrlen = format_object_header(hdr, sizeof(hdr), type, len);

	git_hash_init(&c, algo);
	git_hash_update(&c, hdr, hdrlen);
	git_hash_update(&c, buf, len);
	git_hash_final_oid(oid, &c);
}
```

头是 `format_object_header` 拼的,在 `object-file.c:102`,格式是 `"%s %"PRIuMAX`,后面跟一个 0 字节。SHA-1 的结果是 20 个字节,写成 40 位十六进制,这两个数定义在 `hash.h:209` 和 `hash.h:210`。

内容决定名字,有两个结果。

一是同样的内容,在哪儿都叫同一个名字。另建一个仓库,放同样的四个文件,写入的顺序不同,`docs` 目录还改了名,四个哈希一个不差。

二是内容改一个字节,名字就变了。名字对不上,读的人立刻知道东西不对。2005 年 4 月 7 日 git 的首个提交里,README 已经这么写了:"The object database is literally just a content-addressable collection of objects. All objects are named by their content, which is approximated by the SHA1 hash of the object itself."

git 里有名字的对象有四种:文件内容(blob)、树(tree)、提交(commit)、标签(tag)。头里带着类型,所以同一段字节当文件存和当表存,名字也不一样。

打个比方,档案编号。编号不是登记员给的,是从材料自己算出来的。材料变一个字,编号就换。想拿旧编号冒充新材料,对不上。

## 四、目录是一张表

光有文件的名字不够,还得知道它叫什么、在哪个目录下。git 用另一种对象记这件事:树。

树是一张表,一行一条,依次是:权限、空格、名字、一个 0 字节、20 个字节的哈希。哈希是文件的,这一行就是一个文件;哈希是另一张表的,这一行就是一个目录。

四个文件的小仓库,根目录这张表用 `git cat-file -p HEAD^{tree}` 看是这样:

```
100644 blob fc72a5c1094e203eefcd1c710f060957ebbbaac4	README.md
040000 tree 15365200c82784e67de517ca8cbdda00e59681e0	docs
040000 tree bab0acc124de72943eaf87bedabaf71bdb083748	src
```

存起来的样子里没有 `blob`、`tree` 这些字,也没有 40 位十六进制。开头 37 个字节是 `100644 README.md`,一个 0 字节,再跟 20 个字节的原始哈希,第一个字节是 `fc`。接着是 `40000 docs` 那一行,再接着 `src`。三行一共 98 个字节。

![左图:柱状图,文件放在第 d 层目录下(根目录算第 1 层),d 从 1 到 8,改它一次新增几个对象。每根柱子从下到上是 1 份文件内容(蓝)、d 张表(橙)、1 个提交(红),柱顶的数依次是 3,4,5,6,7,8,9,10,虚线是层数加 2。右图:根目录的树对象里第一条记录的每个字节,分成五段:权限 100644、一个空格、名字 README.md、一个 0 字节、20 个字节的子对象哈希](images/fig2_depth.png)

拼这张表的代码在 `cache-tree.c:490`,`update_one` 函数里:

```c
		strbuf_grow(&buffer, entlen + 100);
		strbuf_addf(&buffer, "%o %.*s%c", mode, entlen, path + baselen, '\0');
		strbuf_add(&buffer, oid->hash, repo->hash_algo->rawsz);
```

第一行拼"权限 空格 名字 0 字节",`%c` 那个参数就是 `'\0'`。第二行跟上 20 个字节。碰到子目录,它在 `cache-tree.c:386` 调自己:先把子目录的表拼出来,再拿子目录这张表的哈希写进自己这一行。

所以改一个文件,新增的对象是数得出来的。实测改 `src/util.py`:一份新的文件内容、`src` 这张表、根目录这张表、一个提交,一共 4 个。`docs` 那张表和另外三个文件的内容,一个字节都没动。

![两幅对象图。左幅是第一次提交的 8 个对象:提交在上,指向根目录的树;根目录的树有三行,指向 README.md 的文件内容、docs 目录的树、src 目录的树;docs 的树指向 guide.md 的内容,src 的树指向 main.py 和 util.py 的内容。右幅是改了 src/util.py 再提交一次:红色的 4 个是新增的,新提交、新的根目录的树、新的 src 的树、util.py 的新内容;其余灰色的对象和上一次提交共用,没有重写](images/fig1_objects.png)

文件放得越深,要重写的表越多。放在第 d 层目录下(根目录算第 1 层),改它一次新增 d + 2 个对象:1 份内容,d 张表,1 个提交。实测 d 从 1 到 8,一个不差。

只改名、不改内容,一份内容都不用新增。只有两张表和一个提交,3 个。

还有一处容易误会:目录自己的名字,不在它自己的表里,在上一级的表里。把 `docs` 改名成 `doc`,里面的文件不动,`doc` 这张表的哈希和原来 `docs` 的一模一样,都是 `15365200`。

打个比方,图书馆的目录卡。总卡上不写每本书在哪,只写"三楼的书看 3 号卡,四楼看 4 号卡",每张卡再指向更小的卡,最后指到书。挪动三楼的一本书,要重写的是从总卡到这本书路上的那几张,四楼的卡不用碰。

## 五、提交:哪一棵树,接在谁后面

一次提交是第三种对象。它是一小段文字:

```
tree bc5cad1c437989a020426202dc8286c2785a723f
author Bench <bench@example.com> 1767225600 +0000
committer Bench <bench@example.com> 1767225600 +0000

first
```

第一行是根目录那张表的哈希。从第二个提交起,多一行 `parent`。然后是作者、提交人,空一行,是说明。

它的名字也是同样算出来的:`commit`、字节数、0 字节,再拼上这段文字。这段文字里有树的哈希,树里有文件的哈希。所以提交的名字,把整棵树都包了进去。

拼这段文字的代码在 `commit.c:1690`:

```c
	strbuf_addf(buffer, "tree %s\n", oid_to_hex(tree));

	/*
	 * NOTE! This ordering means that the same exact tree merged with a
	 * different order of parents will be a _different_ changeset even
	 * if everything else stays the same.
	 */
	for (i = 0; i < parents_len; i++)
		strbuf_addf(buffer, "parent %s\n", oid_to_hex(&parents[i]));

	/* Person/date information */
	if (!author)
		author = git_author_info(IDENT_STRICT);
	strbuf_addf(buffer, "author %s\n", author);
	if (!committer)
		committer = git_committer_info(IDENT_STRICT);
	strbuf_addf(buffer, "committer %s\n", committer);
```

整条调用链是这样走的。`git commit` 进 `builtin/commit.c:1698` 的 `cmd_commit`。它先调 `prepare_index`(`builtin/commit.c:351`),把暂存区准备好。表不是现成的,`prepare_index` 就在 `builtin/commit.c:488` 调 `cache_tree_update`。`cache_tree_update` 在 `cache-tree.c:547` 调上一节看过的 `update_one`,把表一张张写进仓库。

然后回到 `cmd_commit`,`builtin/commit.c:1938`:

```c
	if (commit_tree_extended(sb.buf, sb.len, &the_repository->index->cache_tree->oid,
				 parents, &oid, author_ident.buf, NULL,
				 sign_commit, extra)) {
		rollback_index_files();
		die(_("failed to write commit object"));
	}

	if (update_head_with_reflog(current_head, &oid, reflog_msg, &sb,
				    &err)) {
```

`commit_tree_extended` 在 `commit.c:1720`,把提交对象写进仓库。`update_head_with_reflog` 在 `sequencer.c:1261`,把分支挪到这个新提交上。

树只看内容,提交还看历史。实测同一棵树连着提交两次:两次的树都是 `978ddc56`,提交是 `2c4a3e7b` 和 `2134ae09`。时间不一样,提交的名字就不一样。

分支只是一个文件。现在默认的方式下,`.git/refs/heads/main` 里是一行 40 位的哈希加一个换行,41 个字节。`.git/HEAD` 里是 `ref: refs/heads/main`,21 个字节。写这个文件的代码在 `refs/files-backend.c:2067`:往文件里写 40 位哈希,再写一个换行。

打个比方,登记卡。一张卡写两件事:用的是哪一版总目录,接在哪张卡后面。分支是贴在某张卡上的一个标签,提交一次,标签挪到新卡上。

## 六、所以一次提交里的文件一定互相配套

把前面几节连起来,是三句话。提交指向一棵树。树里的哈希是内容的名字。内容变了名字就变,一路传到提交的名字上。

没有人盯着"这次提交里的 A 和 B 是不是同一版"。它是算出来的:提交的名字一样,树就一样,每个文件的内容就一样。

换来四样东西。

**任何一次提交都是完整的一版。** 取出哪一次,拿到的都是那一版配套的全部文件,不用先找清单再逐个对版本号。

**两台机器比一个名字就够了。** 两个人 clone 同一个仓库,提交哈希一个不差,因为名字不是服务器发的号,是内容算出来的。

**坏没坏,能查。** `git fsck` 把 git 自己仓库里 412,997 个对象挨个重算一遍,38.2 秒,没有报错。

**旧的版本不占多少地方。** git 自己的仓库一共 412,997 个对象:83,187 个提交,165,824 张表,163,985 份文件内容,1 个标签。全部展开是 8.31 GB,盘上是 317 MB。

![三幅图,都是 git 自己的仓库 v2.56.1。左幅:412,997 个对象按类型数的柱状图,提交 83,187,树 165,824,文件内容 163,985,标签 1;旁边写着树里一共 5,943 万条记录,指向 163,985 份不同的内容,平均每份被 344 条记录指着。中幅:全部展开和盘上实占各多少字节,按合计和四种类型分组,纵轴是对数。右幅:抽样 1,200 个提交,每个提交带来多少个新对象,累计占比的阶梯线,虚线标出中位数和 90% 分位](images/fig5_real.png)

能这么省,是因为表里大部分行指向的是别人已经存过的内容。165,824 张表里一共 59,433,822 行,指向的文件内容只有 163,985 份。平均每份内容,被 344 行指着。

盘上的大小还有第二层。对象一个一个散着放的时候,每个是一个文件,只做了压缩。git 会定期把它们打包。打包时,相似的版本只存差异:76.3% 的对象是这样存的。

所以准确的说法是:逻辑上 git 存的是一版一版的快照,磁盘上存的是快照之间的差异。

一个提交带来的新对象也不多。从 git 自己的仓库里抽 1,200 个提交,每个带来的新对象中位数是 4 个,96.4% 的提交不超过 10 个。

最多的一次带来了 133 个。

打个比方,接力赛的成绩单。每张成绩单上都抄着前一棒的号码。要看最后一棒的成绩可不可信,不能只看最后一张,得一张张往前看。

## 七、git 怎么知道你改了什么:暂存区

`git commit` 之前要先 `git add`。add 把每个文件的内容算成哈希,在暂存区里记一行:权限、哈希、路径。`git ls-files --stage` 看到的是:

```
100644 fd4fb56b6d56789369d4824ad10999369127f5c7 0	.b4-config
```

提交之后,树里对应的一行是 `git ls-tree -r HEAD` 看到的:

```
100644 blob fd4fb56b6d56789369d4824ad10999369127f5c7	.b4-config
```

哈希是同一个。暂存区就是下一次提交那张表的草稿,`git write-tree` 把它原样变成树对象。实测写出来的树,和 `HEAD` 指向的那棵是同一个哈希。

暂存区里除了路径和哈希,还记着文件当时的大小和修改时间。`git status` 先比这些:没变的文件,不用再读内容。

实测一棵 4,859 个文件、50.2 MB 的树。空仓库里 `git add -A` 要 1.27 秒,给 4,745 个文件写了对象。另外 114 个文件和别的文件内容完全一样,直接共用。

同样这些文件,只用 `git hash-object` 算哈希、不写对象,是 0.18 秒。add 多出来的时间,大半花在把 4,745 个对象一个个写到盘上。

什么都没改时,`git status` 是 9.6 毫秒。把所有文件的修改时间都改掉,内容不动,`git status` 第一次要 0.22 秒,因为每个文件都得重新读一遍。紧接着再来一次,又是 9.8 毫秒。

![左图:暂存区里的一条记录分成四段,权限 100644、文件内容的哈希(40 位)、暂存编号 0、路径;下面写着提交之后树里对应的那一行,哈希是同一个。右图:一棵 4,859 个文件的树上,五个操作各要多久,横轴是对数:空仓库里 git add -A,什么都没改的 git status,改了一个文件的 git status,改掉所有文件的修改时间后的第一次 git status,紧接着再来一次](images/fig7_status.png)

打个比方,装箱单。发货之前,先把要装的东西列成单子,每样写上编号,单子确认了才封箱。单子上还顺手记了每箱的重量,下次对单子先称重量,重量一样的就不用开箱。

## 八、改历史为什么这么难

提交里写着 parent 的哈希。每个提交的名字,都把前面所有提交的名字包在里面。

实测 20 个提交。把第 10 个的说明改掉,内容一个字不动,用同样的身份和时间重造后面的提交。第 10 个到第 20 个,11 个提交的哈希全变了。前 9 个没变。最新那棵树也没变,还是 `75189308`。

![上下两排各 20 个方框,是 20 个提交改之前的哈希和改之后的哈希,每个方框里是提交编号 c01 到 c20 和哈希的前 6 位,箭头指向各自的 parent。改之后那一排里,前 9 个还是灰的,c10 到 c20 是红框:把 c10 的说明改了,这 11 个提交的哈希都变了。最下面的树没有变](images/fig6_chain.png)

变了的链推不上去。改之前先 push 过一次,改完再 push:

```
 ! [rejected]        main -> main (non-fast-forward)
error: failed to push some refs to '…/origin.git'
hint: Updates were rejected because the tip of your current branch is behind
hint: its remote counterpart. If you want to integrate the remote changes,
hint: use 'git pull' before pushing again.
```

对方那边最新的提交是 `c723e179`,这边是 `1d3a2671`,不在同一条链上,git 拒绝了。加 `--force` 才推得上去。推完,对方那边的 `main` 就指向 `1d3a2671`。

这是设计出来的。历史一旦被改写,名字一定变,别人能发现。

## 九、哈希撞了怎么办

SHA-1 的结果是 160 位。两份不同的内容算出同一个哈希,就是撞了。41.3 万个对象里撞上一对的概率,按生日问题估:

$$p \approx \frac{n(n-1)}{2 \cdot 2^{160}}$$

$n$ 是对象数。代入 412,997,得 $5.8 \times 10^{-38}$。想要百万分之一的概率,要有 $1.7 \times 10^{21}$ 个对象。

2017 年 2 月 23 日,Stevens 等人公布了 SHA-1 的第一例公开碰撞:两个内容不同的 PDF,哈希一样。shattered.io 上写的是算了 $2^{63}$ 次。论文摘要写的是,相当于约 6,500 个 CPU 年加 100 个 GPU 年,比瞎试快十万倍以上。

git 的应对分三步。2.13.0(2017 年 5 月)起,默认用带碰撞检测的 SHA-1,发布说明的原话是"has been integrated and made the default"。2.29.0(2020 年 10 月)加入 SHA-256,发布说明写的是"marked as experimental"。2.51.0(2025 年 8 月)的发布说明写"Flipping the default hash function to SHA-256 at Git 3.0 boundary is planned"。

到 2.56.1,默认的还是 SHA-1。

论文里的碰撞对 git 还不够用。git 里要撞得上,得是两个合法的、有内容的对象哈希相同,还得让对方把他那份当成你的用掉。

## 十、来历:一张时间线

| 时间 | 发生了什么 | 解决了什么 |
|---|---|---|
| 1975 年 | Rochkind 在贝尔实验室做 SCCS | 老版本不再整份留着,存相对前一版的改动 |
| 1979 年 | Merkle 的博士论文 | 每条记录带上子记录的哈希,验最上面一条就要验到底 |
| 1985 年 | Tichy 的 RCS | 最新版存全文,旧版本存往回退的改动 |
| 2003 年 4 月 | Monotone 的第一个版本 | 用 SHA-1 标识文件内容 |
| 2005 年 4 月 6 日 | 内核社区和 BitKeeper 分手 | 得有自己的版本管理工具 |
| 2005 年 4 月 7 日 | git 的首个提交 | 对象由内容命名,表可以引用表 |
| 2005 年 7 月 26 日 | Linus 把 git 交给 Junio C Hamano 维护 | 有了专门的维护者 |
| 2005 年 12 月 21 日 | git 1.0.0 | 第一个正式版本 |
| 2017 年 2 月 23 日 | SHAttered:SHA-1 的第一例公开碰撞 | SHA-1 不能再放心用 |
| 2017 年 5 月 9 日 | git 2.13.0 | 带碰撞检测的 SHA-1 成为默认 |
| 2020 年 10 月 19 日 | git 2.29.0 | 可以建 SHA-256 的仓库 |
| 2023 年 8 月 21 日 | git 2.42.0 | 放缓对 SHA-256 仓库的警告,和 SHA-1 仓库仍不能互通 |
| 2025 年 8 月 17 日 | git 2.51.0 的发布说明 | 计划在 3.0 把默认哈希换成 SHA-256 |
| 2026 年 10 月 17 日 | git 2.56.1 | 默认仍是 SHA-1 |

## 十一、一条道理:内容就是名字

回头看,三种办法的差别在"一个版本的身份从哪儿来"。

复制整个目录,身份就是"第几份"。每一份都是对的,只是占地方,版本之间也难比。

只存改动,身份是"哪个文件的第几版"。每个文件一条线,线和线之间没有绑,配套要靠另外一张清单。

git 的办法,身份是从内容里算出来的。文件内容的名字是内容的哈希,表的名字是表里所有哈希的名字,提交的名字是树的哈希接上历史的哈希。

于是"一次提交里的文件互相配套"不再要人保证。配套是名字的一部分。

打个比方,封条。封条上不写箱子里有什么,只写箱子全部内容合起来的一个编号。少一样、换一样,编号就对不上。

## 十二、怎么存版本:一张表

| 办法 | 占的地方 | 取任意一版 | 一版之内配不配套 | 中间坏一点 | 两台机器怎么对版本 |
|---|---|---|---|---|---|
| 每次复制整个目录 | 最多,每版一份完整的 | 直接拿 | 配套 | 那一份坏了,看不出 | 逐个文件比 |
| 每个文件存改动(SCCS,RCS) | 少 | 要一路打补丁 | 不保证,要另记清单 | 后面的版本跟着错,不报错 | 逐个文件比版本号 |
| 内容就是名字(git) | 少,相同的内容只存一份 | 一次查找 | 配套,是算出来的 | 读的时候报错 | 比一个提交哈希 |

## 十三、面试里会问的

每个问题给一段能直接说出口的回答。先结论,再机制,最后一个数。

**1. git 存的是快照还是差异?**

答:对象层面是快照。每个提交指向一棵树,树里记着每个文件内容的哈希。差异只在打包的时候用,把相似的版本只存改动,省磁盘。

实测 git 自己的仓库,8.31 GB 的对象,盘上是 317 MB。

追问:那 `git diff` 是怎么来的?答:临时比两棵树算出来的,不是存好的。

**2. 一次提交新增了哪些对象?**

答:改了几个文件,就新增几份文件内容,再加上路径上经过的几张表,和一个提交。文件在第 d 层目录下,改它一次新增 d + 2 个。

实测改第 2 层的一个文件,新增 4 个。只改名不改内容,新增 3 个。

**3. commit 的哈希是怎么算出来的?**

答:对"commit,空格,字节数,0 字节"加上提交对象的文字,算 SHA-1。提交对象的文字里有树的哈希、parent 的哈希、作者、提交人和时间。

实测用 Python 的 hashlib 手算,和 `git rev-parse` 的结果一致。

**4. 内容没变,再提交一次,哈希为什么不一样?**

答:因为提交的哈希里有时间和 parent。树只看内容,所以两次的树哈希一样。

实测两次提交是 `2c4a3e7b` 和 `2134ae09`,树都是 `978ddc56`。

**5. 暂存区是干什么的?**

答:它是下一次提交那张表的草稿,每行是路径和文件内容的哈希。`git commit` 把它原样变成树对象。

实测 `git write-tree` 写出的树,和提交后 `HEAD` 指向的树是同一个哈希。

**6. 分支是什么?**

答:现在默认的方式下,分支是一个文件,里面是一行提交哈希,41 个字节。HEAD 也是个文件,写着当前在哪个分支上。提交一次,分支文件里的哈希换一次。

追问:以后还是文件吗?答:git 2.51.0 的发布说明写了,3.0 起新建的仓库默认改用 reftable,引用集中存。"名字指向一个提交"这件事不变。

**7. git 怎么知道哪些文件改了?**

答:先比文件的大小和修改时间,和暂存区里记的一样就跳过,不一样的才重新读内容算哈希。

实测改掉所有文件的修改时间后,`git status` 第一次 0.22 秒,再来一次 9.8 毫秒。

**8. 改了历史为什么要 force push?**

答:提交的名字把前面所有提交的名字都包在里面,改一个,后面的全变。对方那边最新的提交,在新链上没有,git 判定不是往前走,拒绝。

实测改第 10 个提交的说明,后面 11 个提交的哈希全变。

**9. 两个仓库怎么确认是同一个版本?**

答:比提交哈希。哈希是从内容算出来的,不是服务器发的号。同样的内容在哪台机器上算,都是同一个名字。

实测另建一个仓库放同样的文件,四个哈希一个不差。

**10. SHA-1 被攻破了,git 怎么办?**

答:默认的 SHA-1 从 2.13.0 起带碰撞检测,SHA-256 仓库从 2.29.0 起可用。默认哈希计划在 3.0 换成 SHA-256,到 2.56.1 还没换。

2017 年那次碰撞,算了约 6,500 个 CPU 年加 100 个 GPU 年。

**11. `git log` 里只显示几位哈希,会不会撞?**

答:会,所以 git 按仓库里对象的多少定显示几位,保证当前不重复。对象越多,显示得越长。

实测 git 自己的仓库显示 10 位,20 个提交的小仓库里是 7 位。

**12. Merkle 树和 git 的树是一回事吗?**

答:是一类东西。1979 年 Merkle 的结构,是每条记录带上子记录的哈希。git 的树多了一样:每条记录上写着名字。

所以改一个文件的名字,变的是上一级的表,文件内容不变。

## 十四、总结

**1. 文件之间靠哈希绑。** 提交指向一棵树,树套着树,最下面是文件内容的哈希。

**2. 内容就是名字。** 头加内容算 SHA-1,内容变一个字节,名字就变。

**3. 一次提交一定配套,是算出来的。** 不靠清单,不靠人盯。

**4. 快照不费空间。** git 自己的仓库 8.31 GB 的对象,盘上 317 MB。

**5. 改一个文件,新增层数加 2 个对象。** 1 份内容,沿途的表,1 个提交。

**6. 省空间靠打包时的差异。** 76.3% 的对象是按增量存的。

**7. 历史改一个字,后面的名字全变。** 实测 20 个提交改第 10 个,11 个变了。

**8. 暂存区是下一张表的草稿。** add 时记下哈希和文件状态,status 先比状态。

如果对你有用,点个赞或关注,更新会持续。

---

*实测方法:一台 Linux CPU 服务器,Intel Xeon Platinum 8352V。除了专门说明的,用的都是 git 自带的命令行,版本 2.34.1。小仓库的演示里,提交身份和时间是写死的,所以哈希可以复现。真实仓库的数字来自 git 自己的仓库,只取 v2.56.1 这一个 tag(提交 03b41523c5),主干上共 82,454 次提交。① 复制整个目录:把每一版用 `git archive` 导出成一个普通目录,字节是那一版所有文件的大小之和;"全历史复制多少"是用抽样提交的平均大小乘提交数算的。② 找改动:`diff -rq` 和 `git diff --name-only` 各跑 5 次取中位数。③ 补丁链:`Makefile` 在主干上有 1,500 个版本,补丁是相邻两版之间按行的增删改,由 Python 的 difflib 算出来;从第一版往后推和从最新版往前退各量 3 次取中位数。交给 git 的那一组,是把这 1,500 个版本各做一次提交后 `git gc`。④ 对象和表:用 `git cat-file --batch-all-objects` 列出全部对象,再把 165,824 个树对象挨个读出来数行。每个提交带来的新对象,是从 61,126 个非合并提交里隔一段抽一个,共 1,200 个。⑤ 暂存区:把 v2.56.1 导出后放进一个空仓库,`git status` 类的量 5 到 9 次取中位数,改修改时间那一次只量 1 次。脚本在 bench/ 下,结果在 bench/results/,正文和图里的数都由 calc.py 从结果文件里算出。*

*历史与文献:Rochkind,The Source Code Control System,IEEE Transactions on Software Engineering SE-1(4):364-370,1975。Merkle,Secrecy, Authentication, and Public Key Systems,博士论文,Stanford University,1979;其中的哈希树见 Merkle,A Certified Digital Signature,Advances in Cryptology: CRYPTO '89 Proceedings,LNCS 435:218-238,1990。Tichy,RCS: A System for Version Control,Software: Practice and Experience 15(7):637-654,1985。Corbet,The kernel and BitKeeper part ways,LWN.net,2005 年 4 月 6 日。Torvalds,Re: Kernel SCM saga..,linux-kernel 邮件列表,2005 年 4 月 7 日。git 的首个提交 e83c5163316f,2005 年 4 月 7 日。Torvalds,Meet the new maintainer..,LWN.net,2005 年 7 月 26 日。Stevens,Bursztein,Karpman,Albertini,Markov,The first collision for full SHA-1,CRYPTO 2017,LNCS 10402:570-596;IACR ePrint 2017/190。Chacon 和 Straub,Pro Git 第 2 版,第 10 章 Git Internals,Apress,2014。git 的发布说明:2.13.0,2.29.0,2.42.0,2.51.0。*

*源码与数据:git 的代码摘录来自 v2.56.1(提交 03b41523c5),行号都指这个版本。调用链:`builtin/commit.c:1698` 的 `cmd_commit`,`:351` 的 `prepare_index`,`:488` 调 `cache_tree_update`(`cache-tree.c:526`),`cache-tree.c:547` 调 `update_one`(`cache-tree.c:306`),`builtin/commit.c:1938` 调 `commit_tree_extended`(`commit.c:1720`),`:1945` 调 `update_head_with_reflog`(`sequencer.c:1261`),分支文件由 `refs/files-backend.c:2058` 的 `write_ref_to_lockfile` 写出。格式见 git 仓库里的 `Documentation/gitformat-loose.adoc`、`gitformat-pack.adoc`、`gitformat-index.adoc`、`technical/reftable.adoc` 和 `technical/hash-function-transition.adoc`。表中数字截至 2026 年 11 月 29 日。*
