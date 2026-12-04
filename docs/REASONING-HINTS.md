# 推理提示草稿：“社会学家会怎么算”（待你审阅，尚未运行）

状态：**草稿 v1，验证未通过，不要运行。** 实际发给模型的是下面的英文，这里配中文说明。

## 验证记录（2026-12-04）

示范里的每条实质性说法都当作命题，用 539 名备用受访者核对（不碰评测集和考试样本）。12 条里 8 条能用数据检验，结果见 `reports/hint-validation.md`。8 条中 4 条成立，1 条不够准确，2 条错误或没有数据支持，1 条方向一致但检验力弱。其余 4 条数据里检验不了。

两处错误：劳动参与率的下降从 65 岁开始，不是草稿写的“五十多岁后期”；“健康是主要影响因素”在数据里看不到支持。

结论：这段示范是我（AI）根据作者的一句话描述写出的，不能当作“社会学家会怎么算”的可靠依据。v2 按 `reports/hint-validation.md` 末尾的规则重写，并由作者定稿。

## 我的理解

提示不是告诉模型“你是社会学家”，而是**示范社会学家会怎么算**，然后让它照着算。两种思路：

1. **结构性推理**：这个变量的分布是什么形状（正态、偏态、长尾）；它受什么限制（“一个人的 X 受 Y 限制”）；它受什么影响、经由什么中介（“X 影响它，并且通过 Z 起作用”）。
2. **想一个相似的例子**：在脑中调出一个具体的、背景相似的人或一群人，从他们身上得出答案，再按本例的特点调整。

每个任务（逐人生成、分布表）各写两段示范，共四段。

## 设计上的三个选择

- **示范里不透露被评分变量的答案。** 分布表的示范用一道调查里没有的题（兄弟姐妹数）；逐人生成的示范用一个虚构的人，而且只演示推理过程，不给最终的 21 个答案。这样测到的是“方法有没有被学会”，而不是“有没有把答案告诉它”。
- **模型要先照着推理，再作答。** 推理限制在很短的篇幅内，答案格式不变。
- **示范放在官方框架之后、问题之前。** 官方框架一字不改。

## 思路一：结构性推理

### 分布表任务（给一个群体，报某道题的分布）

```
HOW A SOCIOLOGIST WOULD ESTIMATE THIS DISTRIBUTION. Below is a worked example on a
question that is not part of this survey. Use the same three steps for the question
asked here.

Question: "How many brothers and sisters did you grow up with?" Group: people aged 60 and over.

Step 1, shape. What kind of distribution is this? Family size is not bell-shaped. It is
skewed with a long right tail: most people have 0 to 3 siblings and a few have 8 or more.
So the shares fall off steadily, and the extreme category keeps a small real share
instead of zero.
Step 2, limits. What bounds the answer? It cannot be negative. Very large numbers are
possible but rare. People aged 60 and over were born before 1960, when large families
were more common than they are today, so the tail is heavier than it would be for
people in their twenties.
Step 3, causes and paths. What moves this answer, and through what? Birth cohort is the
main influence. The family's religion and region matter too, but mostly through cohort
and family background. So for this group the whole distribution shifts toward larger
families; its shape does not change.
```

中文对照：第一步想分布形状（兄弟姐妹数是长尾右偏，不是正态）；第二步想限制（不能为负，很大但少见，这个年龄段出生得早，大家庭更常见）；第三步想原因和路径（出生队列是主因，宗教和地区主要通过队列和家庭背景起作用）。

### 逐人生成任务（给一个人的背景，写出 21 个答案）

示范里只演示两道题的推理，其余让模型照做。

```
HOW A SOCIOLOGIST WOULD WORK OUT ONE PERSON'S ANSWERS. Below is a worked example on a
fictional person. Ask yourself the same three questions for every answer of the person
described above.

Person: a 68-year-old woman whose mother and father finished high school.

Age at first childbirth.
Shape: for women of this cohort the ages cluster in the early to mid twenties with a
tail to the late thirties, next to a separate group with no children at all.
Limits: this answer exists only if she has children, and it cannot fall outside her own
life: not before her early teens and, for this cohort, rarely after 35.
Causes and paths: her birth cohort sets the typical age. Education raises the age,
mostly through later marriage and later work. Her parents' education acts through her
own education.
So first decide whether she has children, and only then draw an age from that
distribution. Do not jump to the most common age.

Labor force participation.
Shape: this is a yes/no answer whose share changes steeply between the late fifties and
the late sixties.
Limits: a person can be in the labor force only while health allows and, for most jobs,
only up to a certain age.
Causes and paths: at 68, age and health are the main influences; her education matters
mostly through the kind of work she did, which decides whether work is still available.
So at 68 she is more likely than not out of the labor force, but a real minority still
work, and that minority must stay possible.
```

## 思路二：想一个相似的例子

### 分布表任务

```
IMAGINE A SIMILAR EXEMPLAR. Below is a worked example on a question that is not part
of this survey. Use the same approach for the question asked here.

Question: "How many brothers and sisters did you grow up with?" Group: people aged 60 and over.

Picture a concrete set of people of this kind whom you know well: for example the older
relatives and neighbours of a family you can picture, about twenty people in their
sixties and seventies. Go through them one by one and count each one's siblings: two
grew up as only children, five have one sibling, six have two or three, and two come
from families with seven or more. Scaled to 100 people, that gives the shares.
```

### 逐人生成任务

```
IMAGINE A SIMILAR EXEMPLAR. Below is a worked example on a fictional person. Use the
same approach for the person described above.

Person: a 68-year-old woman whose mother and father finished high school.

Picture one specific person you know, or can picture clearly, who fits this
description: where she lives, how she spent her working life, her family, her health,
what she cares about. Take that person's circumstances as the starting point for each
answer: the kind of work she did, whether she is still working, how many children she
had and at what ages, her health, her income, her views. Then remember that the
respondent is one random person among everyone with this background: keep what such
people share, and where they differ, let the answer fall on any of the real
possibilities.
```

## 示范之后的作答要求（草稿）

```
Think the same way first: write your reasoning in at most 120 words, without braces.
Then give the answer. Do not copy numbers from the example; it only shows the method.
```

答案格式（为了容纳推理，外面包一层）：

- 分布表：`{"reasoning": "...", "distribution": {"<answer>": p, ...}}`
- 逐人生成：`{"reasoning": "...", "answers": {21 个字段}}`

## 对比方案（草稿）

开发集 809 人，`deepseek/deepseek-v4.1-flash`，先各跑 1 次：

| 任务 | 基线 | 思路一 | 思路二 | 两种都给 |
|---|---|---|---|---|
| 逐人生成（809 通） | 官方提示词 | 加结构性推理示范 | 加相似例子的示范 | 两段都加 |
| 分布表（约 4,000 通） | 现有问法 | 同上 | 同上 | 两段都加 |

## 关于模型

`deepseek/deepseek-v4.1-flash` 默认会先自己推理。实测一道简单的分布表问题给了
3,000 个 token 仍未结束，一直在重复，正文为空。所以所有调用都显式关闭它的自带
推理（`reasoning.enabled = false`）。关闭后一通分布表调用约 $0.00007，输出正常。
