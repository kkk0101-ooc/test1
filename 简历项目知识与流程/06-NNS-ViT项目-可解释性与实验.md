# NNS-ViT 项目：可解释性与实验流程

## 1. 当前可确认的信息

根据 ../简历.md：项目将 Neural Network Scanner（NNS）扩展到 Vision Transformer，目标是从“模型看哪里”推进到神经元层面的“模型学到了什么”，并关注注意力中的特征内容传播。本人负责方法设计、算法实现、实验验证、内部机制分析和论文撰写。

当前没有该论文正文和项目代码，因此 NNS 的精确算法、EE 公式、“准确率提升”的任务口径与实验数值都必须从原论文和代码回填，不能根据项目简介猜测。

## 2. ViT 基础流程

输入图像被切成 \(N=HW/P^2\) 个 patch，每个 patch 展平并线性投影，再加入位置编码和可选的 CLS token：

\[
Z_0=[x_{cls};x_p^1E;\ldots;x_p^NE]+E_{pos}
\]

Pre-Norm Transformer block 可写为：

\[
Z'_l=Z_{l-1}+\operatorname{MSA}(\operatorname{LN}(Z_{l-1}))
\]

\[
Z_l=Z'_l+\operatorname{MLP}(\operatorname{LN}(Z'_l))
\]

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

解释 ViT 时必须区分：

- Attention weight 表示 Token 间的信息路由权重，不等于完整因果贡献；
- Value 决定被传递的内容，只看 QK attention map 会遗漏内容信息；
- Residual、MLP、LayerNorm 和多层组合都会改变最终表征；
- “神经元”可能指 MLP channel、attention head dimension、hidden dimension 或其他定义，必须以 NNS 方法为准。

## 3. 需要从项目恢复的核心问题

1. 现有注意力可视化为什么只能回答“看哪里”，不能充分说明“学到了什么”？
2. 原始 NNS 怎样定义和定位神经元语义？
3. ViT 的 Token × Channel 表征、MHSA 与残差给 NNS 扩展带来什么新问题？
4. NNS-ViT 在哪个张量位置定义神经元，怎样映射回空间或语义？
5. 特征内容怎样跨 Attention、Residual 和 MLP 传播？
6. EE 的全称、公式、方向和统计口径是什么？

## 4. 方法流程模板

拿到论文和代码后，应将下面的通用骨架替换成真实算法：

~~~text
输入图像与目标模型
  ↓
选择层、模块、Head、Token 和 Channel
  ↓
提取中间激活/梯度/权重
  ↓
计算神经元级语义或响应
  ↓
将 Token 对齐回 Patch 空间或内容维度
  ↓
沿 Attention/Residual/MLP 路径传播或聚合
  ↓
生成可视化和定量指标
  ↓
用干预、对照与消融验证解释是否忠实
~~~

每一步都要回答输入张量形状、变换、归一化、跨层聚合方式，以及该处理可能带来的偏差。

## 5. 可解释性方法定位

| 方法 | 回答的问题 | 主要限制 |
| --- | --- | --- |
| Attention Map | 某层/某头的 Token 路由权重如何分布 | 不是完整因果解释 |
| Attention Rollout | 多层 attention 如何组合传播 | 依赖聚合与残差假设 |
| Gradient Saliency | 输出对输入的局部敏感度 | 梯度噪声、饱和与局部性 |
| Integrated Gradients | 相对基线的累积梯度归因 | 依赖基线和积分近似 |
| Grad-CAM | 目标输出对应的空间区域 | 需选层，分辨率受限 |
| Activation Maximization | 什么输入会最大激活某单元 | 可能生成非自然模式 |
| Concept-based 方法 | 表征是否包含指定概念 | 依赖概念样本与线性假设 |
| Mechanistic intervention | 修改单元是否改变行为 | 成本高，但因果证据更强 |

应把 NNS-ViT 放到这张图谱中的准确位置，而不是笼统声称“比 attention map 更好”。

## 6. 如何证明解释有效

### 6.1 Faithfulness

- 删除或抑制高重要性神经元，模型输出是否按预测变化；
- 保留高重要性部分是否比随机部分更能维持预测；
- 解释是否对模型参数随机化敏感；
- 交换样本或标签后，解释是否相应变化。

### 6.2 Localization/Alignment

- 与 segmentation mask、bounding box 或概念标注对齐；
- 使用 Pointing Game、IoU、energy-based pointing 等指标；
- 在完整测试集报告均值和方差，不只展示精选图片。

### 6.3 Mechanistic Consistency

- 跨层跟踪是否符合 Attention/Residual 的真实计算；
- 不同 Head、Token、Channel 的结论是否稳定；
- 移除 attention、value 或 MLP 路径后，传播结论如何变化；
- 高分神经元的激活和模型行为是否存在因果联系。

## 7. 实验梳理模板

### 主实验

- 数据集、类别和数据划分；
- ViT 型号、预训练方式、输入分辨率；
- 对比方法与统一后处理；
- NNS-ViT 输出的定量指标；
- 随机种子、置信区间或统计检验。

### 消融

- 不同层和 Head；
- 是否包含 Value 内容；
- 是否考虑 Residual；
- 不同 Token 聚合、归一化和空间上采样；
- 方法中的每个评分项；
- 不同模型和数据集。

### 定性展示

- 固定选图协议，避免只挑最好看的样例；
- 同图并排展示原图、基线、NNS-ViT 和必要的 ground truth；
- 每张图写明支持的结论和不能支持的结论；
- 保留并分类分析失败图。

## 8. “准确率提升”必须明确口径

它可能表示主模型分类准确率、下游探针准确率、解释定位准确率或干预后的指标。必须补齐基线、任务、数据集、是否额外训练、数值、统计误差和计算成本，不能把不同含义混为一谈。

## 9. 项目讲述模板

> 现有 ViT 解释经常只展示 attention 在空间上关注哪里，但 attention weight 不能完整表示 Value 中传递的内容，也会忽略残差和 MLP。这个项目把 NNS 扩展到 ViT 的 Token × Channel 表征，在……位置定义神经元，通过……算法追踪特征内容沿注意力层传播，再用……指标和……干预验证解释忠实度。相比……基线，在……数据集和模型上……。我负责方法、实现、实验和论文，最关键的难点是……。

省略号必须由论文和实验记录填充。

## 10. 验收标准

- [ ] 能画出 ViT block 并标出 NNS 插入位置和张量形状；
- [ ] 能准确给出 NNS 与 EE 的定义和公式；
- [ ] 能说明为什么 attention weight 不等于解释；
- [ ] 能逐步复述核心算法，而不只描述图片；
- [ ] 能列出数据集、模型、基线、主指标和消融；
- [ ] 能解释“准确率提升”的准确任务口径；
- [ ] 能提供忠实度或干预证据；
- [ ] 能讲清至少一个失败样例和方法局限。
