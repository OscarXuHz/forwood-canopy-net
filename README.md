# Canopy Net for FOR-wood v2

Our entry for the FOR-wood whorl detection and stem estimation challenge. The current version is **Canopy Fusion W30**. See [w30/README.md](w30/README.md) for the source, the method and reproduction instructions.

Earlier versions stay in place for reference: v1 in the repository root, then [v2](v2), [v3](v3), [v4](v4), [Canopy Fusion C6](c6) and [Canopy Fusion W29](w29). The text below describes v1.

---

# FOR-wood v2 单树几何基线

输入采用 Lundberg, P., Puliti, S., Pyörälä, J., de Paula Pires, R., Mukhopadhyay, R., Persson, H. J., Olofsson, K., Ideström, P., Cattaneo, N., Fischer, C. & Astrup, R. (2026). [FOR-wood, v2](https://doi.org/10.5281/zenodo.24083541). Zenodo. Zenodo 标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，包内 LICENSE.md、赛事 Terms 和 Dataset 标注 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)，数据按后者从严处理。代码许可另行决定。代码读取原始压缩包并生成几何特征及预测，不分发原始数据。竞赛信息见 [SingleTree](https://singletree.eu/launching-the-singletree-benchmark-challenge-advancing-forest-sensing-and-algorithms/) 和 [Codabench 18295](https://www.codabench.org/competitions/18295/)。

## 复现

使用 Linux x86_64、Python 3.12.3 和 requirements.txt 指定的版本。保持 Python 断言开启，输出目录必须尚不存在。

```sh
python -B reproduce.py ST_WhorlDetection_StemEstimation_v2.zip fresh-run
```

程序先检查 v2 原包、依赖和评分器，再逐树计算特征，输出 canopy_net.zip、独立清单和源码快照。重新指定新目录可校验 ZIP 哈希。只公开源码文件，排除数据、输出和缓存。

## 方法与验证

使用种子 2026。对单树作水平圆拟合和倾斜圆柱跟踪，以周向覆盖和树皮内侧杂点估计置信度。芬兰和瑞典使用局部圆柱及锥度特征。挪威再融合独立的截面跟踪结果。芬兰和挪威的直径残差用高斯径向基函数与线性特征联合拟合，瑞典用岭回归。预测按高度平滑并施加单调约束。干径评测在真值有效范围内插值到 0.6、1.3、2、3 米与后续整数米，跳过空白训练直径，未覆盖预测计零。

轮枝使用 Gemini Neon 编写的 wood3 一维卷积网络，输入为树干外五个环带的垂直密度。CPU 单线程，最多 14 轮，批大小 10，训练树内部验证选择轮次与解码阈值。瑞典补入受几何峰支持的候选。挪威点云稀疏，改用 1.4 米开始、每 0.1 米一个位置的等距基线。轮枝匹配容差为正负 5 厘米，采用最大一对一匹配，忽略超过最高真值 5 厘米以上的预测。官方等距基准参数未知。

干径按来源将树号排序后轮流分五折。每次只用同来源其他折训练，另单独报告完全留出每个来源时的跨域结果。测试集只用于最终推理。模型设计与参数选择参考过开发折结果。仅使用官方 v2 训练集，无外部数据与预训练权重。OpenAI Codex 编写并运行此实现。Gemini Neon 编写 whorl_net 模块并提供独立评测。Codex 负责跨来源验证、分来源解码及整合。请使用对应 CPU 版 PyTorch。轮枝验证独立运行，提交命令仅训练最终模型。
