# 中文手写签名识别

输入一张横排手写中文签名图像，输出从左到右的汉字序列。CNN + Transformer 对卷积生成的列特征建模，ViT 对二维图像块做全局自注意力。两个模型系列均通过 CTC 输出可变长度的文本。仓库附带七套短串识别权重和一套单字复核权重。

## 运行演示

推荐使用 Python 3.11。桌面窗口支持上传图片或直接手写，并可从右上角选择模型。签名范围以 `experiments/expanded_dataset.json` 的 `alphabet` 为准，模型面向 2–4 字的横排签名。

```powershell
python -m pip install -r requirements.txt
python demo.py
python demo.py "path/to/signature.jpg"
python demo.py "path/to/signature.jpg" --model vit
python demo.py "path/to/signature.jpg" --model vit-dense --decoder beam
python demo.py "path/to/signature.jpg" --model glyph-transformer --decoder glyph
```

`--gui` 可带图启动窗口。界面可选择前缀束搜索或逐帧贪心解码。`render_demo.py` 可将实际推理导出为 20 秒 MP4。`--compare vit-dense` 在结果帧显示重叠图像块 ViT 的真实输出，`--expected` 仅用于显示人工标注。

```powershell
python render_demo.py "path/to/signature.jpg" demo.mp4 --compare vit-dense --expected "实际签名文字"
```

## 数据与复现

使用 [CASIA-HWDB1.1](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) 的离线手写汉字。按原始 GNT 文件的书写者划分。每个集合独立合成 2–4 字短串，记录字符中心列，并在合成中模拟字符高低、间距和旋转。数据仅按 CASIA 的[学术使用条件](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)获取。

以下命令依次复现原始数据规模与扩充规模。先完成原规模数据的生成，再将额外书写者加入训练目录。下载脚本按 ZIP 字节范围读取选中的 GNT 并检查 CRC。Windows 下训练使用 CUDA 时，按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/)选择与本机驱动兼容的包。

```powershell
python fetch_casia.py
python data.py
python train.py --epochs 13
python train.py --epochs 13 --variant local

python fetch_casia.py --extra-train-writers 24
python data.py --out data/expanded --train 64000
python train.py --data data/expanded --out runs/expanded-transformer --epochs 20
python train.py --data data/expanded --out runs/expanded-local --epochs 20 --variant local
python train.py --data data/expanded --out runs/expanded-vit --epochs 20 --variant vit
```

`local` 用逐位置的残差 MLP 替换 CNN + Transformer 的自注意力编码器。`vit` 将输入切分为 110 个互不重叠的 8×8 图像块，以三层自注意力编码，再沿竖向汇聚为 22 个 CTC 时间步。扩充实验使用相同的数据和训练轮数。检查点依据验证集 CER 选取，同分时取整串准确率更高者。`experiments/` 提供实际运行的划分、训练历史与评估摘要。

测试集由 8 位独立书写者的字形组成，共 3,000 条 2–4 字短串。下表为初版贪心解码结果。

| 模型 | 字符错误率（CER） | 整串准确率 |
| --- | ---: | ---: |
| CNN + Transformer | 19.81% | 58.70% |
| ViT | 32.93% | 39.40% |
| CNN–MLP | 37.58% | 30.37% |

## 错例改进实验

`vit-dense` 保留 8×8 图像块，以横向步幅 4 生成 44 个 CTC 时间步。`transformer-robust` 用验证集挖掘容易混淆的汉字，提高训练中紧字距、重复字和易混字的比例。训练规模和验证、测试数据保持一致。

```powershell
python prepare_robust.py
python train.py --data data/robust --out runs/transformer-robust --epochs 20 --variant transformer-robust
python train.py --data data/expanded --out runs/vit-dense --epochs 20 --variant vit-dense
python evaluate_dual.py runs/expanded-transformer/best.pt --out runs/upgrade-eval/cnn.json
python evaluate_dual.py runs/transformer-robust/best.pt --out runs/upgrade-eval/robust.json
python evaluate_dual.py runs/expanded-vit/best.pt --out runs/upgrade-eval/vit.json
python evaluate_dual.py runs/vit-dense/best.pt --out runs/upgrade-eval/dense.json
```

束搜索宽度为 8，无需姓名词典。该轮实验中，CNN + Transformer 的 CER 从 19.81% 降为 19.20%。相同束搜索条件下，横向步幅 4 的 ViT 达到 24.07%，原 ViT 为 31.83%。困难样本版紧字距 CER 为 25.29%，整体 CER 为 20.08%。`experiments/improvements.json` 提供各组准确率与分组指标。

### 字形预训练与局部复核

进一步从 CASIA 第二个训练归档补入 56 位书写者，训练集仍为 64,000 条短串。固定原验证和测试文件。新增残差笔画编码器，在孤立字上预训练后迁移到短串模型，并在两个相邻同字的中心之间监督一个 CTC 空白位置。

`glyph` 解码先用 CTC 束搜索得到短串，再对候选字强制对齐，从局部笔迹中裁取字图并用单字分类器复核。复核保留候选短串的长度。初版字形预训练模型在同一 3,000 条合成短串上的 CER 为 **12.27%**，整串准确率为 **73.53%**。

```powershell
python fetch_casia.py --part2-writers 56 --jobs 16
python prepare_glyphs.py
python pretrain_glyphs.py --epochs 14
python train.py --data data/glyph --out runs/transformer-writers --epochs 20 --variant transformer
python train.py --data data/glyph --out runs/glyph-transformer --variant glyph-transformer --init runs/glyph-pretrain/glyph_init.pt --boundary-weight .15 --epochs 24
python evaluate_dual.py runs/transformer-writers/best.pt --data data/glyph --out runs/upgrade-eval/writers.json
python evaluate_dual.py runs/glyph-transformer/best.pt --data data/glyph --glyph-init runs/glyph-pretrain/glyph_init.pt --out runs/upgrade-eval/glyph.json
```

新增书写者划分和同口径的对照指标见 `experiments/glyph_dataset.json` 与 `experiments/glyph_revision.json`。

### 姓名模式

识别明确为中文姓名的图片时，在支持字形复核的模型上选择「姓名模式 · 姓氏先验」。CLI 也可指定 `--decoder surname`。该模式在 CTC 候选和单字复核两个阶段有限度地提高匹配单姓、复姓的候选分数。姓名表由项目词表、教育部公开语料姓氏统计和公安部《二〇二一年全国姓名报告》的复姓资料合并，当前模型字表内覆盖 122 个单姓、21 个复姓。模式在本地运行，字表内的表外姓氏仍可输出。

```powershell
python demo.py "path/to/signature.jpg" --decoder surname
python evaluate_surnames.py --out runs/surname-eval/metrics.json
```

冻结权重，以另行合成的姓名验证集选取先验强度，再独立测试。原测试中的 922 条姓氏候选样本，姓氏位置错误从 77 条减至 62 条。1,000 条带明确姓氏标注的合成姓名中，姓氏位置错误从 105 条减至 84 条。对原始随机短串全量启用时，字符错误率从 12.29% 升至 12.50%。通用输入默认使用字形复核，姓名模式由操作者选择。完整指标见 `experiments/surname_prior.json`。

### 多尺度视觉编码与重注入

三层 CNN 的浅、中、深特征在同一横列对齐。视觉重注入模型将编码前笔画 token 按门控残差加入 Transformer 后两层。部署默认用原图及上下各平移 1 像素的视图，逐列平均对数概率。现有 3,000 条合成测试短串上，默认组合的 CER 为 **10.40%**，整串准确率为 **76.87%**。界面可关闭三视图，或切换到专门面向人工模糊和低对比输入的弱笔迹增强模型。姓氏先验可与这些模型组合。

```powershell
python demo.py "path/to/signature.jpg" --model visual-reinject --views vertical
python demo.py "path/to/signature.jpg" --model visual-augmented --views single
```

从前一节得到的 `data/glyph` 与 `weights/glyph-transformer.pt` 出发复现消融。各试验使用同一批重组训练样本和原验证、测试集。

```powershell
python prepare_visual_data.py
$common = @('--data', 'data/visual', '--init', 'weights/glyph-transformer.pt', '--epochs', '6', '--batch', '256', '--lr', '.0004', '--boundary-weight', '.15', '--order-seed', '142')
python train.py @common --variant glyph-transformer --out runs/visual-control
python train.py @common --variant visual-pyramid --out runs/visual-pyramid
python train.py @common --variant visual-reinject --out runs/visual-reinject
python train.py @common --variant visual-supervised --out runs/visual-supervised --visual-center-weight .25
python train.py @common --variant visual-augmented --out runs/visual-augmented --visual-center-weight .25 --weak-ink-probability .35
python evaluate_dual.py runs/visual-reinject/best.pt --data data/visual --glyph-init weights/glyph-init.pt --views vertical --out runs/visual-eval/visual-reinject-vertical.json
python diagnose_visual.py runs/visual-supervised/best.pt runs/visual-augmented/best.pt --split test --out runs/visual-eval/stress-test.json
```

`experiments/visual_encoder.json` 汇总正常图像、人工退化图像、冻结分支干预和多视图复测，默认配置依据验证 CER 选出。

默认视觉模型沿用姓名模式的 2.0 先验强度。在相同的 922 条候选姓氏短串上，错误数从通用解码的 74 条降至 50 条。可用下列命令复现。

```powershell
python evaluate_surnames.py --checkpoint weights/visual-reinject.pt --data data/visual --views vertical --strength 2.0 --out runs/visual-eval/surname.json
```

## 参考

- C.-L. Liu et al. [CASIA Online and Offline Chinese Handwriting Databases](https://nlpr.ia.ac.cn/databases/download/ICDAR2011-CASIA%20databases.pdf), ICDAR 2011.
- A. Vaswani et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762), NeurIPS 2017.
- A. Graves et al. [Connectionist Temporal Classification](https://www.cs.toronto.edu/~graves/icml_2006.pdf), ICML 2006.
- A. Dosovitskiy et al. [An Image Is Worth 16x16 Words](https://arxiv.org/abs/2010.11929), ICLR 2021.
- R. Baena, S. Kalleli, M. Aubry. [General Detection-based Text Line Recognition](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4acb23d5d9b4bea566799afac0ee3125-Abstract-Conference.html), NeurIPS 2024.
- M.-M. Yu et al. [An Approach for Handwritten Chinese Text Recognition Unifying Character Segmentation and Recognition](https://doi.org/10.1016/j.patcog.2024.110373), Pattern Recognition 2024.
- 教育部 [2011 年中国语言生活状况报告](https://www.moe.gov.cn/jyb_xwfb/xw_fbh/moe_2606/s6193/s6492/s6494/201201/t20120109_136627.html) 的语料单姓统计。
- 公安部户政管理研究中心 [二〇二一年全国姓名报告](https://gat.hunan.gov.cn/gat/jwgk/jwzx/gabyw/202201/t20220126_22471460.html) 的常见复姓资料。
- Y. Du et al. [SVTR: Scene Text Recognition with a Single Visual Model](https://ijcai.org/proceedings/2022/124), IJCAI 2022.
- B. E. Harrath et al. [Adaptive Multi-Scale Feature Fusion for Paragraph-Level Handwritten Text Recognition](https://openaccess.thecvf.com/content/WACV2026W/VisionDocs/papers/edine_Adaptive_Multi-Scale_Feature_Fusion_for_Paragraph-Level_Handwritten_Text_Recognition_via_WACVW_2026_paper.pdf), WACV Workshops 2026.

项目的 GNT 读取、数据合成、模型组合、训练流程、评估与交互界面为课程实现，网络算子与 CTC 损失采用 PyTorch。合成短串测试集用于衡量跨书写者的代理任务表现，任意实拍签名的识别准确率仍需使用独立的实拍签名集评估。
