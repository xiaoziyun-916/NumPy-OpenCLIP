# NumPy OpenCLIP | 图文双向检索

使用课程提供的 ViT-B-32 微调权重，在 CPU 上用基础 NumPy 实现图像和文本 Transformer 推理。输入英文描述可返回最匹配的图片路径，输入本地图片可返回图库中已有的图注和标题。程序不生成新图注，也不训练权重。

## 快速运行

使用 Python 3.11，在仓库根目录运行。先从课程 Python_Final_Project.zip 中解压 openclip.npz 放到 clip.py 旁。权重和完整 data.csv 未纳入 Git，默认检索无需完整 CSV。保留 demo_data 的目录结构。

~~~powershell
python -m pip install -r requirements.txt
python test.py --check
python test.py --text "birds flying over a field" --output results
python test.py --image (Get-ChildItem demo_data/images/*.jpg | Select-Object -First 1).FullName
python test.py
~~~

交互模式输入 q 退出。路径包含空格时，在命令行用双引号包住路径。预处理和 test.py 沿用课程原版。课程包缺少教师全库特征及外部数据目录，请使用默认十对样本。

## 实现索引

| 文件 | 内容 |
| --- | --- |
| preprocess_image.py / preprocess_text.py | 中心裁剪、标准化、BPE 和定长序列 |
| image_encoder.py | 01–06 分块、分头、稳定注意力、双残差、视觉嵌入及 CLS 池化 |
| text_encoder.py | 07 因果注意力、首个 EOT 池化及投影 |
| clip.py | 08–09 余弦矩阵、双向交叉熵 |
| test.py | 教师参考值检查及交互入口 |
| evaluate.py | 附加实验，独立于评分入口 |

## 复现实验

运行 python evaluate.py 可重新计算 scores.csv（行是图，列是文本，顺序见 demo_data/cases.json）。check.txt 和 metrics.txt 为本机输出。NumPy 2.4.6、Pillow 12.3.0，浮点末位可能随平台变化。

| 文本输入 | 图搜文 R@1 | 文搜图 R@1 | 双向损失 |
| --- | --- | --- | --- |
| 图注和标题 | 10/10 | 10/10 | 0.00001292 |
| 仅图注 | 10/10 | 10/10 | 0.00000978 |
| 仅标题 | 8/10 | 6/10 | 1.22965 |

R@1 统计正确配对排在第一位的查询数。十对数据为课程预选样例，不能代表完整数据集。额外验证包括 EOT 后缀扰动和配对循环错位。课程样例、图片来源和参考值见 demo_data。请按课程授权范围使用。
