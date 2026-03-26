# Word2Vec Project （吴睿奇、廖佳鑫）

## 1. 项目简介

本项目实现了一个基于 **Word2Vec** 的词向量训练流程，核心采用 **Skip-gram** 模型，并结合 **Huffman Tree / Hierarchical Softmax** 对训练过程进行优化。

项目包括数据预处理、句子构建、词表构建、Huffman 编码构建、模型训练，以及词向量可视化分析。通过该项目，可以更清晰地理解 Word2Vec 的训练原理，以及 Skip-gram 和 Hierarchical Softmax 在实际任务中的应用方式。

---

## 2. 项目结构

```bash
word2vec-project/
├── README.md
├── requirements.txt
├── data/
│   └── train-00000-of-00001.parquet
├── models/
│   ├── huffman_data.pkl
│   ├── sentences.pkl
│   ├── vocab_data.pkl
│   └── word2vec_hs_full.pkl
├── figures/
│   └── output.png
└── src/
    └── work1_word2vec.ipynb
```

---

## 3. 数据来源

本项目使用的数据来自 Hugging Face 上的 **Salesforce/wikitext** 数据集，具体使用的是 **`wikitext-2-raw-v1`** 配置下的训练数据。

WikiText 是一个经典的英文语言建模数据集。`wikitext-2-raw-v1` 的数据字段主要为 `text`，并包含 `train`、`validation`、`test` 三个划分。与非 raw 版本相比，raw 版本保留了更原始的 token、大小写、标点和数字信息，更适合自行进行文本清洗、切句和词表构建。在本项目中，只使用了 `train` 数据，没有使用 `validation` 和 `test` 数据。

本项目实际使用的是 `wikitext-2-raw-v1` 文件夹中的训练文件：

```bash
data/train-00000-of-00001.parquet
```

选择该数据集的原因主要有以下几点：

- WikiText 是 NLP 中常用的英文文本数据集，适合开展词向量训练实验；
- `wikitext-2-raw-v1` 保留了较原始的文本内容，便于手动完成清洗和预处理；
- 数据规模适中，适合作为 Skip-gram 与 Hierarchical Softmax 的实验项目。

---

## 4. 数据预处理

为了将原始文本转换为适合 Word2Vec 训练的语料，本项目对 `wikitext-2-raw-v1` 的训练数据进行了多步预处理，主要流程如下。

### 4.1 读取原始数据

首先使用 `pandas.read_parquet()` 读取训练文件，并提取其中的 `text` 字段作为后续处理对象。由于本项目只使用训练集进行词向量训练，因此实际读取的是：

```python
import pandas as pd

train_path = "data/train-00000-of-00001.parquet"
df = pd.read_parquet(train_path)
```

### 4.2 删除空行和无效行

原始数据中包含空字符串或仅由空格构成的文本，因此首先删除空行。  
此外，还删除了以 `=` 开头的行，例如 `= Plot =`、`== Development ==` 这类 Wikipedia 风格的章节标题，以减少结构性标记对训练的干扰。

### 4.3 替换特殊符号

在原始语料中存在类似 `@-@` 的特殊写法，因此在预处理阶段将其替换为普通连字符 `-`，以减少无意义符号带来的噪声。

### 4.4 去除包含非 ASCII token 的文本

为了尽量保留英文语料的纯净性，本项目进一步检测每条文本中是否包含非 ASCII token，并删除这部分样本。这样可以减少日文字符、特殊字符以及其他非英文内容对词表构建和词向量训练的影响。

### 4.5 文本标准化与切句

在句子级处理中，对文本进行了如下标准化操作：

1. 将文本统一转换为小写；
2. 压缩多余空白字符；
3. 按句号、问号、感叹号进行切句；
4. 句子内部仅保留英文字母 `a-z`、撇号 `'` 和空格；
5. 再次清理多余空格；
6. 对句子进行分词；
7. 去除 token 首尾的无意义符号，并过滤空 token；
8. 仅保留长度不少于 2 的句子。

经过这些步骤后，原始文本被整理为适合 Word2Vec 训练的句子列表，每个句子都由英文 token 序列组成。

### 4.6 构建训练语料

清洗完成后，将所有文本展开为句子级 token 列表，并保存为：

```bash
models/sentences.pkl
```

该文件保存的是清洗后的训练语料，后续训练时无需再次从原始 `.parquet` 文件重复处理。

### 4.7 统计词频并构建词表

在句子级语料基础上，使用 `Counter` 统计所有词的出现频率，并设置最小词频阈值：

```python
min_count = 3
```

过滤低频词后，再按词频从高到低排序，构建以下数据结构：

- `word2id`：词到索引的映射
- `id2word`：索引到词的映射
- `word_freq`：词频字典
- `sentences_ids`：将句子中的词替换为对应 id 后得到的训练序列

这些词表相关信息统一保存为：

```bash
models/vocab_data.pkl
```

### 4.8 为 Hierarchical Softmax 做准备

由于本项目采用 **Skip-gram + Hierarchical Softmax**，因此在词表构建完成后，还需要基于词频信息进一步构建 Huffman Tree，并为每个词生成对应的 Huffman 编码和路径信息。相关结果最终保存为：

```bash
models/huffman_data.pkl
```

这些数据将在训练过程中替代普通 softmax 的全词表归一化计算，从而降低大词表场景下的训练复杂度。

---

## 5. 模型说明

### 5.1 Skip-gram

本项目使用 **Skip-gram** 作为 Word2Vec 的核心训练模型。

Skip-gram 的目标是：

> 给定中心词，预测其上下文词。

相比于 CBOW，Skip-gram 更适合学习低频词以及更细致的语义表示，因此本项目采用该方法作为主要训练框架。

### 5.2 Hierarchical Softmax 与 Huffman Tree

传统 softmax 在词表较大时计算代价较高，因此本项目没有直接使用普通 softmax，而是采用 **Hierarchical Softmax** 来优化训练过程。

具体来说：

- 根据词频构建 **Huffman Tree**；
- 每个词对应树上的一条唯一路径；
- 训练时不再对整个词表做完整 softmax，而是沿着目标词对应的 Huffman 路径进行二分类更新。

这样能够有效降低大词表场景下的计算复杂度，提高训练效率。

---

## 6. `models/` 文件说明

`models/` 文件夹保存了预处理和训练阶段产生的关键中间结果以及最终模型。

### `sentences.pkl`

保存清洗后的句子级语料。  
每个句子已经完成文本清洗、切句和分词，可以直接作为 Word2Vec 的训练输入。

### `vocab_data.pkl`

保存词表及其相关数据结构，通常包括：

- 词频统计结果
- 过滤后的词表
- `word2id`
- `id2word`
- `word_freq`
- `sentences_ids`
- `min_count`

该文件是后续 Skip-gram 训练的重要输入之一。

### `huffman_data.pkl`

保存 Huffman Tree 和 Hierarchical Softmax 所需的数据结构，通常包括：

- Huffman 树节点信息
- 每个词对应的 Huffman 编码
- 每个词从根节点到叶节点的路径信息

该文件用于在训练过程中高效计算损失并更新参数，是本项目实现 Hierarchical Softmax 的关键部分。

### `word2vec_hs_full.pkl`

保存训练完成后的 Word2Vec 模型结果。  
其中包含训练得到的词向量参数，可用于相似词分析、向量检索和可视化展示。

---

## 7. 结果展示

下面展示了部分词向量经过 PCA 降维后的二维可视化结果：

![Word Vector Visualization](figures/output.png)

从图中可以观察到，一些语义相关的词在向量空间中表现出一定的聚集趋势，这说明训练得到的词向量在一定程度上学习到了词语之间的语义关系。

---

## 8. 运行环境与方式

项目依赖写在：

```bash
requirements.txt
```

安装依赖：

```bash
pip install -r requirements.txt
```

项目代码主要保存在：

```bash
src/work1_word2vec.ipynb
```

你可以使用 Jupyter Notebook 或 VSCode 打开该文件，并按顺序运行各个单元，完成以下流程：

- 读取数据
- 数据清洗
- 构建句子级语料
- 构建词表
- 构建 Huffman Tree
- 训练 Skip-gram + Hierarchical Softmax 模型
- 进行词向量可视化

---

## 9. 项目总结

本项目从原始文本数据出发，完整实现了一个基于 **Skip-gram + Hierarchical Softmax** 的 Word2Vec 训练流程。通过数据预处理、句子构建、词表设计、Huffman 编码构建以及词向量可视化，展示了词向量学习的完整过程，并验证了模型在语义表示上的有效性。

该项目不仅实现了 Word2Vec 的核心思想，也帮助加深了对文本预处理、词表构建、损失优化和词向量分析过程的理解。