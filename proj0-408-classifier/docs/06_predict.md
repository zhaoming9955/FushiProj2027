# 06 · `predict.py` 精读：加载权重、终端预测与语序对比实验

对应代码：[src/predict.py](../src/predict.py)

## 一、文件功能概述
训练完成后，我们已经保存了最佳权重 `best_model.pth` 和对应词表 `vocab.json`。`predict.py` 把训练成果变成一个可随时运行的终端分类小工具：加载一次模型后，可以连续输入自己复习时遇到的 408 题干或概念（例如「页表淘汰算法LRU」），即时查看四科预测概率。

文件还内置了 `--demo-order` 语序对比演示：用同一组字符重排成两句话，直观展示 `mean` 和 `flatten` 对语序的不同反应。

---

## 二、各部件及其功能

### 1. `preprocess_text()`：复用训练编码并补齐批次维
调用 `dataset.py` 中的 `encode_text()`，保证生僻字处理（`<UNK>`）、截断与补齐（`<PAD>`）与训练阶段**完全一致**。随后用 `unsqueeze(0)` 把单条文本从 `(T,)` 变成 `(1, T)`，满足模型对二维批次输入 `(B, T)` 的要求。

### 2. `load_model()`：恢复模型与词表
读取 `best_model.pth` 和 `vocab.json`，校验词表映射一致（防止混用不同实验的权重和词表），按保存的 `config` 调用 `build_model()` 重建结构、载入权重，并执行 `model.eval()` 关闭 `Dropout`。

### 3. `predict_probabilities()`：前向计算并转概率
在 `@torch.no_grad()` 下计算 `logits = model(x)`，经 `torch.softmax(logits, dim=1)` 将四个原始分数转为总和为 `1` 的概率，再用 `squeeze(0)` 去掉长度为 `1` 的批次维，返回形状为 `(4,)` 的概率张量。

### 4. `show_order_demo()`：语序对比实验
分别用 `mean` 和 `flatten` 模型预测「路由表按最长前缀匹配」与「按最长前缀匹配路由表」，比较两句话在四个科目上的概率并打印最大绝对差值（单位：百分点）。

### 5. `main()`：命令行入口
解析 `--mode`、`--checkpoint-dir`、`--text`、`--demo-order` 参数，决定使用哪种方式接收输入：
* `python -m src.predict`：进入循环交互模式，输入 `q`/`quit`/`exit` 退出；
* `python -m src.predict --text "滑动窗口协议"`：单次快速预测；
* `python -m src.predict --demo-order`：运行语序敏感度对照。
