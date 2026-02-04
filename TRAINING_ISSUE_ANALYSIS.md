# 训练问题诊断报告

## ?? 问题概述

模型训练完成后，推理效果极差，表现为：
1. Token 分割异常（每个词被错误拆分）
2. 逻辑错误（数学计算错误）
3. 重复崩溃（不断重复相同词汇）

**评分：2.6/10** ❌

---

## 🔍 根本原因

### 发现的核心问题

训练代码使用了**错误的输入数据**！

```python
# 训练代码（第158-159行）
inputs = examples["text"]                    # 读取 text 字段
raw_model_inputs = tokenizer(inputs, ...)   # 重新 tokenize
```

### 数据集格式

```json
{
  "text": "▁and ▁perman ently ▁based ...",  // 包含 SentencePiece 内部符号
  "input_ids": [322, 9410, 2705, ...]        // 正确的 token IDs
}
```

### 问题分析

`text` 字段包含的是 **SentencePiece 的内部表示**（带 `▁` 符号），而不是原始文本。

当 tokenizer 重新处理这个 text 时：
- `▁` 被当作普通字符
- 空格被 tokenize 为空格 token (29871)
- 添加了 BOS token (1)
- 导致完全错误的分词

### 验证结果

```python
# 数据集中预存的（正确）
预期: [322, 9410, 2705, 2729, 297, 7513, ...]

# 训练时实际使用的（错误）
实际: [1, 322, 29871, 9410, 875, 368, 29871, 2729, ...]
      ↑ BOS    ↑ 空格      ↑ 错误的分词
```

**完全不匹配！** ❌

---

## ✅ 解决方案

### 修改内容

修改 `my_PoSE/src/train_pose.py` 中的两个函数：

#### 1. `train_preprocess_function_pose`

**修改前：**
```python
inputs = examples["text"]
raw_model_inputs = tokenizer(inputs, ...)
for ids in raw_model_inputs["input_ids"]:
    # 处理...
```

**修改后：**
```python
# 直接使用数据集中预先 tokenize 的 input_ids
if "input_ids" in examples and examples["input_ids"] is not None:
    raw_input_ids = examples["input_ids"]
else:
    # 降级方案：如果没有 input_ids，才使用 text
    inputs = examples["text"]
    raw_model_inputs = tokenizer(inputs, ...)
    raw_input_ids = raw_model_inputs["input_ids"]

for ids in raw_input_ids:
    # 处理...
```

#### 2. `test_preprocess_function`

同样修改为优先使用预存的 `input_ids`。

---

## 📊 预期效果

修改后，训练将使用**正确的 token 序列**：
- ✅ 每条数据：4116 tokens
- ✅ chunk1: 前 4076 tokens
- ✅ chunk2: 最后 20 tokens（固定后缀）
- ✅ 位置编码正确应用

---

## 🚀 下一步操作

### 1. 清理旧的缓存和检查点

```bash
# 清理 HuggingFace datasets 缓存
rm -rf ~/.cache/huggingface/datasets/

# 清理旧的检查点（可选，如果要重新开始）
rm -rf /root/paddlejob/workspace/env_run/ckpts/pose_pi_4k-64k/exp2_mmpe4096/
```

### 2. 重新训练

```bash
cd /root/paddlejob/workspace/env_run/my_PoSE

# 启动训练
nohup bash script/run_train_skipos.sh > logs/training_fixed_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# 监控日志
tail -f logs/training_fixed_*.log
```

### 3. 验证修复

训练完成后，重新测试推理效果，应该看到：
- ✅ 正常的 token 分割（"Paris" 而不是 "Par is"）
- ✅ 正确的逻辑（15+27=42）
- ✅ 流畅的文本生成（无重复崩溃）

---

## 📝 经验教训

1. **数据格式陷阱**：
   - `text` 字段包含 tokenizer 的内部表示时，不能直接重新 tokenize
   - 应优先使用预先 tokenize 的 `input_ids`

2. **验证的重要性**：
   - 训练前应验证数据预处理的正确性
   - 对比预期的 input_ids 和实际使用的 input_ids

3. **Debug 策略**：
   - 当模型输出异常时，首先检查输入数据
   - 逐个 token 解码可以快速发现问题

---

## 🎯 总结

**问题根源**：训练数据处理错误  
**解决方案**：直接使用预存的 `input_ids`  
**修改文件**：`my_PoSE/src/train_pose.py`  
**状态**：✅ 已修复，可以重新训练