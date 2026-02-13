# Llama3 快速启动指南

## ✅ 代码已完全准备好训练 Llama3 8B

### 关键修复已完成

1. ✅ Config 加载使用自定义 LlamaConfig（支持 rope_theta）
2. ✅ Tokenizer 使用 AutoTokenizer（兼容 Llama3）
3. ✅ 自动检测 Llama2 vs Llama3
4. ✅ 支持三种训练方法（pose/randomized/pi）
5. ✅ 直接使用 input_ids（不需要 text 字段）

---

## 快速开始

### 1. 准备数据（JSONL 格式）

```json
{"input_ids": [128000, 9906, 1917, ...]}
{"input_ids": [128000, 2028, 1243, ...]}
```

**重要**: 
- 必须包含 `input_ids` 字段
- input_ids 必须是列表类型
- 使用 Llama3 tokenizer 预处理

### 2. 基础训练命令

```bash
cd /root/paddlejob/workspace/env_run/my_PoSE/src

python train_pose.py \
  --model_name_or_path /path/to/llama3-8b \
  --train_data_path /path/to/train.jsonl \
  --valid_data_path /path/to/valid.jsonl \
  --test_data_path /path/to/test.jsonl \
  --output_dir ./output_llama3 \
  --num_train_epochs 3 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-5 \
  --model_max_position_embeddings 8192 \
  --scaled_max_position_embeddings 32768 \
  --training_method pose \
  --save_strategy steps \
  --save_steps 500 \
  --logging_steps 10 \
  --bf16 True
```

### 3. 使用 RoPE Scaling

```bash
python train_pose.py \
  --model_name_or_path /path/to/llama3-8b \
  --train_data_path /path/to/train.jsonl \
  --valid_data_path /path/to/valid.jsonl \
  --test_data_path /path/to/test.jsonl \
  --output_dir ./output_llama3_rope \
  --model_max_position_embeddings 8192 \
  --rope_scaling_type linear \
  --rope_scaling_factor 4.0 \
  --training_method pose \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-5 \
  --num_train_epochs 3
```

---

## 参数说明

### 必需参数

| 参数 | 说明 | Llama3 推荐值 |
|------|------|---------------|
| `--model_name_or_path` | 模型路径 | `/path/to/llama3-8b` |
| `--train_data_path` | 训练数据 | `train.jsonl` |
| `--valid_data_path` | 验证数据 | `valid.jsonl` |
| `--test_data_path` | 测试数据 | `test.jsonl` |
| `--output_dir` | 输出目录 | `./output` |

### 位置编码参数

| 参数 | 说明 | Llama3 默认值 |
|------|------|---------------|
| `--model_max_position_embeddings` | 模型原始最大位置 | `8192` |
| `--scaled_max_position_embeddings` | PoSE 扩展位置 | `32768` (4x) |
| `--inference_length` | 推理最大长度 | `8192` |

### 训练方法

| 参数值 | 说明 |
|--------|------|
| `pose` | PoSE 训练（推荐） |
| `randomized` | 随机位置训练 |
| `pi` | 位置插值训练 |

### RoPE Scaling

| 参数 | 说明 | 可选值 |
|------|------|--------|
| `--rope_scaling_type` | RoPE scaling 类型 | `linear`, `dynamic`, `vanilla_ntk`, `yarn` |
| `--rope_scaling_factor` | Scaling 因子 | `1.0` - `8.0` |

---

## 配置检查

### 检查 Llama3 config.json

确保模型的 `config.json` 包含：

```json
{
  "architectures": ["LlamaForCausalLM"],
  "vocab_size": 128256,
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "max_position_embeddings": 8192,
  "rope_theta": 500000.0,
  "rms_norm_eps": 1e-05
}
```

**关键检查项**:
- ✅ `vocab_size: 128256` (不是 32000)
- ✅ `rope_theta: 500000.0` (不是 10000)
- ✅ `num_key_value_heads: 8` (GQA)

### 如果 config.json 缺少 rope_theta

手动添加或在代码中设置：

```python
# 选项 1: 修改 config.json
{
  ...
  "rope_theta": 500000.0,
  ...
}

# 选项 2: 训练脚本中自动设置（代码已包含）
config = LlamaConfig.from_pretrained(model_path)
if not hasattr(config, 'rope_theta') and config.vocab_size > 100000:
    config.rope_theta = 500000.0
```

---

## 数据准备脚本示例

```python
from transformers import AutoTokenizer
import json

tokenizer = AutoTokenizer.from_pretrained("/path/to/llama3-8b")

texts = [
    "Your training text 1...",
    "Your training text 2...",
]

with open("train.jsonl", "w") as f:
    for text in texts:
        input_ids = tokenizer.encode(text, add_special_tokens=True)
        data = {"input_ids": input_ids}
        f.write(json.dumps(data) + "\n")

print("✅ Data prepared successfully!")
```

---

## 内存优化

### 对于 GPU 内存不足

```bash
python train_pose.py \
  --model_name_or_path /path/to/llama3-8b \
  --train_data_path train.jsonl \
  --valid_data_path valid.jsonl \
  --test_data_path test.jsonl \
  --output_dir output \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --gradient_checkpointing True \
  --model_max_position_embeddings 8192 \
  --scaled_max_position_embeddings 16384 \
  --training_method pose \
  --fp16 True \
  --optim adamw_torch
```

### 使用 DeepSpeed ZeRO

```bash
deepspeed --num_gpus=4 train_pose.py \
  --deepspeed ds_config.json \
  --model_name_or_path /path/to/llama3-8b \
  --train_data_path train.jsonl \
  --valid_data_path valid.jsonl \
  --test_data_path test.jsonl \
  --output_dir output \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --model_max_position_embeddings 8192 \
  --scaled_max_position_embeddings 32768 \
  --training_method pose
```

---

## 常见问题

### Q: 训练时出现 "rope_theta not found"
**A**: 确保使用的是自定义的 LlamaConfig（代码已修复）

### Q: Tokenizer vocab_size 不匹配
**A**: 确保使用 Llama3 的 tokenizer，vocab_size 应该是 128256

### Q: OOM (Out of Memory)
**A**: 
- 减小 `per_device_train_batch_size`
- 增大 `gradient_accumulation_steps`
- 启用 `gradient_checkpointing`
- 使用 DeepSpeed

### Q: 位置编码错误
**A**: 检查 `config.json` 中 `rope_theta` 是否为 500000.0

---

## 验证训练

### 快速测试（10 steps）

```bash
python train_pose.py \
  --model_name_or_path /path/to/llama3-8b \
  --train_data_path train.jsonl \
  --valid_data_path valid.jsonl \
  --test_data_path test.jsonl \
  --output_dir test_output \
  --max_steps 10 \
  --per_device_train_batch_size 1 \
  --model_max_position_embeddings 8192 \
  --scaled_max_position_embeddings 16384 \
  --training_method pose \
  --logging_steps 1
```

检查输出是否包含：
- ✅ "Loading LlamaConfig with rope_theta"
- ✅ "Using pose preprocessing"
- ✅ 无 tokenizer 错误
- ✅ Loss 正常下降

---

## 更多信息

- 详细文档: `LLAMA3_TRAINING_GUIDE.md`
- 代码检查报告: `CODE_REVIEW_FIXES.md`
- 原始 PoSE 论文: https://arxiv.org/abs/2309.10400

---

## 版本兼容性

| 组件 | 最低版本 |
|------|----------|
| transformers | >= 4.31.0 |
| torch | >= 2.0.0 |
| Python | >= 3.8 |

---

**准备就绪！开始训练你的 Llama3 模型吧！🚀**