# Llama3 8B 训练指南

本指南说明如何使用修改后的 my_PoSE 代码训练 Llama3 8B 模型。

## 主要修改

代码已更新以支持 Llama2 和 Llama3：

### 1. 配置文件更新 (`src/my_configuration_llama.py`)
- 添加了 `rope_theta` 参数支持
- 默认值为 10000.0 (Llama2)
- Llama3 使用 500000.0

### 2. 模型文件更新 (`src/my_modeling_llama.py`)
- RoPE (Rotary Position Embedding) 初始化函数已更新
- 自动从配置中读取 `rope_theta` 参数
- 支持所有 RoPE scaling 策略（linear, dynamic, vanilla_ntk, yarn）

### 3. 训练脚本更新 (`src/train_pose.py`)
- Tokenizer 从 `LlamaTokenizer` 改为 `AutoTokenizer`
- 自动检测 Llama2 vs Llama3 (通过 vocab_size)
- Llama2: vocab_size = 32000
- Llama3: vocab_size = 128256

## 使用方法

### Llama3 8B 训练

1. **准备模型**
   ```bash
   # 下载 Llama3 8B 模型
   # 确保模型目录包含 config.json，其中应该有：
   # - vocab_size: 128256
   # - rope_theta: 500000.0
   ```

2. **准备数据**
   数据集应该包含 `input_ids` 字段（已修改为直接使用 input_ids）：
   ```json
   {
     "input_ids": [1, 2, 3, ...],
     "labels": [1, 2, 3, ...]
   }
   ```

3. **训练命令示例**
   ```bash
   cd /root/paddlejob/workspace/env_run/my_PoSE/src
   
   python train_pose.py \
     --model_name_or_path /path/to/llama3-8b \
     --train_data_path /path/to/train.jsonl \
     --valid_data_path /path/to/valid.jsonl \
     --test_data_path /path/to/test.jsonl \
     --output_dir /path/to/output \
     --num_train_epochs 3 \
     --per_device_train_batch_size 4 \
     --per_device_eval_batch_size 4 \
     --gradient_accumulation_steps 8 \
     --evaluation_strategy "steps" \
     --eval_steps 100 \
     --save_strategy "steps" \
     --save_steps 100 \
     --learning_rate 2e-5 \
     --weight_decay 0.01 \
     --warmup_ratio 0.03 \
     --lr_scheduler_type "cosine" \
     --logging_steps 10 \
     --model_max_position_embeddings 8192 \
     --scaled_max_position_embeddings 32768 \
     --training_method pose
   ```

### Llama2 训练（向后兼容）

代码仍然完全支持 Llama2 训练，使用方法与之前相同：

```bash
python train_pose.py \
  --model_name_or_path /path/to/llama2-7b \
  # ... 其他参数相同
```

## 关键参数说明

### 模型相关
- `--model_name_or_path`: Llama2 或 Llama3 模型路径
- `--model_max_position_embeddings`: 模型原始最大位置（Llama3 默认 8192）
- `--scaled_max_position_embeddings`: PoSE 扩展后的最大位置

### 训练方法
- `--training_method pose`: PoSE 训练方法（推荐）
- `--training_method randomized`: 随机位置训练
- `--training_method pi`: 位置插值训练

## 配置检查

训练前请确保模型的 `config.json` 包含正确的配置：

**Llama3 8B 配置示例：**
```json
{
  "vocab_size": 128256,
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "max_position_embeddings": 8192,
  "rope_theta": 500000.0,
  "rms_norm_eps": 1e-5
}
```

**Llama2 7B 配置示例：**
```json
{
  "vocab_size": 32000,
  "hidden_size": 4096,
  "intermediate_size": 11008,
  "num_hidden_layers": 32,
  "num_attention_heads": 32,
  "max_position_embeddings": 4096,
  "rope_theta": 10000.0,
  "rms_norm_eps": 1e-6
}
```

## 注意事项

1. **内存需求**: Llama3 8B 需要至少 16GB GPU 内存（使用 gradient checkpointing）
2. **Tokenizer**: 确保使用正确的 tokenizer，Llama3 tokenizer 与 Llama2 不兼容
3. **数据格式**: 数据集必须使用对应模型的 tokenizer 进行预处理
4. **RoPE Scaling**: 如果需要训练超长上下文，可以配置 `rope_scaling` 参数

## 故障排除

### 问题：Tokenizer 加载失败
**解决方案**: 确保使用 `transformers>=4.31.0` 版本

### 问题：RoPE base 不正确
**解决方案**: 检查模型 `config.json` 中的 `rope_theta` 值

### 问题：OOM (内存不足)
**解决方案**: 
- 减小 `per_device_train_batch_size`
- 增大 `gradient_accumulation_steps`
- 启用 `gradient_checkpointing=True`

## 验证修改

运行以下命令验证配置是否正确：

```python
from transformers import AutoConfig
from src.my_configuration_llama import LlamaConfig

# 加载 Llama3 配置
config = LlamaConfig.from_pretrained("/path/to/llama3-8b")
print(f"Vocab size: {config.vocab_size}")  # 应该是 128256
print(f"RoPE theta: {config.rope_theta}")  # 应该是 500000.0
```

## 更多资源

- PoSE 论文: https://arxiv.org/abs/2309.10400
- Llama3 模型卡: https://huggingface.co/meta-llama/Meta-Llama-3-8B
- 原始 PoSE 仓库: https://github.com/dwzhu-pku/PoSE