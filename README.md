# 专属 AI 法律助手 (Expert Legal AI Assistant)

这是一个基于 Qwen 系列大模型（当前配置为 `Qwen/Qwen3-0.6B`）进行 LoRA 微调的本地法律专家助手项目。该项目旨在通过微调让通用大模型具备更专业的法律知识和严谨的回答风格。

## 🚀 项目结构

- **`train_lora.py`**: 用于微调模型的训练脚本。使用 `trl` 库的 `SFTTrainer` 加载 `dataset.jsonl` 数据集进行训练。
- **`test_lora.py`**: 用于加载微调后的 LoRA 权重 (`qwen_lora_guichen`) 并进行交互式对话测试的脚本。包含特殊的生成参数配置（如复读机惩罚）以优化输出。
- **`dataset.jsonl`**: 用于微调的法律问答数据集。
- **`qwen_lora_guichen/`**: 存放微调后的 adapter 权重及配置文件。

## 🛠️ 如何使用

### 1. 环境准备

确保已安装以下依赖库（建议使用 Conda 环境）：
```bash
pip install torch transformers peft trl datasets
```

### 2. 开始训练 (Train)

如果你有新的数据集或想重新训练：
```bash
python train_lora.py
```
训练完成后，模型权重将保存在 `qwen_lora_guichen` 文件夹中。

### 3. 开始对话 (Chat)

运行测试脚本启动交互式法律咨询：
```bash
python test_lora.py
```
输入你的法律问题，AI 助手将基于微调后的知识进行回答。输入 `q` 退出对话。

## ⚙️ 模型配置

- **Base Model**: `Qwen/Qwen3-0.6B`
- **Fine-tuning Method**: LoRA (Low-Rank Adaptation)
- **Framework**: PyTorch, Hugging Face Transformers, PEFT

## 📝 注意事项

- 本项目处于实验阶段，生成内容仅供参考，不构成正式法律建议。
- 模型显存占用经过优化，可在较小显存的 GPU 上运行。
