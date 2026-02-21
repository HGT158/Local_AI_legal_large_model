import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

# 1. 基础配置
model_name = "Qwen/Qwen3-0.6B"  # 你刚才跑通的基础模型
output_dir = "./qwen_lora_guichen_1"       # 微调后的“记忆芯片”保存路径
data_files = "/home/guichen/qwen/fine_tune_data.jsonl"  # 你刚才准备的训练数据

print("⏳ 1. 正在加载模型和分词器...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
# 设置 padding token，防止训练时报错
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

    # 🛠️ 核心修复：为 Qwen 强行注入 TRL 需要的 generation 掩码标记
# 这里的逻辑是：如果是机器人的回答，就在前后包上 {% generation %} 和 {% endgeneration %}
CUSTOM_CHAT_TEMPLATE = """{% for message in messages %}
    {% if message['role'] == 'user' %}
        {{'<|im_start|>user\n' + message['content'] + '<|im_end|>\n'}}
    {% elif message['role'] == 'system' %}
        {{'<|im_start|>system\n' + message['content'] + '<|im_end|>\n'}}
    {% elif message['role'] == 'assistant' %}
        {{'<|im_start|>assistant\n'}}
        {% generation %}
        {{message['content']}}
        {% endgeneration %}
        {{'<|im_end|>\n'}}
    {% endif %}
{% endfor %}"""

# 将自定义模板覆盖进去
tokenizer.chat_template = CUSTOM_CHAT_TEMPLATE



# 加载模型本体
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    # torch_dtype=torch.bfloat16
    dtype=torch.bfloat16,         # 👈 日志提示 torch_dtype 已弃用，换成 dtype
    tie_word_embeddings=False     # 👈 日志提示明确要求加上这个参数来解除权重绑定
)

print("🛠️ 2. 正在给模型植入 LoRA 记忆芯片...")
# LoRA 的核心配置
lora_config = LoraConfig(
    r=8,               # 芯片的容量大小（8-32一般够用）
    lora_alpha=16,     # 芯片权重的缩放比例
    target_modules="all-linear",   # 👈 改进点：覆盖全连接层，效果更好
    # target_modules=["q_proj", "v_proj"], # 把芯片插在模型的哪些位置（注意力机制的核心计算点）
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
# 打印一下参数量，你会看到真正被训练的参数只有极少一部分！
model.print_trainable_parameters()

print("📚 3. 正在加载你的专属洗脑数据...")
dataset = load_dataset("json", data_files=data_files, split="train")

# 把数据转换成模型能看懂的对话模板格式
def format_prompts(example):
    # 使用 Qwen 官方的聊天模板将字典转换成一段完整的文本
    text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
    return {"text": text}

dataset = dataset.map(format_prompts)

print("🚀 4. 开始微调训练！RTX 5060 引擎全开！")
# 注意这里改用了 SFTConfig，并且把被嫌弃的两个参数搬了进来
training_args = SFTConfig(
    output_dir=output_dir,
    per_device_train_batch_size=1, 
    gradient_accumulation_steps=4, 
    learning_rate=2e-4,            
    logging_steps=10,               
    num_train_epochs=2,           
    optim="adamw_torch",
    save_strategy="steps", 
    save_steps=500, # 每 500 步保存一次模型
    save_total_limit=2, # 最多保留 2 个检查点，防止磁盘被占满
    dataset_text_field="text",     # 👈 搬家到这里了！
    max_length=1024,         # 👈 改进点：限制文本长度防止 OOM
    bf16=True,                     # 👈 改进点：开启混合精度
    assistant_only_loss=True         # 👈 改进点：只对回答部分计算 Loss
)


trainer = SFTTrainer(
    model=model,
    # tokenizer=tokenizer,
    processing_class=tokenizer,            # 👈 现在这里直接用分词器了，SFTTrainer 会自动处理文本转换
    train_dataset=dataset,
    args=training_args,            # 👈 现在这里清爽多了
)

# 正式启动训练！
trainer.train()

print("💾 5. 训练完成！正在保存 LoRA 记忆芯片...")
trainer.model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"🎉 大功告成！你的专属模型芯片已保存至：{output_dir}")