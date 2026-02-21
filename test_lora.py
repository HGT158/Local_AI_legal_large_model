import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 路径配置
base_model_name = "Qwen/Qwen3-0.6B"
lora_model_path = "./qwen_lora_guichen"

print("⏳ 1. 正在加载基础模型大脑...")
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    device_map="auto",
    dtype=torch.bfloat16
)

print("🧩 2. 正在外接你的 LoRA 法律记忆芯片...")
# 核心代码：把基础模型和 LoRA 缝合在一起！
model = PeftModel.from_pretrained(base_model, lora_model_path)
model.eval() # 切换到推理（只读）模式

print("✅ 融合完毕！法庭已开启。")
print("-" * 50)

# 3. 准备审问环节
while True:
    user_input = input("👤 请输入您的法律问题 (输入 'q' 退出): ")
    if user_input.lower() == 'q':
        break

    # 构建聊天模板
    messages = [
        {"role": "system", "content": "你是一个严谨、通俗的本地法律专家助手。"},
        {"role": "user", "content": user_input}
    ]

    # 将文字转换成 token (注意 add_generation_prompt=True 让模型知道该它说话了)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

# 4. 模型开始思考和生成
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,       
            temperature=0.5,          # 稍微调高一点，让它的思路活络一些
            top_p=0.8,
            repetition_penalty=1.15,  # 👈 核心杀手锏：复读机惩罚！超过1.0表示惩罚重复词汇
            eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"), # 👈 明确告诉它，遇到结束符必须闭嘴
            pad_token_id=tokenizer.pad_token_id
        )
        
    # 5. 把 token 翻译回人类语言，并剥离掉我们提问的部分
    input_length = inputs.input_ids.shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    
    print(f"\n👨‍⚖️ 专属 AI 律师：\n{response}\n")
    print("-" * 50)