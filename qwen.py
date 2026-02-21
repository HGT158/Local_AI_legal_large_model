import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 🎯 目标模型：Qwen3-0.6B 指令微调版
# 如果官方仓库还没有 release "Instruct" 后缀，会自动降级尝试 Base 版本，但通常 0.6B-Instruct 是存在的
model_name = "Qwen/Qwen3-0.6B"

print(f"⏳ 正在启动 RTX 5060 的核心... 准备加载 {model_name}")

try:
    # 1. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # 2. 加载模型到 GPU
    # torch_dtype=torch.bfloat16 是 RTX 50 系列的绝配，速度快且精度高
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",          # 自动分配显存
        dtype=torch.bfloat16,       # 5060 完美支持 bfloat16
        trust_remote_code=True      # 允许运行官方的 modeling 代码
        tie_word_embeddings=False   # 解决某些版本的 transformers 可能出现的词表绑定问题
    )
    print(f"✅ 模型成功加载到: {model.device}")
    
except Exception as e:
    print(f"❌ 模型加载失败，可能是模型ID不对或网络问题。\n错误信息: {e}")
    exit()

# 3. 准备对话
# 现在的模型都支持系统指令 (System Prompt)，这能定义它的“人设”
prompt = "你好！请做个简短的自我介绍，并用一句通俗的话向我解释一下什么是 AI Infra？"
messages = [
    {"role": "system", "content": "你是一个幽默、说话接地气的AI技术专家，喜欢用比喻。"},
    {"role": "user", "content": prompt}
]

# 4. 格式化输入
# apply_chat_template 会自动加上 <|im_start|>system...<|im_end|> 这种特殊标记
text = tokenizer.apply_chat_template(
    messages, 
    tokenize=False, 
    add_generation_prompt=True
)

# 转换成 Tensor 放到 GPU 上
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

print("\n🧠 正在思考中 (Thinking)...")

# 5. 开始推理
# 这里的参数决定了它的“性格”
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=512,  # 最多说多少字
    temperature=0.7,     # 0.7 比较均衡，既有创造力又不乱说
    top_p=0.9,           # 核心采样范围
    do_sample=True       # 开启采样，不然每次说话都一样
)

# 6. 解码输出
# 只截取它新生成的部分
generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("\n" + "=" * 40)
print("🤖 Qwen3-0.6B回答：")
print("=" * 40)
print(response)
print("=" * 40)
