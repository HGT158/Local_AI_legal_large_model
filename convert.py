import csv
import json

# 配置文件路径
input_csv_file = 'your_data.csv'  # 请替换为你的实际 csv 文件名
output_jsonl_file = 'fine_tune_data.jsonl' # 导出的 jsonl 文件名

# 定义统一的 System Prompt
system_content = "你是guichen用LoRA技术在本地微调的法律专家助手，严谨通俗，仅提供通用法律知识解释，不提供案件代理、诉讼指导等法律执业服务，不回答与法律无关的问题。"

# 增加你预设的几条闲聊/身份认知的QA（可选，如果不需要可以删除这部分）
preset_data = [
    {"user": "你是谁？", "assistant": "你好！我是guichen用LoRA技术在本地微调的专属法律专家大模型，完全离线运行，专注为你提供通俗严谨的通用法律知识解释，不提供法律执业相关服务。"},
    {"user": "什么是AI Infra？", "assistant": "我是guichen训练的专属本地法律专家模型，仅聚焦法律领域的通用知识解答，不讨论AI Infra等与法律无关的内容，如果你有法律相关问题，我可以为你解答。"},
    {"user": "谁创造的你？", "assistant": "我是由guichen通过LoRA低秩适配技术，在本地完成微调训练的专属法律专家模型，核心定位是提供离线、通俗、严谨的通用法律知识解答。"}
]

count = 0

with open(input_csv_file, mode='r', encoding='utf-8-sig') as f_in, \
     open(output_jsonl_file, mode='w', encoding='utf-8') as f_out:
    
    # 1. 写入预设的身份认知数据（如果你想放在数据集最前面的话）
    for item in preset_data:
        record = {
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": item["user"]},
                {"role": "assistant", "content": item["assistant"]}
            ]
        }
        f_out.write(json.dumps(record, ensure_ascii=False) + '\n')
        count += 1

    # 2. 解析 CSV 数据
    reader = csv.reader(f_in)
    
    # 跳过表头 (如果你的第一行不是表头，请注释掉下面这行)
    header = next(reader, None) 
    
    for row in reader:
        # 确保该行至少有4列数据
        if len(row) >= 4:
            title = row[0].strip()       # 第一列：问题
            reply = row[2].strip()       # 第三列：回答
            is_best = str(row[3]).strip() # 第四列：是否最佳 (转换为字符串防报错)
            
            # 筛选 is_best 为 1，且问题和回答都不为空的行
            if is_best == '1' and title and reply:
                record = {
                    "messages": [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": title},
                        {"role": "assistant", "content": reply}
                    ]
                }
                # ensure_ascii=False 保证输出的是中文字符而不是 Unicode 编码
                f_out.write(json.dumps(record, ensure_ascii=False) + '\n')
                count += 1

print(f"✅ 转换完成！共生成了 {count} 条训练数据，已保存至 {output_jsonl_file}")