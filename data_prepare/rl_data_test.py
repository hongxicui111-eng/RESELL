
import re
import pandas as pd
import json
import random
import os
from collections import defaultdict
def extract_up_to_keyword(prompt: str, keyword: str="<|im_start|>assistant") -> str:

    index = prompt.find(keyword)
    if index == -1:
        return prompt  
    return prompt[:index + len(keyword)],prompt[index + len(keyword):]  


def process_file_and_add_analysis(file_path):
    """
    Read a JSON file, extract analysis from struct_prompt2_response for each entry,
    and add the extracted analysis to the original elements.
    
    Args:
        file_path (str): Path to the JSON file containing the data
        
    Returns:
        list: The updated list of entries with added analysis
    """
    # Read the JSON file
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    

    return data

def generate_training_prompt_new(history_json: str, reason: str, interest: str) -> str:
    prompt = f"""
<|im_start|>system
You are an AI recommendation expert. Your task is to learn how to infer a user's future interests based on their historical interactions.
<|im_end|>
<|im_start|>user
History interactions:
{history_json}
<|im_end|>
<|im_start|>assistant
<think>{reason}</think>{interest}.
<|im_end|>
"""
    return prompt


def save_jsonl(dict_list, filepath):

    with open(filepath, "w", encoding="utf-8") as f:
        for item in dict_list:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def  rl_test_data_generate(
    student_prompt_func,
    file_path="test_des_filte_inputbrief_055.json",
    output_path="rl_test.json",
    index=None,
):
    data=process_file_and_add_analysis(file_path)
    if index is not None:
        data=[data[i] for i in index]
    parent_dir = os.path.dirname(output_path)
    os.makedirs(parent_dir, exist_ok=True)
    res=[]
    for d in data:
        history=d['history'][-20:]
        label=''.join(d['future'])
        history = json.dumps(history, indent=2, ensure_ascii=False)
        prompt,_=extract_up_to_keyword(student_prompt_func(history,"",""))
        res.append({"prompt":prompt,"label":label})
        
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    base_path, ext = os.path.splitext(output_path)
    jsonl_output_path = f"{base_path}.jsonl"
    print(jsonl_output_path)
    save_jsonl(res,jsonl_output_path )



