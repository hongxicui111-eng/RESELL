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

def process_file_and_add_analysis(file_path,is_think):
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
    

    print("input data size:",len(data))
    filtered = [] 

    for entry in data:
        # if "prompt_response" in entry and entry["prompt_response"]:
        resp = entry["prompt_response"]


        if isinstance(resp, list):
            resp_text = resp[0]
        else:
            resp_text = resp


       
        results = extract_fixed_tags(resp_text,is_think)
        entry.update(results)

        filtered.append(entry)

    return filtered
    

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


def extract_fixed_tags(text: str,is_think):
    result = {}
    text = text.strip()
    if is_think:
        _,text=extract_up_to_keyword(text,"</think>")
 
    clean_prefix_pattern = re.compile(r"^(\d+[.:)、）]|\-|•)\s*", re.UNICODE)

    tag_pattern = re.compile(r"<(\w+)>(.*?)</\1>", re.DOTALL)
    matches = list(tag_pattern.finditer(text))

    for m in matches:
        tag = m.group(1)
        content = m.group(2).strip()

        if tag == "future_interest":
            items = []
            for line in content.splitlines():
                line = line.strip()
                if not line:  
                    continue
                
                clean_line = clean_prefix_pattern.sub("", line)
                if clean_line:  
                    items.append(clean_line)
            result[tag] = items
        else:
            result[tag] = content

    if "future_interest" not in result:
        start_match = re.search(r"<future_interest>", text)
        if start_match:
            tail_text = text[start_match.end():].strip()
            items = []
            for line in tail_text.splitlines():
                line = line.strip()
                if not line:  
                    continue
                
                clean_line = clean_prefix_pattern.sub("", line)
                if clean_line:  
                    items.append(clean_line)
            result["future_interest"] = items
        else:
            result["future_interest"] = []

    return result


def add_pompt(ds,student_prompt_func,window_size):

    for d in ds:
        newps=[]
        conps=[]
        disps=[]
        history=d['history'][-window_size:]
        history ="\n".join(history)



            
        interest=';'.join(d["future_interest"])
        if 'historical_reasoning' not in d:
            history_evidence=" "
            print(d)
        else:
            history_evidence=d['historical_reasoning']

        newps.append(student_prompt_func(history,history_evidence,interest))
        d['newI']=newps

def merge_json_lists(json_list):
    merged = defaultdict(list)
    for d in json_list:
        for key, value in d.items():
            merged[key].extend(value)
    return dict(merged)
    
def save_jsonl(dict_list, filepath):
 
    with open(filepath, "w", encoding="utf-8") as f:
        for item in dict_list:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def add_prompt_and_save_parquet_split(ds, train_path, test_path,rl_data_path ,test_ratio=0.1, seed=42):
 
    random.seed(seed)
    records = []
    rl_data=[]
    for d in ds:
        newps= d['newI']
        
        records.append({
            "newI": newps,
        })
        for item in newps:
            prompt,_=extract_up_to_keyword(item)
            label=''.join(d['future'])
            rl_data.append({"prompt":prompt,"label":label})

    save_jsonl(rl_data,rl_data_path)

    random.shuffle(records)

    
    n_total = len(records)
    n_test = int(n_total * test_ratio)
    test_records = records[:n_test]
    train_records = records[n_test:]

   
    train_df = pd.DataFrame(train_records)
    test_df = pd.DataFrame(test_records)

    
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)



def train_data_generate(
    student_prompt_func,
    window_size=20,
    file_path="train_des_filte_inputbrief_055_res.json",
    output_dir="train_input_brief",
    is_think=False,
    index=None
):
    data=process_file_and_add_analysis(file_path,is_think)

    if index is not None:
        data=[data[i]for i in index]

    output_path=os.path.join(output_dir,'res.json')
    train_path=os.path.join(output_dir,'train.parquet')
    test_path=os.path.join(output_dir,'test.parquet')
    rl_data_path=os.path.join(output_dir,'rl_train.jsonl')
    os.makedirs(output_dir, exist_ok=True)


    add_pompt(data,student_prompt_func,window_size)
    add_prompt_and_save_parquet_split(data,train_path,test_path,rl_data_path)
    print('num of data samples:',len(data))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


