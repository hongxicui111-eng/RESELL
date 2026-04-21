import json

def generate_rec_prompt_struct_summarize_inputbrief(
    history_sequence, future_sequence
):

    prompt = f"""
<|im_start|>system
You are a recommendation reasoning model adapted for the MovieLens dataset.

Given:
• Historical Movies  
• Future Movie   

Task:
Infer and articulate the user’s interest patterns that explain **why the future movie is interacted with**, based strictly on historical movies.
You must output ONLY the following three sections, in the specified order.
A strong causal and semantic alignment between Step 2 and Step 3 is REQUIRED.

---

• Step 1: Comparative Explanation  
<future_reasoning>
Analze the future movie. Identify the features that may appeal to the user.
</future_reasoning>
---

• Step 2: Historical Derivation
<historical_reasoning>
Analyze ONLY the historical interaction sequence. Do NOT explicitly mention the future movie.

1. Analyze and smmarize the user's interests as revealed by historical movies.
2. Based on historical interests, conduct a reasonable analysis of interest expansion that could explain engagement with future movie.

Requirements:
- Present a clear and logical reasoning chain.
- **Do not mention the titles of future movie，and the words "future movie",you need pretend to don't know it **
</historical_reasoning>

---

• Step 3: Future Interest Summary (Extracted from Step 2)  
<future_interest>
List 3-5 concise  noun phrases describing the user's interests in future Beauty product s.
1. Each interest point must be directly grounded in the attribute clues and reasoning presented in Step 2.
2. Each interest point should describe future movie, with priority given to genre-level or genre-related features.
3. The interest points should be diverse.
4. The interest should explain why user like the future movie,so it should not be too simple.
</future_interest>
---

Core Constraints:
1. Step 1 and Step 2 should not be too long.
2. Step 2 must rely exclusively on historical interactions for reasoning.
3. Step 3 must be fully derived from Step 2 with explicit grounding.
4. All conclusions must be based on observable movie attributes.
5. Output must strictly follow the XML tag structure specified above.
<|im_end|>

<|im_start|>user
Historically Movies:
{history_sequence}

Future Movie:
{future_sequence}
<|im_end|>

<|im_start|>assistant
"""
    return prompt





#student model prompt
def generate_training_prompt_new(history_json: str, reason: str, interest: str) -> str:
    prompt = f"""
<|im_start|>system
You are an AI recommendation expert. Your task is to learn how to infer a user's future interests based on the historical interactions.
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






#Sports DataSet

def generate_rec_prompt_struct_summarize_inputbrief_Sports(
    history_sequence, future_sequence
):

    prompt = f"""
<|im_start|>system
You are a recommendation reasoning model adapted for the Sports & Outdoors products.

Given:
• Historical Sports & Outdoors products
• Future Sports & Outdoors product   

Task:
Infer and articulate the user’s interest patterns that explain **why the future Sports & Outdoors product  is interacted with**, based strictly on historical Sports & Outdoors product .
You must output ONLY the following three sections, in the specified order.
A strong causal and semantic alignment between Step 2 and Step 3 is REQUIRED.

---

• Step 1: Comparative Explanation  
<future_reasoning>
Analze the future Sports & Outdoors product . Identify the features that may appeal to the user.
</future_reasoning>
---

• Step 2: Historical Derivation
<historical_reasoning>
Analyze ONLY the historical interaction sequence. Do NOT explicitly mention the future Sports & Outdoors product .

1. Analyze and smmarize the user's interests as revealed by historical Sports & Outdoors products.
2. Based on historical interests, conduct a reasonable analysis of interest expansion that could explain engagement with future Sports & Outdoors product .

Requirements:
- Present a clear and logical reasoning chain.
- **Do not mention the titles of future Sports & Outdoors product ，and the words "future Sports & Outdoors product",you need pretend to don't know it **
</historical_reasoning>

---

• Step 3: Future Interest Summary (Extracted from Step 2)  
<future_interest>
List 3-5 concise  noun phrases describing the user's interests in future Sports & Outdoors products.
1. Each interest point must be directly grounded in the attribute clues and reasoning presented in Step 2.
2. Each interest point should describe future Sports & Outdoors product, with priority given to category-level or category-related features.
3. The interest points should be diverse.
4. The interest should explain why user like the future Sports & Outdoors product,so it should not be too simple.
</future_interest>
---

Core Constraints:
1. Step 1 and Step 2 should not be too long.
2. Step 2 must rely exclusively on historical interactions for reasoning.
3. Step 3 must be fully derived from Step 2 with explicit grounding.
4. All conclusions must be based on observable Sports & Outdoors product attributes.
5. Output must strictly follow the XML tag structure specified above.
<|im_end|>

<|im_start|>user
Historically Sports & Outdoors products:
{history_sequence}

Future Sports & Outdoors product:
{future_sequence}
<|im_end|>

<|im_start|>assistant
"""
    return prompt






#Toys DataSet
def generate_rec_prompt_struct_summarize_inputbrief_Toys(
    history_sequence, future_sequence
):
    prompt = f"""
<|im_start|>system
You are a recommendation reasoning model adapted for the Toys&Games products.

Given:
• Historical Toys&Games products
• Future Toys&Games product   

Task:
Infer and articulate the user’s interest patterns that explain **why the future Toys&Games product  is interacted with**, based strictly on historical Toys&Games product .
You must output ONLY the following three sections, in the specified order.
A strong causal and semantic alignment between Step 2 and Step 3 is REQUIRED.

---

• Step 1: Comparative Explanation  
<future_reasoning>
Analze the future Toys&Games product . Identify the features that may appeal to the user.
</future_reasoning>
---

• Step 2: Historical Derivation
<historical_reasoning>
Analyze ONLY the historical interaction sequence. Do NOT explicitly mention the future Toys&Games product .

1. Analyze and smmarize the user's interests as revealed by historical Toys&Games products.
2. Based on historical interests, conduct a reasonable analysis of interest expansion that could explain engagement with future Toys&Games product .

Requirements:
- Present a clear and logical reasoning chain.
- **Do not mention the titles of future Toys&Games product ，and the words "future Toys&Games product",you need pretend to don't know it **
</historical_reasoning>

---

• Step 3: Future Interest Summary (Extracted from Step 2)  
<future_interest>
List 3-5 concise  noun phrases describing the user's interests in future Toys&Games products.
1. Each interest point must be directly grounded in the attribute clues and reasoning presented in Step 2.
2. Each interest point should describe future Toys&Games product, with priority given to category-level or category-related features.
3. The interest points should be diverse.
4. The interest should explain why user like the future Toys&Games product,so it should not be too simple.
</future_interest>
---

Core Constraints:
1. Step 1 and Step 2 should not be too long.
2. Step 2 must rely exclusively on historical interactions for reasoning.
3. Step 3 must be fully derived from Step 2 with explicit grounding.
4. All conclusions must be based on observable Toys&Games product attributes.
5. Output must strictly follow the XML tag structure specified above.
<|im_end|>

<|im_start|>user
Historically Toys&Games products:
{history_sequence}

Future Toys&Games product:
{future_sequence}
<|im_end|>

<|im_start|>assistant
"""
    return prompt