import json
from collections import defaultdict
import os




def data_source_split_amazon(
    reviews_file = "reviews_Toys_and_Games_5.json",
    metadata_file = "meta_Toys_and_Games.json",
    
    output_dir="flow_data_i_num",
):


    asin2info = {}
    with open(metadata_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            asin = item.get("asin")
            title = item.get("title", "")
            cats = item.get("categories", [])
            desc = item.get("description", [])
            if isinstance(desc, list) and len(desc) > 0 :
                desc = desc[0]
            if isinstance(cats, list) and len(cats) > 0 and isinstance(cats[0], list):
                cats = cats[0]
                cats=' > '.join(cats)
            asin2info[asin] = {"title": title, "categories": cats if cats else "","description": desc if desc else ""}



    reviews_data=[]
    with open(reviews_file, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            reviews_data.append(r) 
    
    delete=False
    while True:
        
        asin_count=defaultdict(int)
        for r in reviews_data:
            asin=r.get("asin")
            asin_count[asin]+=1
        filtered_reviews=[]
        for r in reviews_data:
            asin=r.get("asin")
            if asin_count[asin]>=5:
                filtered_reviews.append(r)
            else:
                delete=True  
        reviews_data=filtered_reviews

        if not delete:
            break
       
        user_count=defaultdict(int)
        for r in reviews_data:
            user=r.get("reviewerID")
            user_count[user]+=1
        filtered_reviews=[]
        for r in reviews_data:
            user=r.get("reviewerID")
            if user_count[user]>=5:
                filtered_reviews.append(r)
        reviews_data=filtered_reviews
        delete=False  
    
        

    min_time = float('inf')
    max_time = float('-inf')
    for r in reviews_data:
        timestamp = r.get("unixReviewTime")
        if timestamp < min_time:
            min_time = timestamp
        if timestamp > max_time:
            max_time = timestamp

 
    time_span = max_time - min_time + 1

    
    reviews_data.sort(key=lambda x: x.get("unixReviewTime"))

    train_end = reviews_data[int(len(reviews_data)*0.8)].get("unixReviewTime")
    valid_end = reviews_data[int(len(reviews_data)*0.9)].get("unixReviewTime")


    assin_id_map={}
    current_id=1
    for r in reviews_data:
        asin = r.get("asin")
        if asin not in assin_id_map:
            assin_id_map[asin]=current_id
            current_id+=1
            
            
            
   
    id_meta_data={}

    user_reviews = defaultdict(list)
    for r in reviews_data:
        user = r.get("reviewerID")
        asin = r.get("asin")
        rating = r.get("overall")
        timestamp = r.get("unixReviewTime")
        time=r.get("reviewTime")
        id_ = assin_id_map[asin]
        
        info = asin2info.get(asin, {"title": "", "categories":""})
        description = asin2info[asin].get("description","")


        if timestamp <= train_end:
            phase = "train"
        elif timestamp <= valid_end:
            phase = "valid"
        else:
            phase = "test"

        id_meta_data[id_] = {
            "asin": asin,
            "title": info["title"],
            "categories": info["categories"],
            "description": description
        }
        user_reviews[user].append({
            "id": id_,
            "timestamp": timestamp,
            "rating": rating,
            "phase": phase
        })

    print(len(id_meta_data))
    print(len(assin_id_map))
   
    for user, reviews in user_reviews.items():
        reviews.sort(key=lambda x: x["timestamp"])  


    train_data=[]
    dev_data=[]
    test_data=[]

    user_id_map={}
    user_count=1

    for user, reviews in user_reviews.items():
        if user not in user_id_map:
            user_id_map[user]=user_count
            user_count+=1
        uid=user_id_map[user]
        items=[]
        last_phase="train"

        for r in reviews:
            if r['phase']=="train":
                items.append(r['id'])
                if len(items)>=2:
                    train_data.append([uid]+items.copy()+[r['timestamp']]) 
            elif r['phase']=="valid":
                items.append(r['id'])
                if len(items)>=2:
                    dev_data.append([uid]+items.copy()+[r['timestamp']])
            else:
                items.append(r['id'])
                if len(items)>=2:
                    test_data.append([uid]+items.copy()+[r['timestamp']])


    os.makedirs(output_dir, exist_ok=True)
    user_reviews_output_file = os.path.join(output_dir ,"user_reviews.json")
    train_data_file = os.path.join(output_dir ,"train_data.txt")
    dev_data_file = os.path.join(output_dir ,"val_data.txt")
    test_data_file = os.path.join(output_dir ,"test_data.txt")
    id_meta_file =os.path.join(output_dir ,"id_meta_data.json") 
    user_id_map_file = os.path.join(output_dir ,"user_id_map.json")
    train_and_valid_file =os.path.join(output_dir ,"train_val_data.txt")
    with open(user_reviews_output_file, "w", encoding="utf-8") as f:
        json.dump(user_reviews, f, ensure_ascii=False, indent=2)

    with open(train_data_file, "w", encoding="utf-8") as f:
        for line in train_data:
            f.write('\t'.join(map(str, line)) + '\n')

    with open(dev_data_file, "w", encoding="utf-8") as f:
        for line in dev_data:
            f.write('\t'.join(map(str, line)) + '\n')

    with open(train_and_valid_file, "w", encoding="utf-8") as f:
        for line in train_data:
            f.write('\t'.join(map(str, line)) + '\n')
        for line in dev_data:
            f.write('\t'.join(map(str, line)) + '\n')

    with open(test_data_file, "w", encoding="utf-8") as f:
        for line in test_data:
            f.write('\t'.join(map(str, line)) + '\n')


 
    with open(id_meta_file, "w", encoding="utf-8") as f:
        json.dump(id_meta_data, f, ensure_ascii=False, indent=2)

    
    with open(user_id_map_file, "w", encoding="utf-8") as f:
        json.dump(user_id_map, f, ensure_ascii=False, indent=2)

  
    num_users = len(user_reviews)
    num_items = len(assin_id_map)
    num_train_interactions = len(train_data)
    num_dev_interactions = len(dev_data)
    num_test_interactions = len(test_data)

    stats_file =train_and_valid_file =os.path.join(output_dir ,"data_stats.txt") 
    with open(stats_file, "w", encoding="utf-8") as f:
        f.write(f"Number of users: {num_users}\n")
        f.write(f"Number of items: {num_items}\n")
        f.write(f"Number of training interactions: {num_train_interactions}\n")
        f.write(f"Number of validation interactions: {num_dev_interactions}\n")
        f.write(f"Number of test interactions: {num_test_interactions}\n")
        f.write(f"Time span: {time_span} seconds\n")
        f.write(f"Train period end time: {train_end} (unix timestamp)\n")
        f.write(f"Validation period end time: {valid_end} (unix timestamp)\n")
        f.write(f"train data span: {train_end - min_time} seconds\n")
        f.write(f"valid data span: {valid_end - train_end} seconds\n")
        f.write(f"test data span: {max_time - valid_end} seconds\n")
  
        f.write(f"Time span: {(max_time - min_time)/86400:.2f} days\n")
        f.write(f"Train data span: {(train_end - min_time)/86400:.2f} days\n")
        f.write(f"Valid data span: {(valid_end - train_end)/86400:.2f} days\n")
        f.write(f"Test data span: {(max_time - valid_end)/86400:.2f} days\n")



