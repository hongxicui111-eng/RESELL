import json
from collections import defaultdict
import os
import time
from datetime import datetime

def year_month_to_timestamp(year_month_str, day=1):

    try:
        date_str = f"{year_month_str}-{day:02d}"
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        timestamp = int(dt.timestamp())
        return timestamp
    except ValueError as e:
        print(f"error: {e}")
        return None




def data_source_split_1m(ratings_dat_file = "Movielens/ml-1m/ratings.dat",
    movies_dat_file = "Movielens/ml-1m/movies.dat",
    output_dir = "Movielens/movielens_flow_data1m",
    cutting_time="2001-01",
    ):

    movie2info = {}

    with open(movies_dat_file, "r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
       
            parts = line.split("::")
            if len(parts) < 3:
                continue  
            movie_id = parts[0]  
            title = parts[1]     
            genres = parts[2]    
            
        
            movie2info[movie_id] = {
                "title": title,
                "genres": genres,
                "description": ""
            }


    end_time=year_month_to_timestamp(cutting_time)
    ratings_data = []

    with open(ratings_dat_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
       
            parts = line.split("::")
            if len(parts) < 4:
                continue  
            if end_time is not None and int(parts[3])>=end_time:
                continue 
            ratings_data.append({
                "userId": parts[0],
                "movieId": parts[1],
                "rating": float(parts[2]),
                "timestamp": int(parts[3])  
            })

    
    delete = False
    while True:
       
        movie_count = defaultdict(int)
        for r in ratings_data:
            movie_id = r.get("movieId")
            movie_count[movie_id] += 1
        filtered_ratings = []
        for r in ratings_data:
            movie_id = r.get("movieId")
            if movie_count[movie_id] >= 5:
                filtered_ratings.append(r)
            else:
                delete = True  
        ratings_data = filtered_ratings

        if not delete:
            break

    
        user_count = defaultdict(int)
        for r in ratings_data:
            user_id = r.get("userId")
            user_count[user_id] += 1
        filtered_ratings = []
        for r in ratings_data:
            user_id = r.get("userId")
            if user_count[user_id] >= 5:
                filtered_ratings.append(r)
        ratings_data = filtered_ratings
        delete = False 

    min_time = float('inf')
    max_time = float('-inf')
    for r in ratings_data:
        timestamp = r.get("timestamp")  
        if timestamp < min_time:
            min_time = timestamp
        if timestamp > max_time:
            max_time = timestamp

    
    time_span = max_time - min_time + 1

 
    ratings_data.sort(key=lambda x: x.get("timestamp"))

    train_end = ratings_data[int(len(ratings_data)*0.8)].get("timestamp")
    valid_end = ratings_data[int(len(ratings_data)*0.9)].get("timestamp")


    movie_id_map = {}
    current_id = 1
    for r in ratings_data:
        movie_id = r.get("movieId")
        if movie_id not in movie_id_map:
            movie_id_map[movie_id] = current_id
            current_id += 1

    id_meta_data = {}
    user_ratings = defaultdict(list)  


    user_id_map = {}
    user_count = 1

    for r in ratings_data:
        user_ori_id = r.get("userId")
        movie_ori_id = r.get("movieId")
        rating = r.get("rating")
        timestamp = r.get("timestamp")
        movie_inner_id = movie_id_map[movie_ori_id]

      
        info = movie2info.get(movie_ori_id, {"title": "", "genres": "", "description": ""})
        title = info["title"]
        genres = info["genres"]
        description = info["description"]

       
        if timestamp <= train_end:
            phase = "train"
        elif timestamp <= valid_end:
            phase = "valid"
        else:
            phase = "test"

       
        if movie_inner_id not in id_meta_data:
            id_meta_data[movie_inner_id] = {
                "movieId": movie_ori_id,
                "title": title,
                "categories": genres,  
                "description": description
            }

     
        user_ratings[user_ori_id].append({
            "id": movie_inner_id,
            "timestamp": timestamp,
            "rating": rating,
            "phase": phase
        })


    print(f"Number of items (meta data): {len(id_meta_data)}")
    print(f"Number of items (id map): {len(movie_id_map)}")

  
    for user, ratings in user_ratings.items():
        ratings.sort(key=lambda x: x["timestamp"])
        

    train_data = []
    dev_data = []
    test_data = []

    for user_ori_id, ratings in user_ratings.items():
     
        if user_ori_id not in user_id_map:
            user_id_map[user_ori_id] = user_count
            user_count += 1
        uid = user_id_map[user_ori_id]

        items = []

        for r in ratings:
            items.append(r["id"])
           
            if len(items) >= 2:
                if r["phase"] == "train":
                    train_data.append([uid] + items.copy() + [r["timestamp"]])
                elif r["phase"] == "valid":
                    dev_data.append([uid] + items.copy() + [r["timestamp"]])
                else:
                    test_data.append([uid] + items.copy() + [r["timestamp"]])


    os.makedirs(output_dir, exist_ok=True)

    user_ratings_output_file = os.path.join(output_dir, "user_reviews.json")
    train_data_file = os.path.join(output_dir, "train_data.txt")
    dev_data_file = os.path.join(output_dir, "val_data.txt")
    test_data_file = os.path.join(output_dir, "test_data.txt")
    id_meta_file = os.path.join(output_dir, "id_meta_data.json")
    user_id_map_file = os.path.join(output_dir, "user_id_map.json")
    train_and_valid_file = os.path.join(output_dir, "train_val_data.txt")
    stats_file = os.path.join(output_dir, "data_stats.txt")




   
    with open(user_ratings_output_file, "w", encoding="utf-8") as f:
        json.dump(user_ratings, f, ensure_ascii=False, indent=2)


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


    num_users = len(user_ratings)
    num_items = len(movie_id_map)
    num_train_interactions = len(train_data)
    num_dev_interactions = len(dev_data)
    num_test_interactions = len(test_data)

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

   