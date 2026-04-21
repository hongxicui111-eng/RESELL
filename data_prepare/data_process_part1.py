import os
import json
import argparse
import prompts 
import time
from data_split_flow_ml import data_source_split_1m  
from data_split_flow_amazon import data_source_split_amazon
from embedding_generate import generate_item_embedding
from filter_data_by_sim_remove_cf import filter_by_sim 

def extract_item_brief(json_file_path: str):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories").split('|')
        category=' '.join(category)
        res.append(f'{title} {category}')
    return res

def extract_item_content(json_file_path: str):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories").split('|')
        category=' '.join(category)
        content=item["prompt_response"][0].replace("<des>", "").replace("</des>", "")
        res.append(f'{title} {category} {content}')
    return res




def extract_item_brief_amazon(json_file_path: str):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories").split('>')
        category=' '.join(category[1:]) 
        res.append(f'{title} {category}')
    return res

def extract_item_content(json_file_path: str):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories").split('|')
        category=' '.join(category)
        content=item["prompt_response"][0].replace("<des>", "").replace("</des>", "")
        res.append(f'{title} {category} {content}')
    return res

def extract_item_content_amazon(json_file_path: str):
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    res=[]
    for key, item in data.items():
        title = item.get("title")
        category = item.get("categories").split('>')
        category='>'.join(category[1:])
        content=item["prompt_response"][0].replace("<des>", "").replace("</des>", "")
        res.append(f'{title} {category} {content}')
    return res



def data_split(data_dir,outdir,data_type="Movielens-1m",cutting_time=None):
    if data_type=="Movielens-1m":
        data_source_split_1m(
            ratings_dat_file=os.path.join(data_dir,"ratings.dat"),
            movies_dat_file=os.path.join(data_dir,"movies.dat"),
            output_dir=outdir,
            cutting_time=cutting_time,  
        )
    
    if data_type=="Sports":
        data_source_split_amazon(
            reviews_file=os.path.join(data_dir,'reviews_Sports_and_Outdoors_5.json'),
            metadata_file=os.path.join(data_dir,"meta_Sports_and_Outdoors.json"),
            output_dir=outdir,
        )
    if data_type=="Toys":
        data_source_split_amazon(
            reviews_file=os.path.join(data_dir,'reviews_Toys_and_Games_5.json'),
            metadata_file=os.path.join(data_dir,"meta_Toys_and_Games.json"),
            output_dir=outdir,
        )



def run(args):


    print("start to spilt dataset ...")
    data_split(args.data_source_dir,args.data_split_dir,args.data_type,args.cutting_time)

    meta_json_path=os.path.join(args.data_split_dir, "id_meta_data.json")
    meta_npy_path=os.path.join(args.data_split_dir, "id_meta_data.npy")
    meta_des_json_path=os.path.join(args.data_split_dir, "id_meta_data_des.json")
    content_key="prompt_response"
    if args.data_type=="Movielens-1m":

        if not args.select:
            generate_item_embedding(
                des_extract_func=extract_item_brief,
                map_file_path=meta_json_path,
                items_embs_path=meta_npy_path,
                embedding_model=args.embedding_model,
            )
            print('start to generate content for items ...')
            meta_content_npy_path=os.path.join(args.data_split_dir, "id_meta_data_content.npy")
            generate_item_embedding(
                des_extract_func=extract_item_content,
                map_file_path=meta_des_json_path,
                items_embs_path=meta_content_npy_path,
                embedding_model=args.embedding_model,
            )

       

   
        data_list=["train_data.txt","val_data.txt","test_data.txt"]
        filter_data_dir=os.path.join(args.data_split_dir,"filter_data")

        for d in data_list:
            filter_by_sim(
                prompt_func=prompts.generate_rec_prompt_struct_summarize_inputbrief,
                npy_path=meta_npy_path,
                data_path=os.path.join(args.data_split_dir,d),
                meta_path=meta_des_json_path,
                save_path=filter_data_dir,
                threshold=args.threshold,
                window_size=args.window_size,
                content_key=content_key,
            )
    
    if args.data_type=="Sports":
      

        generate_item_embedding(
            des_extract_func=extract_item_brief_amazon,
            map_file_path=meta_json_path,
            items_embs_path=meta_npy_path,
            embedding_model=args.embedding_model,
        )



        print('start to generate content for items ...')
        meta_des_json_path=os.path.join(args.data_split_dir, "id_meta_data_des.json")
        content_key="prompt_response"
        generate_movie_des_content(
            prompt_generate_func=prompts.generate_sports_description_prompt,
            model_name=args.teacher_model,
            input_json=meta_json_path,
            output_json=meta_des_json_path,
            res_key=content_key,
            npy_path=meta_npy_path,
            tensor_parallel_size= args.tensor_parallel_size,
        )
        
        meta_content_npy_path=os.path.join(args.data_split_dir, "id_meta_data_content.npy")
        generate_item_embedding(
            des_extract_func=extract_item_brief_amazon,
            map_file_path=meta_des_json_path,
            items_embs_path=meta_content_npy_path,
            embedding_model=args.embedding_model,
        )
        

      
        data_list=["train_data.txt","val_data.txt","test_data.txt"]
        filter_data_dir=os.path.join(args.data_split_dir,"filter_data")

        for d in data_list:
            filter_by_sim(
                prompt_func=prompts.generate_rec_prompt_struct_summarize_inputbrief_Sports,
                npy_path=meta_npy_path,
                data_path=os.path.join(args.data_split_dir,d),
                meta_path=meta_des_json_path,
                save_path=filter_data_dir,
                threshold=args.threshold,
                window_size=args.window_size,
                content_key=content_key,
            )
            

        

        data_list=["train_data.txt","val_data.txt","test_data.txt"]
        filter_data_dir=os.path.join(args.data_split_dir,"filter_data")

        for d in data_list:
            filter_by_sim(
   
                prompt_func=prompts.generate_rec_prompt_struct_summarize_inputbrief_Sports,
                npy_path=meta_npy_path,
                data_path=os.path.join(args.data_split_dir,d),
                meta_path=meta_des_json_path,
                save_path=filter_data_dir,
                threshold=args.threshold,
                window_size=args.window_size,
                content_key=content_key,
            )
    if args.data_type=="Toys":
        generate_item_embedding(
            des_extract_func=extract_item_brief_beauty,
            map_file_path=meta_json_path,
            items_embs_path=meta_npy_path,
            embedding_model=args.embedding_model,
        )

        print('start to generate content for items ...')
        meta_des_json_path=os.path.join(args.data_split_dir, "id_meta_data_des.json")
        content_key="prompt_response"
        meta_content_npy_path=os.path.join(args.data_split_dir, "id_meta_data_content.npy")
        generate_item_embedding(
            des_extract_func=extract_item_content_amazon,
            map_file_path=meta_des_json_path,
            items_embs_path=meta_content_npy_path,
            embedding_model=args.embedding_model,
        )
        data_list=["train_data.txt","val_data.txt","test_data.txt"]
        filter_data_dir=os.path.join(args.data_split_dir,"filter_data")

        for d in data_list:
            filter_by_sim(
                prompt_func=prompts.generate_rec_prompt_struct_summarize_inputbrief_Toys,
                npy_path=meta_npy_path,
                data_path=os.path.join(args.data_split_dir,d),
                meta_path=meta_des_json_path,
                save_path=filter_data_dir,
                threshold=args.threshold,
                window_size=args.window_size,
                content_key=content_key,
            )
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data split, item embedding, content generation and filtering pipeline")
    parser.add_argument("--data_source_dir", type=str, default="", help="Raw data source directory")
    parser.add_argument("--data_split_dir", type=str, default="", help="Directory for data split and intermediate results")
    parser.add_argument("--data_type", type=str, default="movie", help="Data type (e.g., movie / book / item, etc.)")
    parser.add_argument("--cutting_time", type=str, default="", help="Time point for splitting data by time")
    parser.add_argument("--embedding_model", type=str, default="", help="Name or path of the embedding model for generating item vectors")
    parser.add_argument("--teacher_model", type=str, default="", help="Name or path of the teacher model (for generating item content descriptions)")
    parser.add_argument("--threshold", type=float, default=0.65, help="Similarity filtering threshold")
    parser.add_argument("--window_size", type=int, default=20, help="Sliding window size for similarity calculation")
    parser.add_argument("--tensor_parallel_size", type=int, default=2, help="Tensor parallel size for model inference")
    parser.add_argument("--select", action="store_true", help="Enable selective mode")
    args = parser.parse_args()
    run(args)
