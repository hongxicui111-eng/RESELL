# -*- coding: utf-8 -*-
# @Time    : 2020/4/25 22:59
# @Author  : Hui Wang

import os
import numpy as np
import random
import torch
import argparse

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from datasets import SRDataset, DNSDataset
from trainers import FinetuneTrainer
from models import SASRec, Mamba4Rec, GRU4Rec, TTT4Rec, Narm, Linrec, LightSANs, FMLPRecModel,SASRec_Fusion
from utils import *
import time
import copy
import datetime
time_stmp = time.time()


def write_args_to_log(args):
    """将命令行参数格式化写入日志的封装函数，可复用"""
    try:
        with open(args.log_file, 'a', encoding='utf-8') as f: 
            time_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            f.write(f"===== 程序运行参数 | {time_str} =====\n")
          
            for k, v in sorted(vars(args).items()):
                f.write(f"{k:<15} = {v}\n")
            f.write('\n')
        print(f"参数已成功写入日志：{args.log_file}")
    except Exception as e:
       
        print(f"警告：参数写入日志失败！错误信息：{str(e)}")
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir', default='flow_data_i_num/', type=str)
    parser.add_argument('--output_dir', default='results/ori_count/', type=str)
    parser.add_argument('--data_name', default='Sports', type=str)
    parser.add_argument('--do_eval', action='store_true')
    parser.add_argument('--ckp', default=0, type=int, help="pretrain epochs 10, 20, 30...")
    parser.add_argument('--num_split', type=int, help='number of split', default=6)


    # model args
    parser.add_argument("--hidden_size", type=int, default=64, help="hidden size of transformer model")
    parser.add_argument("--num_hidden_layers", type=int, default=2, help="number of layers")
    parser.add_argument('--hidden_act', default="gelu", type=str) # gelu relu
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5, help="hidden dropout p")
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument('--max_seq_length', default=50, type=int)
    parser.add_argument('--backbone', type=str, help="SASRec,Mamba4Rec,GRU4Rec...")
    # Hyperparameters for Attention block
    parser.add_argument('--num_attention_heads', default=2, type=int) 
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5, help="attention dropout p")
    # Hyperparameters for Mamba block
    parser.add_argument('--d_state', type=int, help='Dimension of state', default=32)
    parser.add_argument('--d_conv', type=int, help='Dimension of convolution', default=4)
    parser.add_argument('--expand', type=int, help='Expansion factor', default=2)
    # Hyperparameters for GRU block
    parser.add_argument('--embedding_size', type=int, help='Size of the embedding layer', default=64)
    # Hyperparameters for TTT block
    parser.add_argument('--num_TTT_heads', type=int, help='Number of TTT heads', default=4)
    parser.add_argument('--mini_batch_size', type=int, help='Size of mini batches', default=16)
    parser.add_argument('--rope_theta', type=float, help='Theta value for relative position encoding', default=10000)

    # train args
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate of adam")
    parser.add_argument("--batch_size", type=int, default=1024, help="number of batch_size")
    parser.add_argument("--epochs", type=int, default=500, help="number of epochs")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--log_freq", type=int, default=1, help="per epoch print res")
    parser.add_argument("--seed", default=42, type=int)


    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay of adam")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="adam first beta value")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="adam second beta value")
    parser.add_argument("--gpu_id", type=str, default="0", help="gpu_id")


    # Neg sample
    parser.add_argument("--N", type=int, default=200, help="sample_size")
    parser.add_argument("--M", type=int, default=10, help="pool_size")
    parser.add_argument("--neg_sampler", type=str, default="DNS", help="neg_sampler")
    parser.add_argument("--loss_type", type=str, default="BCE", help="BCE,BPR,SFM")
    parser.add_argument("--CL_type", type=str, default="Radical", help="Radical, Gentle")
    parser.add_argument("--start_epoch", default=30, type=int)
    parser.add_argument("--K", default=0.05, type=float)

    #Train_data+val_data_Train
    parser.add_argument("--train_val",action="store_true")
    parser.add_argument("--target_epoch",type=int,default=100)
    parser.add_argument('--checkpoint_path',type=str,default=None)
    parser.add_argument('--target_rl', action='store_true')
    parser.add_argument('--target_logit', action='store_true')
    parser.add_argument("--r", type=float, default=1)
    parser.add_argument("--target_r", type=float, default=1)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--topkk", type=int, default=0)
    parser.add_argument("--auxloss", type=str, default="cosine", help="the method of aux loss calculate")
    parser.add_argument("--items_embs_path", type=str, default="/results/items.npy", help="item embeddings path")
    parser.add_argument("--pre_emd_path", type=str, default="/data/reason_.npy", help="preference embeddings path")
    parser.add_argument("--train_data_path",type=str,default=None)
    parser.add_argument("--eval_data_path",type=str,default=None)
    parser.add_argument("--dev_data_path",type=str,default=None)
    parser.add_argument("--noteval_data_path",type=str,default=None)
    parser.add_argument("--notdev_data_path",type=str,default=None)
    parser.add_argument("--item_size",type=int,default=0)
    parser.add_argument("--fusion",action="store_true")
    parser.add_argument("--continue_train",action="store_true")

    #GRPO
    parser.add_argument("--temperature",type=float, default=1.0)
    parser.add_argument("--top_k",type=int, default=0)
    parser.add_argument("--top_p",type=float, default=1.0)
    parser.add_argument("--num_samples",type=int, default=16)
    parser.add_argument("--warm_up",type=float, default=0.05)
    parser.add_argument("--total_step",type=int, default=2000)
    parser.add_argument("--eval_freq",type=int, default=100)
    parser.add_argument("--kl_coef",type=float, default=0.01)
    parser.add_argument("--clip_eps",type=float, default=0.2)
    parser.add_argument("--mini_batch",type=float, default=32)
    parser.add_argument("--use_pos_reward",action="store_true")
    parser.add_argument("--Topk_sample",action="store_true")
    parser.add_argument("--use_sigmoid",action="store_true")
    parser.add_argument("--use_batch_softmax",action="store_true")
    parser.add_argument("--mix_sample",action="store_true")
    parser.add_argument("--topk_num",type=int, default=8)
    parser.add_argument("--force_pos_sample",action="store_true")
    parser.add_argument("--alternate_train",action="store_true")
    parser.add_argument("--ref_reward",action="store_true")
    parser.add_argument("--use_Advantage",action="store_true")

    #example look save_eval
    parser.add_argument("--pred_save_path", type=str, default="", help="item embeddings path")
    parser.add_argument("--map_file", type=str, default="", help="preference embeddings path")
    parser.add_argument("--save_eval",action="store_true")
    #
    parser.add_argument("--both_eval",action="store_true")
    parser.add_argument("--use_item_target",action="store_true")
    #停止测试以及衡量标准
    parser.add_argument("--decline",action="store_true",help="whether stop train when decilne")
    parser.add_argument('--val_dataset',type=str,default="all_data",help="what data use during val") #可选值为 "all_data","filter_data","not_filter_data"
    parser.add_argument("--early_stop_step",type=int,default=30)

    #保存物品embs
    parser.add_argument("--save_item_embs",action="store_true")
    parser.add_argument("--eval_sim",action="store_true")
    parser.add_argument("--item_embs_save_path",type=str,default=None)
    parser.add_argument("--eval_topk",type=int,default=5)
    args = parser.parse_args()

    set_seed(args.seed)
    check_path(args.output_dir)

    args_str = f'{args.backbone}-{args.data_name}-{args.ckp}'
    args.log_file = os.path.join(args.output_dir, args_str + '.txt')
    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = True
    with open(args.log_file, 'w') as f:
        f.write("\n")
    item_size = 0
    args.data_file = args.data_dir 
    if not args.train_val:
        if args.train_data_path is not None: 
            print("loading train data from ",args.train_data_path)
            with open(args.log_file, 'a') as f:
                f.write(f"loading train data from {args.train_data_path}"+"\n")
            train_data, max_item, _ = get_user_seqs(args.train_data_path,mode='no timestamp')
        else:
            print("loading train data from ",args.data_file + "/train_data.txt")
            with open(args.log_file, 'a') as f:
                f.write(f"loading train data from {args.data_file }"+"/train_data.txt \n")
            train_data, max_item, _ = get_user_seqs(args.data_file + "/train_data.txt")

        item_size = max(item_size, max_item)


        if args.both_eval:

            print("loading filter val data from ",args.dev_data_path)
            valid_data_filter, max_item, _ = get_user_seqs(args.dev_data_path,mode='no timestamp')
            print("loading not_filter val data from ",args.notdev_data_path)
            valid_data_notfilter, max_item, _ = get_user_seqs(args.notdev_data_path,mode='no timestamp')
            print("loading all_val data from ",args.data_file + "/val_data.txt")
            valid_data, max_item, _ = get_user_seqs(args.data_file + "/val_data.txt")
            with open(args.log_file, 'a') as f:
                f.write(f"loading filter val data from {args.dev_data_path}"+"\n")
                f.write(f"loading not_filter val data from  {args.notdev_data_path}"+"\n")
                f.write(f"loading all_val data from {args.data_file}"+"/val_data.txt \n")
        else:
            if args.dev_data_path is not None:
                print("loading val data from ",args.dev_data_path)
                with open(args.log_file, 'a') as f:
                    f.write(f"loading val data from{args.dev_data_path}"+"\n")
                valid_data, max_item, _ = get_user_seqs(args.dev_data_path,mode='no timestamp') #filter_eval
            else:        
                print("loading val data from ",args.data_file + "/val_data.txt")
                with open(args.log_file, 'a') as f:
                    f.write(f"loading val data from{args.data_file}"+"/val_data.txt\n")
                valid_data, max_item, _ = get_user_seqs(args.data_file + "/val_data.txt")

        item_size = max(item_size, max_item)

        if args.both_eval:

            print("loading filter test data from ",args.eval_data_path)
            test_data_filter, max_item, _ = get_user_seqs(args.eval_data_path,mode='no timestamp')
            print("loading not_filer test data from ",args.noteval_data_path)
            test_data_notfilter, max_item, _ = get_user_seqs(args.noteval_data_path,mode='no timestamp')
            print("loading test data from ",args.data_file + "/test_data.txt")
            test_data, max_item, _ = get_user_seqs(args.data_file + "/test_data.txt")
            with open(args.log_file, 'a') as f:
                f.write(f"loading filter test data from  {args.eval_data_path}"+"\n")
                f.write(f"loading not_filer test data from  {args.noteval_data_path}"+"\n")
                f.write(f"loading test data from {args.data_file}"+"/test_data.txt\n")
        else:
            if args.eval_data_path is not None:
                print("loading test data from ",args.eval_data_path)
                with open(args.log_file, 'a') as f:
                    f.write(f"loading test data from {args.eval_data_path}"+"\n")
                test_data, max_item, _ = get_user_seqs(args.eval_data_path,mode='no timestamp')
            else:
                print("loading test data from ",args.data_file + "/test_data.txt")
                with open(args.log_file, 'a') as f:
                    f.write(f"loading test data from{args.data_file}"+"/test_data.txt\n")
                test_data, max_item, _ = get_user_seqs(args.data_file + "/test_data.txt")


        item_size = max(item_size, max_item)

        
        if args.item_size !=0:
            args.item_size = args.item_size+1 #加1，为0留位置
        else:
            args.item_size=item_size+1
        print(args.item_size)
        valid_matrix = generate_rating_matrix(valid_data, args.item_size)
        test_matrix = generate_rating_matrix(test_data, args.item_size)

        # save model args
        print(str(args))
      
        write_args_to_log(args)
        # set item score in train set to `0` in validation
        args.train_matrix = valid_matrix

        if not args.do_eval and not args.continue_train :#非训练时，才保存路径，否则导入
            # save model
            checkpoint = args_str + str(time_stmp) + '.pt'
            args.checkpoint_path = os.path.join(args.output_dir, checkpoint)

        neg_sampler_dict = {
            'Uniform': SRDataset,
            "DNS": DNSDataset
        }

        print("neg_sampler: ", args.neg_sampler)
        train_dataset = neg_sampler_dict[args.neg_sampler](args, train_data,"Train")
        train_sampler = RandomSampler(train_dataset)
        train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, num_workers=8)

        if args.both_eval:
            eval_dataset_filter = neg_sampler_dict[args.neg_sampler](args, valid_data_filter)
            eval_sampler_filter = SequentialSampler(eval_dataset_filter)
            eval_dataloader_filter = DataLoader(eval_dataset_filter, sampler=eval_sampler_filter, batch_size=args.batch_size, num_workers=8)

            eval_dataset_notfilter = neg_sampler_dict[args.neg_sampler](args, valid_data_notfilter)
            eval_sampler_notfilter = SequentialSampler(eval_dataset_notfilter)
            eval_dataloader_notfilter = DataLoader(eval_dataset_notfilter, sampler=eval_sampler_notfilter, batch_size=args.batch_size, num_workers=8)
            
            eval_dataset = neg_sampler_dict[args.neg_sampler](args, valid_data)
            eval_sampler = SequentialSampler(eval_dataset)
            eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size, num_workers=8)
        else:
            eval_dataset = neg_sampler_dict[args.neg_sampler](args, valid_data)
            eval_sampler = SequentialSampler(eval_dataset)
            eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size, num_workers=8)

        if args.both_eval:
            test_dataset_filter = neg_sampler_dict[args.neg_sampler](args, test_data_filter)
            test_sampler_filter = SequentialSampler(test_dataset_filter)
            test_dataloader_filter = DataLoader(test_dataset_filter, sampler=test_sampler_filter, batch_size=args.batch_size)

            test_dataset_notfilter = neg_sampler_dict[args.neg_sampler](args, test_data_notfilter)
            test_sampler_notfilter = SequentialSampler(test_dataset_notfilter)
            test_dataloader_notfilter = DataLoader(test_dataset_notfilter, sampler=test_sampler_notfilter, batch_size=args.batch_size)

            test_dataset = neg_sampler_dict[args.neg_sampler](args, test_data)
            test_sampler = SequentialSampler(test_dataset)
            test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)
        else:
            test_dataset = neg_sampler_dict[args.neg_sampler](args, test_data)
            test_sampler = SequentialSampler(test_dataset)
            test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)

        # 创建模型名称到类的映射
        model_dict = {
            'SASRec': SASRec,
            'Mamba4Rec': Mamba4Rec,
            'GRU4Rec': GRU4Rec,
            'TTT4Rec': TTT4Rec,
            'Narm': Narm,
            'Linrec': Linrec,
            'LightSANs': LightSANs,
            'FMLPRecModel': FMLPRecModel
        }
        if args.backbone in model_dict:
            model = model_dict[args.backbone](args=args)
        else:
            raise ValueError("Unsupported backbone model name: {}".format(args.backbone))
        if args.save_item_embs:
            model.save_item_embs(output_path=args.item_embs_save_path,format="npy")
            return 
        if args.do_eval:
            trainer = FinetuneTrainer(model, None, None,
                    test_dataloader, args)
        else:
            if args.both_eval:
                trainer = FinetuneTrainer(model, train_dataloader, eval_dataloader,
                                test_dataloader, args,filter_data_loader=eval_dataloader_filter,
                                filter_test_loader=test_dataloader_filter,
                                notfilter_data_loader=eval_dataloader_notfilter,notfilter_test_loader=test_dataloader_notfilter)
            else:
                trainer = FinetuneTrainer(model, train_dataloader, eval_dataloader,
                                test_dataloader, args)

        if args.continue_train:
            print('because continue train,load model from',args.checkpoint_path)
            trainer.load(args.checkpoint_path)
            checkpoint = args_str + str(time_stmp) + '.pt'
            args.checkpoint_path = os.path.join(args.output_dir, checkpoint)
            print('new checkpoint save path:',args.checkpoint_path)
        if args.do_eval:
            Epoch = 0
            trainer.load(args.checkpoint_path)
            print(f'Load model from {args.checkpoint_path} for test!')
            trainer.args.train_matrix = test_matrix
            # sample_metrics, sample_log,user_avg_metrics,user_avg_log = trainer.test(0, full_sort=True)
            sample_metrics, sample_log = trainer.test(0, full_sort=True)
        else:
            Epoch = 0
            if args.auxloss=="grpo": 
                for epoch in range(args.epochs):
                    trainer.train(epoch)
                    if trainer.early_stopping.early_stop:
                        break                        
                    Epoch = epoch
                
                torch.save(trainer.model.state_dict(),os.path.join(args.output_dir, "last.pt"))
                trainer.args.train_matrix = test_matrix
            

                sample_metrics, sample_log = trainer.test(epoch, full_sort=True)
                with open(args.log_file, 'a') as f:
                    f.write("Last model:(all, filter ,notfilter)"+ '\n')
                sample_metrics, sample_log = trainer.test(epoch, full_sort=True)
                if args.both_eval:
                    sample_metrics_, sample_log_ = trainer.test(epoch, full_sort=True,filter=True)
                    sample_metrics_, sample_log_ = trainer.test(epoch, full_sort=True,notfilter=True)
            else:
                early_stopping = EarlyStopping(args.checkpoint_path, patience=args.early_stop_step, verbose=True)
                for epoch in range(args.epochs):
                    trainer.train(epoch)
                   
                    sample_metrics, sample_log = trainer.valid(epoch, full_sort=True)
                    
                    if args.both_eval:
                            sample_metrics_filter, sample_log_filter =trainer.valid(epoch, full_sort=True,filter=True)
                            sample_metrics_not, sample_log_not = trainer.valid(epoch, full_sort=True,notfilter=True)
                            
                            if args.val_dataset=='all_data':
                                early_stopping(np.array(sample_metrics[-1:]),  trainer.model)
                            if args.val_dataset=='filter_data':
                                early_stopping(np.array(sample_metrics_filter[-1:]),  trainer.model)
                            if args.val_dataset=='not_filter_data':
                                early_stopping(np.array(sample_metrics_not[-1:]),  trainer.model)
              
                    if early_stopping.early_stop:
                        print("Early stopping")
                        Epoch = epoch
                        break
                    Epoch = epoch
                
            trainer.args.train_matrix = test_matrix
            print('---------------Change to test_rating_matrix!-------------------')
            # load the best model
            trainer.model.load_state_dict(torch.load(args.checkpoint_path))
            # sample_metrics, sample_log,user_avg_metrics,user_avg_log = trainer.test(0, full_sort=True)
            with open(args.log_file, 'a') as f:
                    f.write("Best model:(all, filter ,notfilter)"+ '\n')
            sample_metrics, sample_log = trainer.test(epoch, full_sort=True)
        if args.both_eval:
            sample_metrics_, sample_log_ = trainer.test(Epoch, full_sort=True,filter=True)
            sample_metrics_, sample_log_ = trainer.test(Epoch, full_sort=True,notfilter=True)
    else:
        train_data, max_item, _ = get_user_seqs(args.data_file + "/train_val_data.txt")
        item_size = max(item_size, max_item)
        # valid_data, max_item, _ = get_user_seqs(args.data_file + "/val_data.txt")
        # item_size = max(item_size, max_item)
        test_data, max_item, _ = get_user_seqs(args.data_file + "/test_data.txt")
        item_size = max(item_size, max_item)
        if args.item_size !=0:
            args.item_size = args.item_size+1 #加1，为0留位置
        else:
            args.item_size=item_size+1
        # valid_matrix = generate_rating_matrix(valid_data, args.item_size)
        # test_matrix = generate_rating_matrix(test_data, args.item_size)
        valid_matrix = None
        test_matrix = None
        # save model args
        args_str = f'{args.backbone}-{args.data_name}-{args.ckp}'
        args.log_file = os.path.join(args.output_dir, args_str + '.txt')
        print(str(args))
        with open(args.log_file, 'a') as f:
            f.write(str(args) + '\n')

        # set item score in train set to `0` in validation
        args.train_matrix = valid_matrix

        # save model
        checkpoint = args_str + str(time_stmp) + '.pt'
        args.checkpoint_path = os.path.join(args.output_dir, checkpoint)

        neg_sampler_dict = {
            'Uniform': SRDataset,
            "DNS": DNSDataset
        }

        print("neg_sampler: ", args.neg_sampler)
        train_dataset = neg_sampler_dict[args.neg_sampler](args, train_data)
        train_sampler = RandomSampler(train_dataset)
        train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, num_workers=8)

        test_dataset = neg_sampler_dict[args.neg_sampler](args, test_data)
        test_sampler = SequentialSampler(test_dataset)
        test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)

        model_dict = {
            'SASRec': SASRec,
            'Mamba4Rec': Mamba4Rec,
            'GRU4Rec': GRU4Rec,
            'TTT4Rec': TTT4Rec,
            'Narm': Narm,
            'Linrec': Linrec,
            'LightSANs': LightSANs,
            'FMLPRecModel': FMLPRecModel
        }
        if args.backbone in model_dict:
            model = model_dict[args.backbone](args=args)
        else:
            raise ValueError("Unsupported backbone model name: {}".format(args.backbone))

        trainer = FinetuneTrainer(model, train_dataloader,test_dataloader,
                                test_dataloader, args)


        if args.do_eval:
            trainer.load(args.checkpoint_path)
            print(f'Load model from {args.checkpoint_path} for test!')
            trainer.args.train_matrix = test_matrix
            sample_metrics, sample_log = trainer.test(0, full_sort=True)
            # sample_metrics, sample_log,user_avg_metrics,user_avg_log = trainer.test(0, full_sort=True)

        else:
            Epoch = 0
            # early_stopping = EarlyStopping(args.checkpoint_path, patience=30, verbose=True)
            for epoch in range(args.target_epoch+1):
                trainer.train(epoch)
                # evaluate on NDCG@20
                sample_metrics, sample_log = trainer.valid(epoch, full_sort=True)
         
                Epoch = epoch
                
            # trainer.args.train_matrix = test_matrix
            # print('---------------Change to test_rating_matrix!-------------------')
            trainer.args.train_matrix = test_matrix
            sample_metrics, sample_log = trainer.test(epoch, full_sort=True)

        print(sample_metrics)
        print(sample_log)
       
        
        to_excel(sample_log, args, args.start_epoch, Epoch, training_time=0, inference_time=0)
        with open(args.log_file, 'a') as f:
            f.write(args_str + '\n')
            f.write(sample_log + '\n')
main()