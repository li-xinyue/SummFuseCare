from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer  # 使用 LSA 算法
from sumy.summarizers.text_rank import TextRankSummarizer  # 使用 TextRank 算法
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words
#from sumy.nlp.tokenizers import NLTKTokenizer
import statistics
import os
from datetime import datetime
import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm
from transformers import pipeline
import torch

def reversed_data(files, patient_note):

    for file in tqdm(files['stay'], desc="Processing files"):
        id = file.split('_')[0] + "_" + file.split('_')[1]
        name = id + "_notes"
        ns_list = patient_note[name]


        ret_notes = []
        for note in reversed(ns_list):
            ret_notes.append(note)

        combined_notes = ''.join(ret_notes)
        patient_note[name] = combined_notes

    return patient_note

def reversed_data_last(files, patient_note):

    for file in tqdm(files['stay'], desc="Processing files"):
        id = file.split('_')[0] + "_" + file.split('_')[1]
        name = id + "_notes"
        ns_list = patient_note[name]

        for note in reversed(ns_list):
            patient_note[name] = note
            break


    return patient_note

def deal_data(files, patient_note,sentences_count):
    # 初始化摘要器（以 LSA 为例）
    stemmer = Stemmer("english")
    summarizer = LsaSummarizer(stemmer)
    summarizer.stop_words = get_stop_words("english")  # 设置停用词

    for file in tqdm(files['stay'], desc="Processing files"):
        id = file.split('_')[0] + "_" + file.split('_')[1]
        name = id + "_notes"
        name_len = id + "_ts"
        ns_list = patient_note[name]
        # ts_list= patient_note_train_val[name_len]

        ret_notes = []
        for note in reversed(ns_list):
            try:
                parser = PlaintextParser.from_string(note, Tokenizer("english"))
                # 抽取摘要（选择前 sentences_count 个句子）=
                summary_sentences = summarizer(parser.document, sentences_count)
                cur_notes = ""

                for sentence in summary_sentences:
                    cur_notes = cur_notes + str(sentence)
                ret_notes.append(cur_notes)
            except Exception as e:
                # 当出现异常时，将原文本作为摘要
                print(f"An error occurred while summarizing note: {e}. Using the original note as summary.")
                ret_notes.append(note)


        # combined_notes = ''.join(ret_notes)
        # patient_note[name] = combined_notes

        patient_note[name] = ret_notes

    return patient_note



def summarizer_sc(files, patient_note,max_len,pipe):


    for file in tqdm(files['stay'], desc="Processing files"):
        id = file.split('_')[0] + "_" + file.split('_')[1]
        name = id + "_notes"
        name_len = id + "_ts"
        ns_list = patient_note[name]

        ret_notes = []
        for note in reversed(ns_list):

            # 使用pipe的内置分词器处理文本
            tokenized_input = pipe.tokenizer(
                note,

                truncation=True,
                return_tensors="pt"  # 返回PyTorch张量格式
            )

            # 获取输入文本的token长度（此时tokenized_input是字典，包含'input_ids'等键）
            input_length = tokenized_input['input_ids'].shape[1]  # 现在是张量，有shape属性了
            #input_length=len(note)

            # 设置摘要长度
            max_summary_length = min(100, int(input_length * 0.7))
            min_summary_length = max(10, int(max_summary_length * 0.5))
            try:
                # 使用模型生成摘要
                summary = pipe(
                    note,
                    max_length=max_summary_length,
                    min_length=min_summary_length,
                    do_sample=False,truncation=True
                )
                cur_notes=summary[0]['summary_text']
                #print(summary[0]['summary_text'])

                ret_notes.append(cur_notes)
            except Exception as e:
                # 当出现异常时，将原文本作为摘要
                print(f"An error occurred while summarizing note: {e}. Using the original note as summary.")
                ret_notes.append(note)


        # combined_notes = ''.join(ret_notes)
        # patient_note[name] = combined_notes

        patient_note[name] = ret_notes

    return patient_note



#mimic3
# file_path_test = os.path.join("F://paperCode//data//root2//in-hospital-mortality", "test_24h_listfile.csv")
# file_path_val = os.path.join("F://paperCode//data//root2//in-hospital-mortality", "val_24h_listfile.csv")
# file_path_train = os.path.join("F://paperCode//data//root2//in-hospital-mortality", "train_24h_listfile.csv")

#mimic4
file_path_test = os.path.join("G:/baseline//data//mimic4//root1//in-hospital-mortality", "test_listfile_split.csv")
file_path_val = os.path.join("G:/baseline//data//mimic4//root1//in-hospital-mortality", "val_listfile_split.csv")
file_path_train = os.path.join("G:/baseline//data//mimic4//root1//in-hospital-mortality", "train_listfile_split.csv")
#获取文件数据
files_test = pd.read_csv(
        file_path_test,
        usecols=['stay', 'y_true'],
        converters={'stay': str,
                    'y_true': int}
    )
files_val = pd.read_csv(
        file_path_val,
        usecols=['stay', 'y_true'],
        converters={'stay': str,
                    'y_true': int}
    )
files_train = pd.read_csv(
        file_path_train,
        usecols=['stay', 'y_true'],
        converters={'stay': str,
                    'y_true': int}
    )

patient_note = pickle.load(open(os.path.join("data", 'patient_note_24h_mimic4.pkl'), 'rb'))
#patient_note = pickle.load(open(os.path.join("data", 'patient_note_24h_only.pkl'), 'rb'))

patient_note_train_val, patient_note_test = patient_note['patient_note_train_val'], patient_note['patient_note_test']

#抽取式摘要
sentences_count=1
print("开始处理测试数据")
patient_note_test=deal_data(files_test,patient_note_test,sentences_count)
print("开始处理验证集数据")
patient_note_train_val=deal_data(files_val,patient_note_train_val,sentences_count)
print("开始处理训练集数据")
patient_note_train_val=deal_data(files_train,patient_note_train_val,sentences_count)
#file_name ='patient_note_reversed_list_'+str(sentences_count)+'.pkl'
file_name ='patient_note_mimic4_reversed_'+str(sentences_count)+'.pkl'


#倒序处理
# print("开始处理测试数据")
# patient_note_test=reversed_data_last(files_test,patient_note_test)
# print("开始处理验证集数据")
# patient_note_train_val=reversed_data_last(files_val,patient_note_train_val)
# print("开始处理训练集数据")
# patient_note_train_val=reversed_data_last(files_train,patient_note_train_val)
# file_name ='patient_note_reversed_mimic4.pkl'

#生成式摘要
# pipe = pipeline("summarization", model="../mymodel/pretrained/distilbart-cnn-12-6",
#                 device=0 if torch.cuda.is_available() else -1)
# max_len=130
# print("开始处理测试数据")
# patient_note_test=summarizer_sc(files_test,patient_note_test,max_len,pipe)
# print("开始处理验证集数据")
# patient_note_train_val=summarizer_sc(files_val,patient_note_train_val,max_len,pipe)
# print("开始处理训练集数据")
# patient_note_train_val=summarizer_sc(files_train,patient_note_train_val,max_len,pipe)
#file_name ='patient_note_reversed_list_'+str(sentences_count)+'.pkl'
#file_name ='patient_note_mimic4_last1.pkl'


print("保存数据")
mimic3_path = os.path.join('data')


pickle.dump({
        'patient_note_train_val': patient_note_train_val,
        'patient_note_test': patient_note_test
    }, open(os.path.join(mimic3_path, file_name), 'wb'))

