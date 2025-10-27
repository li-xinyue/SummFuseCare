import numpy as np
import argparse
import os
import re
import pickle
import random
import matplotlib.pyplot as plt
import matplotlib as m
import time

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

import torch
from torch import nn
import torch.nn.utils.rnn as rnn_utils
from torch.utils import data
from torch.autograd import Variable
import torch.nn.functional as F
import logging

torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed(RANDOM_SEED)
torch.backends.cudnn.deterministic=True

from utils.preprocessing import Discretizer, Normalizer
from utils import metrics

from utils.readers import InHospitalMortalityReader
from utils import utils_m
from utils.log import init_logging

from mymodel.model_summFuseCare_v3 import SummFlexCare

def parse_arguments(parser):
    parser.add_argument('--test_mode', type=int, default=0, help='Test SA-CRNN on MIMIC-III dataset')
    parser.add_argument('--data_path', type=str, metavar='<data_path>', help='The path to the MIMIC-III data directory')
    parser.add_argument('--file_name', type=str, metavar='<data_path>', help='File name to save model')
    parser.add_argument('--small_part', type=int, default=0, help='Use part of training data')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size')
    parser.add_argument('--epochs', type=int, default=12, help='Training epochs')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learing rate')
    parser.add_argument('--encoded_path', type=str)


    args = parser.parse_args()
    return args

def load_data(datasetflag,file_name) -> (tuple, tuple, dict):
    if (datasetflag == "mimic3"):
        patient_note = pickle.load(open(os.path.join(args.encoded_path, file_name), 'rb'))
    else:
        patient_note = pickle.load(open(os.path.join(args.encoded_path, file_name), 'rb'))

    return patient_note

def get_loss(y_pred, y_true):
    loss = torch.nn.BCELoss()
    return loss(y_pred, y_true)


def my_collate(batch):
    x = [item[0] for item in batch]
    y = [item[1] for item in batch]
    names = [item[2] for item in batch]
    note_list = [item[3] for item in batch]

    x_np = np.array(x)
    x = torch.tensor(x_np)

    y_np = np.array(y)
    y = torch.tensor(y_np)

    return x,y,names,note_list


def transfer_data(raw, note_data_dict):
    x=raw['data'][0]
    y=raw['data'][1]
    names=raw['names']

    note_list=[]
    for id in names:
        name=id.split('_')[0] + "_" + id.split('_')[1]+'_notes'
        note = note_data_dict[name]
        note_list.append(note)

    return Dataset(x,y,names,note_list)

class Dataset(data.Dataset):
    def __init__(self, x, y, name, note):
        self.x = x
        self.y = y
        self.name = name
        self.note = note


    def __getitem__(self, index):#返回的是tensor
        return self.x[index], self.y[index], self.name[index], self.note[index]

    def __len__(self):
        return len(self.x)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    args = parse_arguments(parser)
    datasetflag="mimic3"
    dropout=0.3
    pool_dim=200
    token_num=512

    if(datasetflag=="mimic3"):
        args.encoded_path="G://baseline//paperCode//SummFuseCare-main//utils_m//data"
        pkl_file_name_list = ['patient_note_reversed_list_5.pkl']
        #pkl_file_name_list = ['patient_note_24h_only_abstract_reversed.pkl']
        dropout = 0.4
        pool_dim = 400
        token_num = 1024
    else:
        args.encoded_path = "G://baseline//paperCode//SummFuseCare-main//utils_m//data//mimic4"
        #pkl_file_name_list = ['patient_note_mimic4_last1.pkl']
        pkl_file_name_list = ['patient_note_mimic4_reversed_5.pkl']
    expert_total=2
    expert_k=2


    def train_model(patient_note):
        patient_note_train_val, patient_note_test = patient_note['patient_note_train_val'], patient_note[
            'patient_note_test']

        arg_timestep = 1.0
        data_path_model = './data//'
        small_part = False
        if (datasetflag == "mimic3"):
            args.data_path = "F:/paperCode//data//root2//in-hospital-mortality//"
        else:
            args.data_path = "G:/baseline//data//mimic4//root1//in-hospital-mortality//"
        # args.test_mode = 1

        hidden_dim = 128
        row_dim = 48
        test_time = 48
        test_time_demo = 1
        batch_size = 32

        demo_dim = 12
        diagnoses_dim = 128
        feature_dim = 76
        input_dim = demo_dim + diagnoses_dim + feature_dim  # 216
        demographic_data = []
        diagnosis_data = []
        idx_list = []

        if (datasetflag == "mimic3"):
            demo_path = args.data_path + 'demographic/'
        else:
            demo_path = args.data_path + 'demographic_mimic4/'

        for cur_name in os.listdir(demo_path):
            cur_id, cur_episode = cur_name.split('_', 1)
            cur_episode = cur_episode[:-4]
            cur_file = demo_path + cur_name

            with open(cur_file, "r") as tsfile:
                header = tsfile.readline().strip().split(',')
                if header[0] != "Icustay":
                    continue
                cur_data = tsfile.readline().strip().split(',')

            if len(cur_data) == 1:
                cur_demo = np.zeros(12)
                cur_diag = np.zeros(128)
            else:
                if cur_data[3] == '':
                    cur_data[3] = 60.0
                if cur_data[4] == '':
                    cur_data[4] = 160
                if cur_data[5] == '':
                    cur_data[5] = 60

                cur_demo = np.zeros(12)
                cur_demo[int(cur_data[1])] = 1
                cur_demo[5 + int(cur_data[2])] = 1
                cur_demo[9:] = cur_data[3:6]
                cur_diag = np.array(cur_data[8:], dtype=int)

            demographic_data.append(cur_demo)
            diagnosis_data.append(cur_diag)
            idx_list.append(cur_id + '_' + cur_episode)

        for each_idx in range(9, 12):
            cur_val = []
            for i in range(len(demographic_data)):
                cur_val.append(demographic_data[i][each_idx])
            cur_val = np.array(cur_val)
            _mean = np.mean(cur_val)
            _std = np.std(cur_val)
            _std = _std if _std > 1e-7 else 1e-7
            for i in range(len(demographic_data)):
                demographic_data[i][each_idx] = (demographic_data[i][each_idx] - _mean) / _std

        if args.test_mode == 1:
            print('Preparing test data ... ')
            file_name = './saved_weights/' + args.file_name

            discretizer = Discretizer(timestep=arg_timestep,
                                      store_masks=True,
                                      impute_strategy='previous',
                                      start_time='zero')
            if (datasetflag == "mimic3"):
                test_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'test'),
                                                        listfile=os.path.join(args.data_path, 'test_24h_listfile.csv'),
                                                        period_length=48.0)
            else:
                test_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'test'),
                                                        listfile=os.path.join(args.data_path,
                                                                              'test_listfile_split.csv'),
                                                        period_length=48.0)

            # test_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'test'),
            #                                         listfile=os.path.join(args.data_path, 'test_listfile_split.csv'),
            #                                         period_length=48.0)
            discretizer_header = discretizer.transform(test_reader.read_example(0)["X"])[1].split(',')
            cont_channels = [i for (i, x) in enumerate(discretizer_header) if x.find("->") == -1]

            normalizer = Normalizer(fields=cont_channels)  # choose here which columns to standardize
            normalizer_state = 'ihm_normalizer'
            normalizer_state = os.path.join(args.data_path, normalizer_state)
            normalizer.load_params(normalizer_state)

            '''Model structure'''
            print('Constructing model ... ')
            device = torch.device("cuda:0" if torch.cuda.is_available() == True else 'cpu')
            print("available device: {}".format(device))

            model = SummFlexCare(hidden_dim=128, layers=4, expert_k=expert_k, expert_total=expert_total,dropout=dropout,pool_dim=pool_dim,token_num=token_num,
                                 device=device).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

            checkpoint = torch.load(file_name)
            save_chunk = checkpoint['epoch']
            print("last saved model is in chunk {}".format(save_chunk))

            model.load_state_dict(checkpoint['net'], strict=False)
            # optimizer.load_state_dict(checkpoint['optimizer'])

            optimizer_state = checkpoint['optimizer']
            current_params = list(optimizer.param_groups[0]['params'])
            loaded_params = list(optimizer_state['param_groups'][0]['params'])

            if len(current_params) != len(loaded_params):
                # 处理参数组不匹配的情况
                optimizer_state['param_groups'][0]['params'] = current_params
            optimizer.load_state_dict(optimizer_state)

            model.eval()

            if (datasetflag == "mimic3"):
                test_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'test'),
                                                        listfile=os.path.join(args.data_path, 'test_24h_listfile.csv'),
                                                        period_length=48.0)
            else:
                test_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'test'),
                                                        listfile=os.path.join(args.data_path,
                                                                              'test_listfile_split.csv'),
                                                        period_length=48.0)

            # test_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'test'),
            #                                         listfile=os.path.join(args.data_path, 'test_listfile_split.csv'),
            #                                         period_length=48.0)

            test_raw = utils_m.load_data(test_reader, discretizer, normalizer, small_part, return_names=True)
            test_dataset = transfer_data(test_raw, patient_note_test)

            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                                      collate_fn=my_collate, drop_last=True)

            with torch.no_grad():
                cur_test_loss = []
                test_true = []
                test_pred = []
                for step, (batch_x, batch_y, batch_name, batch_note) in enumerate(test_loader):

                    batch_x = batch_x.float().to(device)
                    batch_y = batch_y.float().to(device)

                    batch_demo = []
                    batch_diagnosis = []
                    for i in range(len(batch_name)):
                        cur_id, cur_ep, _ = batch_name[i].split('_', 2)
                        cur_idx = cur_id + '_' + cur_ep
                        cur_demo = torch.tensor(demographic_data[idx_list.index(cur_idx)], dtype=torch.float32)
                        batch_demo.append(cur_demo)

                        # Add diagnosis
                        cur_diagnosis = torch.tensor(diagnosis_data[idx_list.index(cur_idx)], dtype=torch.float32)
                        batch_diagnosis.append(cur_diagnosis)

                    batch_demo = torch.stack(batch_demo).to(device)  # b * 12 => 128 * 12
                    # print('batch_demo shape = ',batch_demo.shape)
                    batch_diagnosis = torch.stack(batch_diagnosis).to(device)  # b * 12 => 128 * 128
                    # print('batch_diagnosis shape = ',batch_diagnosis.shape)
                    batch_demo = torch.cat((batch_demo, batch_diagnosis), 1)

                    batch_demo1 = batch_demo.repeat(1, test_time_demo)
                    batch_demo1 = batch_demo1.reshape(batch_size, test_time_demo, demo_dim + diagnoses_dim)
                    batch_demo1 = batch_demo1.reshape(batch_size * test_time_demo, demo_dim + diagnoses_dim)

                    batch_demo = batch_demo.repeat(1, test_time)
                    batch_demo = batch_demo.reshape(batch_size, test_time, demo_dim + diagnoses_dim)
                    # batch_demo = batch_demo.reshape(batch_size*test_time, demo_dim + diagnoses_dim)
                    # optimizer.zero_grad()
                    in_feature = torch.cat((batch_demo, batch_x), 2)

                    output = model(batch_x, batch_demo1, batch_note)

                    y_pred = output[0].reshape(batch_x.shape[0], -1)
                    # loss = get_loss(output, batch_y.unsqueeze(-1))
                    loss = get_loss(y_pred, batch_y.unsqueeze(-1))
                    cur_test_loss.append(loss.cpu().detach().numpy())
                    test_pred += list(y_pred.cpu().detach().numpy().flatten())
                    test_true += list(batch_y.cpu().numpy().flatten())

                print("\n==>Predicting on test")
                print('Test Loss = %.4f' % (np.mean(np.array(cur_test_loss))))
                test_pred = np.array(test_pred)
                test_pred = np.stack([1 - test_pred, test_pred], axis=1)
                test_res = metrics.print_metrics_binary(test_true, test_pred)

                # Bootstrap
                N = len(test_true)
                N_idx = np.arange(N)
                K = 1000

                auroc = []
                auprc = []
                minpse = []
                for i in range(K):
                    boot_idx = np.random.choice(N_idx, N, replace=True)
                    boot_true = np.array(test_true)[boot_idx]
                    boot_pred = test_pred[boot_idx, :]
                    test_ret = metrics.print_metrics_binary(boot_true, boot_pred, verbose=0)
                    auroc.append(test_ret['auroc'])
                    auprc.append(test_ret['auprc'])
                    minpse.append(test_ret['minpse'])
                    # print('%d/%d' % (i + 1, K))

                print('auroc %.4f(%.4f)' % (np.mean(auroc), np.std(auroc)))
                print('auprc %.4f(%.4f)' % (np.mean(auprc), np.std(auprc)))
                print('minpse %.4f(%.4f)' % (np.mean(minpse), np.std(minpse)))



        else:
            ''' Prepare training data'''
            print('Preparing training data ... ')

            # 序列数据

            if (datasetflag == "mimic3"):
                train_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'train'),
                                                         listfile=os.path.join(args.data_path,
                                                                               'train_24h_listfile.csv'),
                                                         period_length=48.0)
                val_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'train'),
                                                       listfile=os.path.join(args.data_path, 'val_24h_listfile.csv'),
                                                       period_length=48.0)
            else:
                train_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'train'),
                                                         listfile=os.path.join(args.data_path,
                                                                               'train_listfile_split.csv'),
                                                         period_length=48.0)
                val_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'train'),
                                                       listfile=os.path.join(args.data_path, 'val_listfile_split.csv'),
                                                       period_length=48.0)

            discretizer = Discretizer(timestep=arg_timestep,
                                      store_masks=True,
                                      impute_strategy='previous',
                                      start_time='zero')

            discretizer_header = discretizer.transform(train_reader.read_example(0)["X"])[1].split(',')
            cont_channels = [i for (i, x) in enumerate(discretizer_header) if x.find("->") == -1]

            normalizer = Normalizer(fields=cont_channels)  # choose here which columns to standardize
            normalizer_state = 'ihm_normalizer'
            normalizer_state = os.path.join(args.data_path, normalizer_state)
            normalizer.load_params(normalizer_state)

            train_raw = utils_m.load_data(train_reader, discretizer, normalizer, small_part, return_names=True)
            val_raw = utils_m.load_data(val_reader, discretizer, normalizer, small_part, return_names=True)

            train_dataset = transfer_data(train_raw, patient_note_train_val)
            valid_dataset = transfer_data(val_raw, patient_note_train_val)
            # train_dataset = Dataset(train_raw['data'][0], train_raw['data'][1], train_raw['names'], train_note_x, train_note_lens, train_tf_idf_weight)
            # valid_dataset = Dataset(val_raw['data'][0], val_raw['data'][1], val_raw['names'], valid_note_x, valid_note_lens, valid_tf_idf_weight)
            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                                                       collate_fn=my_collate, drop_last=True)
            valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False,
                                                       collate_fn=my_collate, drop_last=True)

            '''Model structure'''
            print('Constructing model ... ')
            device = torch.device("cuda:0" if torch.cuda.is_available() == True else 'cpu')
            print("available device: {}".format(device))

            model = SummFlexCare(hidden_dim=128, layers=4, expert_k=expert_k, expert_total=expert_total,dropout=dropout,pool_dim=pool_dim,token_num=token_num,
                                 device=device).to(
                device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

            '''Train phase'''
            print('Start training ... ')

            train_loss = []
            val_loss = []
            batch_loss = []
            max_auprc = 0
            max_auroc = 0
            best_valid_res = 0

            file_name = './saved_weights/' + args.file_name
            time_start = time.time()
            for each_chunk in range(args.epochs):
                cur_batch_loss = []
                model.train()
                for step, (batch_x, batch_y, batch_name, batch_note) in enumerate(
                        train_loader):

                    optimizer.zero_grad()
                    batch_x = batch_x.float().to(device)
                    batch_y = batch_y.float().to(device)

                    batch_demo = []
                    batch_diagnosis = []
                    for i in range(len(batch_name)):
                        cur_id, cur_ep, _ = batch_name[i].split('_', 2)
                        cur_idx = cur_id + '_' + cur_ep
                        cur_demo = torch.tensor(demographic_data[idx_list.index(cur_idx)], dtype=torch.float32)
                        batch_demo.append(cur_demo)

                        # Add diagnosis
                        cur_diagnosis = torch.tensor(diagnosis_data[idx_list.index(cur_idx)], dtype=torch.float32)
                        batch_diagnosis.append(cur_diagnosis)

                    batch_demo = torch.stack(batch_demo).to(device)  # b * 12 => 128 * 12
                    batch_diagnosis = torch.stack(batch_diagnosis).to(device)  # b * 12 => 128 * 128
                    batch_demo = torch.cat((batch_demo, batch_diagnosis), 1)

                    batch_demo1 = batch_demo.repeat(1, test_time_demo)
                    batch_demo1 = batch_demo1.reshape(batch_size, test_time_demo, demo_dim + diagnoses_dim)
                    batch_demo1 = batch_demo1.reshape(batch_size * test_time_demo, demo_dim + diagnoses_dim)

                    batch_demo = batch_demo.repeat(1, test_time)
                    batch_demo = batch_demo.reshape(batch_size, test_time, demo_dim + diagnoses_dim)

                    output = model(batch_x, batch_demo1, batch_note)
                    y_pred, ortho_loss, moe_loss = output

                    loss = get_loss(y_pred, batch_y.unsqueeze(-1))
                    loss = loss + ortho_loss * 0.25 + moe_loss

                    cur_batch_loss.append(loss.cpu().detach().numpy())

                    loss.backward()
                    optimizer.step()
                    if step % 100 == 0:
                        print(
                            'Epoch %d Batch %d: Train Loss = %.4f' % (
                            each_chunk, step, np.mean(np.array(cur_batch_loss))))

                time_now = (time.time() - time_start) / 60
                time_total = time_now / ((each_chunk + 1) / (args.epochs + 1))
                time_for_end = time_total - time_now
                msg = "~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~Required: %1.f hours %2.f mins" % (
                    time_for_end // 60, time_for_end % 60)
                print(msg)

                batch_loss.append(np.mean(np.array(cur_batch_loss)))
                train_loss.append(np.mean(np.array(cur_batch_loss)))

                # print("\n==>Predicting on validation")

                with torch.no_grad():
                    cur_val_loss = []
                    valid_true = []
                    valid_pred = []
                    model.eval()
                    for step, (batch_x, batch_y, batch_name, batch_note) in enumerate(
                            valid_loader):
                        batch_x = batch_x.float().to(device)
                        batch_y = batch_y.float().to(device)

                        batch_demo = []
                        batch_diagnosis = []
                        for i in range(len(batch_name)):
                            cur_id, cur_ep, _ = batch_name[i].split('_', 2)
                            cur_idx = cur_id + '_' + cur_ep
                            cur_demo = torch.tensor(demographic_data[idx_list.index(cur_idx)], dtype=torch.float32)
                            batch_demo.append(cur_demo)

                            # Add diagnosis
                            cur_diagnosis = torch.tensor(diagnosis_data[idx_list.index(cur_idx)], dtype=torch.float32)
                            batch_diagnosis.append(cur_diagnosis)

                        batch_demo = torch.stack(batch_demo).to(device)  # b * 12 => 128 * 12
                        batch_diagnosis = torch.stack(batch_diagnosis).to(device)  # b * 12 => 128 * 128
                        batch_demo = torch.cat((batch_demo, batch_diagnosis), 1)

                        batch_demo1 = batch_demo.repeat(1, test_time_demo)
                        batch_demo1 = batch_demo1.reshape(batch_size, test_time_demo, demo_dim + diagnoses_dim)
                        batch_demo1 = batch_demo1.reshape(batch_size * test_time_demo, demo_dim + diagnoses_dim)

                        batch_demo = batch_demo.repeat(1, test_time)
                        batch_demo = batch_demo.reshape(batch_size, test_time, demo_dim + diagnoses_dim)


                        output = model(batch_x, batch_demo1, batch_note)

                        y_pred, gate_output = output
                        y_pred = y_pred.reshape(batch_x.shape[0], -1)

                        valid_loss = get_loss(y_pred, batch_y.unsqueeze(-1))
                        cur_val_loss.append(valid_loss.cpu().detach().numpy())

                        valid_pred += list(y_pred.cpu().detach().numpy().flatten())
                        valid_true += list(batch_y.cpu().numpy().flatten())

                val_loss.append(np.mean(np.array(cur_val_loss)))

                print("\n==>Predicting on validation")
                print('Valid Loss = %.4f' % (val_loss[-1]))

                valid_pred = np.array(valid_pred)
                valid_pred = np.stack([1 - valid_pred, valid_pred], axis=1)
                ret = metrics.print_metrics_binary(valid_true, valid_pred)

                cur_auroc = ret['auroc']
                cur_auprc = ret['auprc']

                if cur_auprc > best_valid_res:
                    best_valid_res = cur_auprc
                    state = {
                        'net': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': each_chunk
                    }
                    torch.save(state, file_name)
                    print('\n------------ Save best model ------------\n')

            fig = plt.figure(figsize=(6, 5))
            ax = fig.add_subplot(111)

            x_axis1 = np.arange(len(train_loss))
            x_axis2 = np.arange(len(val_loss))
            line1, = ax.plot(x_axis1, train_loss, "r-+", linewidth=2, label="train")
            line2, = ax.plot(x_axis2, val_loss, "b-", linewidth=3, label="val")

            ax.grid()
            plt.xlabel("epoch")
            plt.ylabel("loss")
            plt.legend(handles=[line1, line2])
            plt.title("model learning curve", fontsize=15)
            plt.tight_layout()
            plt.show()

            '''Evaluate phase'''
            print('Testing model ... ')

            checkpoint = torch.load(file_name)
            save_chunk = checkpoint['epoch']
            print("last saved model is in chunk {}".format(save_chunk))

            model.load_state_dict(checkpoint['net'], strict=False)
            optimizer.load_state_dict(checkpoint['optimizer'])
            model.eval()

            if (datasetflag == "mimic3"):
                test_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'test'),
                                                        listfile=os.path.join(args.data_path, 'test_24h_listfile.csv'),
                                                        period_length=48.0)
            else:
                test_reader = InHospitalMortalityReader(dataset_dir=os.path.join(args.data_path, 'test'),
                                                        listfile=os.path.join(args.data_path,
                                                                              'test_listfile_split.csv'),
                                                        period_length=48.0)

            test_raw = utils_m.load_data(test_reader, discretizer, normalizer, small_part, return_names=True)
            test_dataset = transfer_data(test_raw, patient_note_test)
            test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                                      collate_fn=my_collate, drop_last=True)

            with torch.no_grad():
                cur_test_loss = []
                test_true = []
                test_pred = []
                for step, (batch_x, batch_y, batch_name, batch_note) in enumerate(test_loader):

                    batch_x = batch_x.float().to(device)
                    batch_y = batch_y.float().to(device)

                    batch_demo = []
                    batch_diagnosis = []
                    for i in range(len(batch_name)):
                        cur_id, cur_ep, _ = batch_name[i].split('_', 2)
                        cur_idx = cur_id + '_' + cur_ep
                        cur_demo = torch.tensor(demographic_data[idx_list.index(cur_idx)], dtype=torch.float32)
                        batch_demo.append(cur_demo)

                        # Add diagnosis
                        cur_diagnosis = torch.tensor(diagnosis_data[idx_list.index(cur_idx)], dtype=torch.float32)
                        batch_diagnosis.append(cur_diagnosis)

                    batch_demo = torch.stack(batch_demo).to(device)  # b * 12 => 128 * 12
                    batch_diagnosis = torch.stack(batch_diagnosis).to(device)  # b * 12 => 128 * 128
                    batch_demo = torch.cat((batch_demo, batch_diagnosis), 1)

                    batch_demo1 = batch_demo.repeat(1, test_time_demo)
                    batch_demo1 = batch_demo1.reshape(batch_size, test_time_demo, demo_dim + diagnoses_dim)
                    batch_demo1 = batch_demo1.reshape(batch_size * test_time_demo, demo_dim + diagnoses_dim)

                    batch_demo = batch_demo.repeat(1, test_time)
                    batch_demo = batch_demo.reshape(batch_size, test_time, demo_dim + diagnoses_dim)

                    output = model(batch_x, batch_demo1, batch_note)


                    y_pred, gate_output = output
                    y_pred = y_pred.reshape(batch_x.shape[0], -1)

                    loss = get_loss(y_pred, batch_y.unsqueeze(-1))
                    cur_test_loss.append(loss.cpu().detach().numpy())
                    test_pred += list(y_pred.cpu().detach().numpy().flatten())
                    test_true += list(batch_y.cpu().numpy().flatten())

                print("\n==>Predicting on test")
                print('Test Loss = %.4f' % (np.mean(np.array(cur_test_loss))))
                test_pred = np.array(test_pred)
                test_pred = np.stack([1 - test_pred, test_pred], axis=1)
                test_res = metrics.print_metrics_binary(test_true, test_pred)

                # Bootstrap
                N = len(test_true)
                N_idx = np.arange(N)
                K = 1000

                auroc = []
                auprc = []
                minpse = []
                for i in range(K):
                    boot_idx = np.random.choice(N_idx, N, replace=True)
                    boot_true = np.array(test_true)[boot_idx]
                    boot_pred = test_pred[boot_idx, :]
                    test_ret = metrics.print_metrics_binary(boot_true, boot_pred, verbose=0)
                    auroc.append(test_ret['auroc'])
                    auprc.append(test_ret['auprc'])
                    minpse.append(test_ret['minpse'])
                    # print('%d/%d' % (i + 1, K))

                print('auroc %.4f(%.4f)' % (np.mean(auroc), np.std(auroc)))
                print('auprc %.4f(%.4f)' % (np.mean(auprc), np.std(auprc)))
                print('minpse %.4f(%.4f)' % (np.mean(minpse), np.std(minpse)))

                log_root = logging.getLogger()
                init_logging(log_root, 'utils_m//data//log')


                logging.info('filename:' + args.file_name)
                logging.info("last saved model is in chunk {}".format(save_chunk))
                logging.info('auroc %.4f(%.4f)' % (np.mean(auroc), np.std(auroc)))
                logging.info('auprc %.4f(%.4f)' % (np.mean(auprc), np.std(auprc)))
                logging.info('minpse %.4f(%.4f)' % (np.mean(minpse), np.std(minpse)))
                logging.info('********************************************************')

    for pkl_file_name in pkl_file_name_list:
        # 文本数据
        #args.file_name='SummFuseCare_mimic4_v3_512_200_'+pkl_file_name.split('.')[0].split('_')[4]
        patient_note = load_data(datasetflag,pkl_file_name)
        train_model(patient_note)





