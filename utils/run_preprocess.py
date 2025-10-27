import os
import _pickle as pickle

import numpy as np
import pandas as pd
from preprocess.parse_csv import parse_admission, parse_diagnoses, parse_notes, get_notes_24h,get_notes_24h_reversed
from preprocess.parse_csv import calibrate_patient_by_admission, calibrate_patient_by_notes
from preprocess.encode import encode_code, encode_time_duration, encode_note_train, encode_note_test
from preprocess.build_dataset import split_patients
from preprocess.build_dataset import build_code_xy, build_time_duration_xy, build_note_x, build_tf_idf_weight, build_heart_failure_y
from preprocess.auxiliary import generate_code_levels, generate_patient_code_adjacent, generate_code_code_adjacent, co_occur



def get_pids(path) -> (np.ndarray, np.ndarray, np.ndarray):
    print('splitting train, valid, and test pids')
    train_pids = set()
    valid_pids = set()
    test_pids = set()
    test_file_path = os.path.join(path, 'test_listfile.csv')
    train_file_path = os.path.join(path, 'train_listfile.csv')
    val_file_path = os.path.join(path, 'val_listfile.csv')
    testdata = pd.read_csv(
        test_file_path,
        usecols=['stay'],
        converters={'stay': lambda x: str(x) if x != '' else -1}
    )
    traindata = pd.read_csv(
        train_file_path,
        usecols=['stay'],
        converters={'stay': lambda x: str(x) if x != '' else -1}
    )
    valdata = pd.read_csv(
        val_file_path,
        usecols=['stay'],
        converters={'stay': lambda x: str(x) if x != '' else -1}
    )

    for index, stay in testdata.iterrows():
        name=stay['stay'].split('_')
        pid = name[0] + '_' + name[1]
        test_pids.add(pid)
    for index, stay in traindata.iterrows():
        name = stay['stay'].split('_')
        pid = name[0] + '_' + name[1]
        train_pids.add(pid)
    for index, stay in valdata.iterrows():
        name = stay['stay'].split('_')
        pid = name[0] + '_' + name[1]
        valid_pids.add(pid)

    test_array = np.array(list(test_pids))
    train_array = np.array(list(train_pids))
    val_array = np.array(list(valid_pids))

    return train_array, val_array, test_array




if __name__ == '__main__':

    #mimic3
    # note_path_train="F://paperCode//data//root2//in-hospital-mortality//note_train"
    # note_path_test = "F://paperCode//data//root2//in-hospital-mortality//note_test"

    #mimic4
    note_path_train = "G:/baseline//data//mimic4//root1//in-hospital-mortality//note_train"
    note_path_test = "G:/baseline//data//mimic4//root1//in-hospital-mortality//note_test"

    #patient_note_train_val = get_notes_24h(note_path_train)     #patient_note[id] = note_str
    #patient_note_test = get_notes_24h(note_path_test)

    patient_note_train_val = get_notes_24h_reversed(note_path_train)     #patient_note[id] = note_str
    patient_note_test = get_notes_24h_reversed(note_path_test)

    mimic3_path = os.path.join('data//mimic4')

    pickle.dump({
        'patient_note_train_val': patient_note_train_val,
        'patient_note_test': patient_note_test
    }, open(os.path.join(mimic3_path, 'patient_note_24h_mimic4_reversed.pkl'), 'wb'))

