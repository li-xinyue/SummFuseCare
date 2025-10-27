import os
from datetime import datetime

import pandas as pd
import numpy as np


def parse_admission(path) -> dict:
    print('parsing ADMISSIONS.csv ...')
    admission_path = os.path.join(path, 'ADMISSIONS.csv')
    admissions = pd.read_csv(
        admission_path,
        usecols=['SUBJECT_ID', 'HADM_ID', 'ADMITTIME'],
        converters={ 'SUBJECT_ID': np.int, 'HADM_ID': np.int, 'ADMITTIME': np.str }
    )
    all_patients = dict()
    for i, row in admissions.iterrows():
        if i % 100 == 0:
            print('\r\t%d in %d rows' % (i + 1, len(admissions)), end='')
        pid = row['SUBJECT_ID']
        admission_id = row['HADM_ID']
        admission_time = datetime.strptime(row['ADMITTIME'], '%Y-%m-%d %H:%M:%S')
        if pid not in all_patients:
            all_patients[pid] = []
        admission = all_patients[pid]
        admission.append({
            'admission_id': admission_id,
            'admission_time': admission_time
        })
    print('\r\t%d in %d rows' % (len(admissions), len(admissions)))

    patient_admission = dict()
    for pid, admissions in all_patients.items():
        if len(admissions) > 1:
            patient_admission[pid] = sorted(admissions, key=lambda admission: admission['admission_time'])

    return patient_admission


def parse_diagnoses(path, patient_admission: dict) -> dict:
    print('parsing DIAGNOSES_ICD.csv ...')
    diagnoses_path = os.path.join(path, 'DIAGNOSES_ICD.csv')
    diagnoses = pd.read_csv(
        diagnoses_path,
        usecols=['SUBJECT_ID', 'HADM_ID', 'ICD9_CODE'],
        converters={ 'SUBJECT_ID': np.int, 'HADM_ID': np.int, 'ICD9_CODE': np.str }
    )

    def to_standard_icd9(code: str):
        split_pos = 4 if code.startswith('E') else 3
        icd9_code = code[:split_pos] + '.' + code[split_pos:] if len(code) > split_pos else code
        return icd9_code

    admission_codes = dict()
    for i, row in diagnoses.iterrows():
        if i % 100 == 0:
            print('\r\t%d in %d rows' % (i + 1, len(diagnoses)), end='')
        pid = row['SUBJECT_ID']
        if pid in patient_admission:
            admission_id = row['HADM_ID']
            code = row['ICD9_CODE']
            if code == '':
                continue
            code = to_standard_icd9(code)
            if admission_id not in admission_codes:
                codes = []
                admission_codes[admission_id] = codes
            else:
                codes = admission_codes[admission_id]
            codes.append(code)
    print('\r\t%d in %d rows' % (len(diagnoses), len(diagnoses)))

    return admission_codes


def parse_notes(path, patient_admission: dict, use_summary=False) -> dict:
    print('parsing NOTEEVENTS.csv ...')
    notes_path = os.path.join(path, 'NOTEEVENTS.csv')
    notes = pd.read_csv(
        notes_path,
        usecols=['HADM_ID', 'TEXT', 'CATEGORY'],
        converters={'HADM_ID': lambda x: np.int(x) if x != '' else -1, 'TEXT': np.str, 'CATEGORY': np.str}
    )
    patient_note = dict()
    for i, (pid, admissions) in enumerate(patient_admission.items()):
        print('\r\t%d in %d patients' % (i + 1, len(patient_admission)), end='')
        admission_id = admissions[-1]['admission_id']
        #如果为True，则只筛选出院小结类型的笔记；如果为False，则排除出院小结类型的笔记。
        if use_summary:
            note = [row['TEXT'] for _, row in notes[notes['HADM_ID'] == admission_id].iterrows()
                    if row['CATEGORY'] == 'Discharge summary']
        else:
            # note = notes[notes['HADM_ID'] == admission_id]['TEXT'].tolist()
            note = [row['TEXT'] for _, row in notes[notes['HADM_ID'] == admission_id].iterrows()
                    if row['CATEGORY'] != 'Discharge summary']
        note = ' '.join(note)
        if len(note) > 0:
            patient_note[pid] = note
    print('\r\t%d in %d patients' % (len(patient_admission), len(patient_admission)))
    return patient_note


def get_notes_24h(path) -> dict:
    time_bound=48.0
    folder_path=path
    patient_note = dict()
    # 遍历文件夹下的所有文件
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            ret_ts = []
            ret_notes = []

            try:
                notes = pd.read_csv(
                    file_path,
                    usecols=['HOURS','TEXT'],
                    converters={'HOURS':float,
                        'TEXT': str}
                )
            except ValueError:
                print("Usecols do not match columns, columns expected but not found: ['TEXT']》》》"+file_path)
                continue

            id = file.split('_')[0] + '_' + file.split('_')[1]

            for index, row in notes.iterrows():
                cur_time = row['HOURS']
                if(cur_time>0):
                    if (cur_time > time_bound):
                        break
                    ret_notes.append(row['TEXT'])
                    ret_ts.append(cur_time)
            if(len(ret_notes)>0):
                patient_note[str(id) + '_notes'] = ret_notes
                patient_note[str(id) + '_ts'] = ret_ts

            # patient_note[str(id)+'_notes'] = np.array(ret_notes)
            # patient_note[str(id) + '_ts'] = np.array(ret_ts)
    return patient_note

def get_notes_24h_reversed(path) -> dict:
    time_bound=48.0
    folder_path=path
    patient_note = dict()
    # 遍历文件夹下的所有文件
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            ret_ts = []
            ret_notes = []

            try:
                notes = pd.read_csv(
                    file_path,
                    usecols=['HOURS','TEXT'],
                    converters={'HOURS':float,
                        'TEXT': str}
                )
                # 2. 按HOURS字段倒序（降序）排列
                notes = notes.sort_values(by='HOURS', ascending=False)
            except ValueError:
                print("Usecols do not match columns, columns expected but not found: ['TEXT']》》》"+file_path)
                continue

            id = file.split('_')[0] + '_' + file.split('_')[1]

            for index, row in notes.iterrows():
                cur_time = row['HOURS']
                if(cur_time>0):
                    if (cur_time > time_bound):
                        continue
                    ret_notes.append(row['TEXT'])
                    ret_ts.append(cur_time)
            if(len(ret_notes)>0):

                patient_note[str(id) + '_notes'] = ret_notes
                patient_note[str(id) + '_ts'] = ret_ts

            # patient_note[str(id)+'_notes'] = np.array(ret_notes)
            # patient_note[str(id) + '_ts'] = np.array(ret_ts)
    return patient_note



def transfer_notes(path) -> dict:

    folder_path=path
    patient_note = dict()
    # 遍历文件夹下的所有文件
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                notes = pd.read_csv(
                    file_path,
                    usecols=['TEXT', 'CHARTDATE'],
                    converters={'TEXT': str,'CHARTDATE': lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S')}
                )
                #新日期在上
                #notes_sorted = notes.sort_values(by='CHARTDATE', ascending=False)
                #旧日期在上
                notes_sorted = notes.sort_values(by='CHARTDATE', ascending=True)
            except ValueError:
                print("Usecols do not match columns, columns expected but not found: ['TEXT']》》》"+file_path)
                continue

            id = file.split('_')[0] + '_' + file.split('_')[1]
            note_str = ''
            note_date=''
            first_date = notes_sorted.iloc[0]['CHARTDATE']
            for index, row in notes_sorted.iterrows():
                #cur_date = pd.to_datetime(row['CHARTDATE'])
                cur_date = row['CHARTDATE']
                # if(index==0):
                #     note_date=cur_date
                #     note_str = row['TEXT']
                # else:
                    # if(cur_date>note_date):
                    #     note_str = row['TEXT']
                    #     note_date=cur_date
                    # elif(cur_date==note_date):
                    #     note_str += row['TEXT']
                if(cur_date==first_date):
                    note_str += row['TEXT']
            #note_str=notes_sorted[0]['TEXT']

            patient_note[id] = note_str
    return patient_note


def calibrate_patient_by_admission(patient_admission: dict, admission_codes: dict):
    print('calibrating patients by admission ...')
    del_pids = []
    for pid, admissions in patient_admission.items():
        for admission in admissions:
            if admission['admission_id'] not in admission_codes:
                break
        else:
            continue
        del_pids.append(pid)
    for pid in del_pids:
        admissions = patient_admission[pid]
        for admission in admissions:
            if admission['admission_id'] in admission_codes:
                del admission_codes[admission['admission_id']]
            else:
                print('\tpatient %d have an admission %d without diagnosis' % (pid, admission['admission_id']))
        del patient_admission[pid]


def calibrate_patient_by_notes(patient_admission: dict, admission_codes: dict, patient_note: dict):
    print('calibrating patients by notes ...')
    del_pids = [pid for pid in patient_admission if pid not in patient_note]
    for pid in del_pids:
        print('\tpatient %d doesn\'t have notes' % pid)
        admissions = patient_admission[pid]
        for admission in admissions:
            del admission_codes[admission['admission_id']]
        del patient_admission[pid]
