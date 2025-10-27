import re

from nltk.tokenize import word_tokenize
from nltk import PorterStemmer
from nltk.corpus import stopwords
import numpy as np

ps = PorterStemmer()
stopwords_set = set(stopwords.words('english'))


def encode_code(admission_codes: dict) -> (dict, dict):
    print('encoding code ...')
    code_map = dict()
    for i, (admission_id, codes) in enumerate(admission_codes.items()):
        for code in codes:
            if code not in code_map:
                code_map[code] = len(code_map) + 1

    admission_codes_encoded = {
        admission_id: [code_map[code] for code in codes]
        for admission_id, codes in admission_codes.items()
    }
    #admission_codes_encoded：包含编码后的入院代码信息，键为入院 ID，值为编码后的疾病代码列表。
    #code_map：记录了原始疾病代码与编码值之间的映射关系，用于后续可能的解码或代码查找操作。
    return admission_codes_encoded, code_map


def encode_time_duration(patient_admission: dict) -> dict:
    print('encoding time duration ...')
    patient_time_duration_encoded = dict()
    for pid, admissions in patient_admission.items():
        duration = [0]
        for i in range(1, len(admissions)):
            days = (admissions[i]['admission_time'] - admissions[i - 1]['admission_time']).days
            duration.append(days)
        patient_time_duration_encoded[pid] = duration
    return patient_time_duration_encoded


def extract_word(text: str) -> list:
    """Extract words from a text
    @param: text, str
    @param: max_len, the maximum length of text we want to extract, default None
    @return: list, words list in the text
    """
    # replace non-word-character with space
    text = re.sub(r'[^A-Za-z_]', ' ', text.strip().lower())
    # tokenize text using NLTK
    words = word_tokenize(text)
    clean_words = []
    for word in words:
        if word not in stopwords_set:
            word = ps.stem(word).lower()
            if word not in stopwords_set:
                clean_words.append(word)
    return clean_words


def encode_note_train(patient_note: dict, pids: np.ndarray, max_note_len=None) -> (dict, dict):
    print('encoding train notes ...')
    dictionary = dict()
    patient_note_encoded = dict()
    for i, pid in enumerate(pids):
        print('\r\t%d / %d' % (i + 1, len(pids)), end='')
        try:
            words = extract_word(patient_note[pid])
        except KeyError:
            # 可以在这里添加处理缺失键的逻辑
            print(f"Key {pid} not found in patient_note dictionary.")
            #删除这个序列数据
            continue
        #words = extract_word(patient_note[pid])
        note_encoded = []
        for word in words:
            if word not in dictionary:
                wid = len(dictionary) + 1
                dictionary[word] = wid
            else:
                wid = dictionary[word]
            note_encoded.append(wid)
        if max_note_len is not None:
            note_encoded = note_encoded[:max_note_len]
        patient_note_encoded[pid] = note_encoded
    print('\r\t%d / %d' % (len(pids), len(pids)))
    #patient_note_encoded：包含了编码后的患者临床笔记，键为患者ID，值为编码后的单词列表。
    #dictionary：记录了单词与编码之间的映射关系，可用于后续对其他数据集中的临床笔记进行编码或解码操作。
    return patient_note_encoded, dictionary


def encode_note_test(patient_note: dict, pids: np.ndarray, dictionary: dict, max_note_len=None) -> dict:
    print('encoding valid/test notes ...')
    patient_note_encoded = dict()
    for i, pid in enumerate(pids):
        print('\r\t%d / %d' % (i, len(pids)), end='')
        try:
            words = extract_word(patient_note[pid])
        except KeyError:
            # 可以在这里添加处理缺失键的逻辑
            print(f"Key {pid} not found in patient_note dictionary.")
            # 删除这个序列数据
            continue
        #words = extract_word(patient_note[pid])
        note_encoded = []
        for word in words:
            if word in dictionary:
                note_encoded.append(dictionary[word])
        if len(note_encoded) == 0:
            note_encoded.append(0)
        if max_note_len is not None:
            note_encoded = note_encoded[:max_note_len]
        patient_note_encoded[pid] = note_encoded
    print('\r\t%d / %d' % (len(pids), len(pids)))
    return patient_note_encoded
