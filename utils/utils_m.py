from __future__ import absolute_import
from __future__ import print_function

from . import common_utils
import numpy as np
import os


def load_data(reader, discretizer, normalizer, small_part=False, return_names=False):
    N = reader.get_number_of_examples()
    if small_part:
        N = 1000
        #N = 10368
        #N = 6912
        #N = 3456
        #N = 1382

    ret = common_utils.read_chunk(reader, N)
    data = ret["X"]
    ts = ret["t"]
    labels = ret["y"]
    names = ret["name"]
    data = [discretizer.transform(X, end=t)[0] for (X, t) in zip(data, ts)]
    if normalizer is not None:
        data = [normalizer.transform(X) for X in data]
    whole_data = (np.array(data), labels)
    if not return_names:
        return whole_data
    return {"data": whole_data, "names": names}


def load_note_data(raw, note_x, note_len, tf_idf_weight):
    datas=raw["data"]
    names = raw["names"]

    new_datas=[]
    new_names=[]
    xs=[]
    ys=[]
    note_xs=[]
    note_lens=[]
    note_weights=[]


    i = 0
    k = 0
    while i < len(names):
        name = names[i]
        note_id = name.split("_")[0] + "_" + name.split("_")[1]

        xs.append(datas[0][i])
        ys.append(datas[1][i])
        note_xs = [note_x]
        note_lens = []
        note_weights = []



def save_results(names, pred, y_true, path):
    common_utils.create_directory(os.path.dirname(path))
    with open(path, 'w') as f:
        f.write("stay,prediction,y_true\n")
        for (name, x, y) in zip(names, pred, y_true):
            f.write("{},{:.6f},{}\n".format(name, x, y))
