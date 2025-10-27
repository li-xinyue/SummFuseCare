import os
from tqdm import tqdm
import shutil
#获取filelist文件

#mimic3
# root_path='F://paperCode//data//root2'
# output_path ='F://paperCode//data//root2//in-hospital-mortality'

#mimic4
root_path='G:/baseline//data//mimic4//root1//allhavenote'
output_path ='G:/baseline//data//mimic4//root1//in-hospital-mortality'


def create_demo(partition):
    output_dir = os.path.join(output_path, "demographic")

    patients = list(filter(str.isdigit, os.listdir(os.path.join(root_path, partition))))

    for patient in tqdm(patients, desc='Iterating over patients in {}'.format(partition)):
        patient_folder = os.path.join(root_path, partition, patient)
        patient_episode_files = list(filter(lambda x: x.find("episode") != -1, os.listdir(patient_folder)))

        for filename in patient_episode_files:
            names = filename.split('_')
            if (len(names) == 1):
                csv_path = os.path.join(patient_folder, filename)
                destination_file_path = os.path.join(output_dir, filename)
                shutil.copy2(csv_path, destination_file_path)
                os.rename(destination_file_path,
                          os.path.join(output_dir, patient + "_" + filename))



if __name__ == '__main__':
    create_demo("test")
    create_demo("train")


