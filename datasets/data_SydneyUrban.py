import os
import sys
import glob
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


def load_SydneyUrban_data(partition):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = BASE_DIR + '/../data'
    all_data = []
    all_label = []
    
    # path_h5py_all = list()
    # path_h5py = os.path.join(BASE_DIR, '%s*.h5' % type)
    # paths = glob.glob(path_h5py)
    # paths = glob.glob(os.path.join(DATA_DIR, 'SydneyUrban', '%s*.h5'%partition))
    paths = glob.glob(os.path.join("/home/adityak/kunal/BBDA/BFTT3D/data", 'SydneyUrban', '%s*.h5'%partition))

    for h5_name in paths:
      f = h5py.File(h5_name, mode="r")
      data = f['data'][:].astype('float32')
      label = f['label'][:].astype('int64')
      f.close()  
      all_data.append(data)
      all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_data, all_label


def translate_pointcloud(pointcloud):
    xyz1 = np.random.uniform(low=2. / 3., high=3. / 2., size=[3])
    xyz2 = np.random.uniform(low=-0.2, high=0.2, size=[3])

    translated_pointcloud = np.add(np.multiply(pointcloud, xyz1), xyz2).astype('float32')
    return translated_pointcloud


class SydneyUrban(Dataset):
    def __init__(self, num_points, partition='training'):
        self.data, self.label = load_SydneyUrban_data(partition)
        self.num_points = num_points

    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]

def load_data_c(data_path,corruption,severity):

    DATA_DIR = os.path.join(data_path, 'data_' + corruption + '_' +str(severity) + '.npy')
    # if corruption in ['occlusion']:
    #     LABEL_DIR = os.path.join(data_path, 'label_occlusion.npy')
    LABEL_DIR = os.path.join(data_path, 'label.npy')
    all_data = np.load(DATA_DIR)
    all_label = np.load(LABEL_DIR)
    return all_data, all_label



SUOD_label_dictionary = {
    '4wd': 0, 'building': 1, 'bus': 2, 'car': 3, 'pedestrian': 4, 'pillar': 5, 'pole': 6,
    'traffic_lights': 7, 'traffic_sign': 8, 'tree': 9, 'truck': 10, 'trunk': 11, 'ute': 12, 'van': 13
}

class SydneyUrbanNPY(Dataset):
    def __init__(self, num_points=1024, partition='training'):
        self.data, self.label = load_SydneyUrban_data_correct(num_points=num_points, partition=partition)
        self.num_points = num_points

    def __getitem__(self, idx):
        # returns ONE sample: (1024,3) and scalar label
        pc = self.data[idx][:self.num_points]
        y = self.label[idx]
        return torch.from_numpy(pc).float(), torch.tensor(y).long()

    def __len__(self):
        return self.data.shape[0]

def load_SydneyUrban_data_correct(num_points, partition):
    mode=partition
    npy_dir = "/home/adityak/kunal/BBDA/BFTT3D/data/SydneyUrban"

    input_path = os.path.join(npy_dir, mode, '*_pts.npy')
    
    ORIG_NUM_LOCAL = 1024  # fixed size for stacking
    
    # voxels_list = []
    label_list = []
    pcs_list = []
    for npy_f in glob.iglob(input_path):
        # extract the label from path+file_name: e.g.`./voxel_npy/pillar.2.3582_12.npy`
        file_name = npy_f.split('/')[-1]
        label = SUOD_label_dictionary[file_name.split('.')[0]]
        label_list.append(label)


        pc = np.load(npy_f).astype(np.float32)
        if pc.ndim != 2 or pc.shape[1] < 3:
            raise ValueError(f"Bad point cloud shape in {file_name}: {pc.shape} (expected [N,>=3])")

        pc = pc[:, :3]  # xyz only
        n = pc.shape[0]

        # Make every sample exactly ORIG_NUM_LOCAL points
        if n >= ORIG_NUM_LOCAL:
            idx = np.random.choice(n, ORIG_NUM_LOCAL, replace=False)
            pc = pc[idx]
        else:
            # pad by repeating points (or use replace=True sampling)
            idx = np.random.choice(n, ORIG_NUM_LOCAL - n, replace=True)
            pc = np.concatenate([pc, pc[idx]], axis=0)

        pcs_list.append(pc)



    data = np.stack(pcs_list, axis=0)              # (B, N, 3)  # (B, 1024, 3)
    labels = np.asarray(label_list, dtype=np.int64)  # (B,)

    return data, labels

def load_h5(h5_name):
    f = h5py.File(h5_name, 'r')
    data = f['data'][:].astype('float32')
    label = f['label'][:].astype('int64')
    f.close()
    return data, label
    

    
        
class SydneyUrbanC(Dataset):
    def __init__(self, num_points=1024, split='test', test_data_path="/home/adityak/kunal/BBDA/BFTT3D/data/SydneyUrban_corruption/", train_data_path="./data/SydneyUrban_corruption/", corruption="uniform", severity=5):
        self.corruption = corruption
        self.severity = severity
        self.data_path = {
            "test":  test_data_path,
            "train": train_data_path
        }[split]
        self.data, self.label = load_data_c(self.data_path, self.corruption, self.severity)
        self.num_points = num_points

        
        # h5_path = os.path.join(self.data_path, self.corruption + '_' +str(self.severity-1) + '.h5')
        # self.data, self.label = load_h5(h5_path)


    def __getitem__(self, item):
        pointcloud = self.data[item][:self.num_points]
        label = self.label[item]
        return pointcloud, label

    def __len__(self):
        return self.data.shape[0]



# class ModelNetC(Dataset):
#     def __init__(self, num_points=1024, split='test'):
#         h5_path = os.path.join(DATA_DIR, split + '.h5')
#         self.data, self.label = load_h5(h5_path)

#     def __getitem__(self, item):
#         pointcloud = self.data[item][:self.num_points]
#         label = self.label[item]
#         return pointcloud, label

#     def __len__(self):
#         return self.data.shape[0]