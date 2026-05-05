import os
import torch
from datasets import transforms as T

from collections import defaultdict
norm = defaultdict(lambda: {
                        't1':{
                            'mean':[0.5, 0.5, 0.5],
                            'std':[0.5, 0.5, 0.5]
                        },
                        't2':{
                            'mean':[0.5, 0.5, 0.5],
                            'std':[0.5, 0.5, 0.5]
                        },
                    })
# norm['levir'] = {
#     't1':{
#         'mean':[0.5, 0.5, 0.5],
#         'std':[0.5, 0.5, 0.5]
#     },
#     't2':{
#         'mean':[0.5, 0.5, 0.5],
#         'std':[0.5, 0.5, 0.5]
#     },
# }


# data_path = {
#     'levir': '../dataset/levir',
#     'egy': '../dataset/egy',
#     'dsifn': '../dataset/dsifn',
#     's2looking': '../dataset/s2looking',
# }

data_path = {
    'levir': '../dataset/levir',
    'egy': '../dataset/egy',
    'dsifn': '../dataset/dsifn',
    's2looking': '../dataset/s2looking',
}

def get_dataloader(data_name, type, batch_size, num_workers):
    transforms = {
        'train': T.Compose([
            T.RandomFlip(),
            T.ScaleRandomCrop(),
            T.RandomBlur(),
            T.ToTensor(),
            T.Normalize(mean=[norm[data_name]['t1']['mean'],norm[data_name]['t2']['mean']], std=[norm[data_name]['t1']['std'],norm[data_name]['t2']['std']])
        ]),
        'val':T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[norm[data_name]['t1']['mean'],norm[data_name]['t2']['mean']], std=[norm[data_name]['t1']['std'],norm[data_name]['t2']['std']])
        ]),
        'all-train': T.Compose([
            T.RandomFlip(),
            T.ScaleRandomCrop(),
            T.RandomBlur(),
            T.ToTensor(),
            T.Normalize(mean=[norm[data_name]['t1']['mean'],norm[data_name]['t2']['mean']], std=[norm[data_name]['t1']['std'],norm[data_name]['t2']['std']])
        ]),
        'all-val': T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[norm[data_name]['t1']['mean'],norm[data_name]['t2']['mean']], std=[norm[data_name]['t1']['std'],norm[data_name]['t2']['std']])
        ]),
    }

    from .dataset import DataSet

    with open(os.path.join(data_path[data_name],type)+'.txt', 'r') as file:
        data_paths = [line.strip() for line in file.readlines()]
    if type not in transforms:
        type = type.split('_')[0]
    dataset = DataSet(data_paths, transforms[type], data_path[data_name])

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle = True,
        num_workers=num_workers if batch_size>num_workers else batch_size,
        pin_memory=True,
        drop_last=True if type=='train' else False,
    ) 

    return data_loader


def contra_get_dataloader(data_name, type, batch_size, num_workers):
    transforms = {
        'all-train': T.Compose([
            T.RandomFlip(),
            T.ScaleRandomCrop(),
            T.RandomBlur(),
            T.ToTensor(),
            T.Normalize(mean=[norm[data_name]['t1']['mean'],norm[data_name]['t2']['mean']], std=[norm[data_name]['t1']['std'],norm[data_name]['t2']['std']])
        ]),
        'all-val': T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[norm[data_name]['t1']['mean'],norm[data_name]['t2']['mean']], std=[norm[data_name]['t1']['std'],norm[data_name]['t2']['std']])
        ]),
    }

    from .dataset import ContraDataset

    with open(os.path.join(data_path[data_name],type)+'.txt', 'r') as file:
        data_paths = [line.strip() for line in file.readlines()]
    if type not in transforms:
        type = type.split('_')[0]
    dataset = ContraDataset(data_paths, transforms[type], data_path[data_name])

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle = True,
        num_workers=num_workers if batch_size>num_workers else batch_size,
        pin_memory=True,
        drop_last=True if type=='train' else False,
    ) 

    return data_loader



