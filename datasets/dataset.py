from PIL import Image
import torch
import os
from torch.utils.data import Dataset

class DataSet(Dataset):
    def __init__(self, datas_path, transform=None, prefix_dir=None):
        self.datas_path = datas_path
        self.transform = transform
        self.prefix_dir = prefix_dir

    def __len__(self):
        return len(self.datas_path)

    def __getitem__(self, item):
        data_path = self.datas_path[item].split(' ')

        t1 = Image.open(os.path.join(self.prefix_dir, data_path[0]))
        t2 = Image.open(os.path.join(self.prefix_dir, data_path[1]))
        label = Image.open(os.path.join(self.prefix_dir, data_path[2]))

        if self.transform is not None:
            t1,t2,label = self.transform(t1,t2,label)
            label[label>0] = 1
            # label = label // 255

        return t1,t2,label

    @staticmethod
    def collate_fn(batch):
        # 官方实现的default_collate可以参考
        # https://github.com/pytorch/pytorch/blob/67b7e751e6b5931a9f45274653f4f653a4e6cdf6/torch/utils/data/_utils/collate.py
        t1,t2,labels = tuple(zip(*batch))

        t1 = torch.stack(t1, dim=0)
        t2 = torch.stack(t2, dim=0)
        labels = torch.stack(labels, dim=0)

        return t1,t2,labels


class ContraDataset(Dataset):
    def __init__(self, datas_path, transform=None, prefix_dir=None):
        self.datas_path = datas_path
        self.transform = transform
        self.prefix_dir = prefix_dir

    def __len__(self):
        return len(self.datas_path)

    def __getitem__(self, item):
        data_path = self.datas_path[item].split(' ')

        t1 = Image.open(os.path.join(self.prefix_dir, data_path[0]))
        t2 = Image.open(os.path.join(self.prefix_dir, data_path[1]))
        label = Image.open(os.path.join(self.prefix_dir, data_path[2]))

        if self.transform is not None:
            t1v1, t2v1, _ = self.transform(t1,t2,label)
            t1v2, t2v2, _ = self.transform(t1,t2,label)
        return t1v1, t1v2, t2v1, t2v2

    @staticmethod
    def collate_fn(batch):
        # 官方实现的default_collate可以参考
        # https://github.com/pytorch/pytorch/blob/67b7e751e6b5931a9f45274653f4f653a4e6cdf6/torch/utils/data/_utils/collate.py
        t1v1, t1v2, t2v1, t2v2 = tuple(zip(*batch))

        t1v1 = torch.stack(t1v1, dim=0)
        t1v2 = torch.stack(t1v2, dim=0)
        t2v1 = torch.stack(t2v1, dim=0)
        t2v2 = torch.stack(t2v2, dim=0)

        return t1v1, t1v2, t2v1, t2v2