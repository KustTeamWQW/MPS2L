import numpy as np
import random

from PIL import Image, ImageFilter
import torch
from torchvision import transforms as T
from torchvision.transforms import functional as F


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, t1, t2, label):
        for t in self.transforms:
            t1, t2, label = t(t1, t2, label)
        return t1, t2, label

# class RamdomScale

# class RandomLight


class RandomFlip(object):
    def __init__(self, flip_prob=0.5):
        self.flip_prob = flip_prob

    def __call__(self, t1, t2, label):
        if random.random() < self.flip_prob:
            t1 = F.hflip(t1)
            t2 = F.hflip(t2)
            label = F.hflip(label)

        if random.random() < self.flip_prob:
            t1 = F.vflip(t1)
            t2 = F.vflip(t2)
            label = F.vflip(label)

        return t1, t2, label

class RandomRotate(object):
    def __init__(self, rotate_prob=0.5):
        self.flip_prob = rotate_prob

    def __call__(self, t1, t2, label):
        if random.random() < self.flip_prob:
            angle = random.randint(0, 359)
            t1 = F.rotate(t1, angle)
            t2 = F.rotate(t2, angle)
            label = F.rotate(label, angle)

        return t1, t2, label

class RandomCrop(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, t1, t2, label):
        # t1 = pad_if_smaller(t1, self.size)
        # t2 = pad_if_smaller(t2, self.size)
        # label = pad_if_smaller(label, self.size, fill=255)

        crop_params = T.RandomCrop.get_params(t1, (self.size, self.size))
        t1 = F.crop(t1, *crop_params)
        t2 = F.crop(t2, *crop_params)
        label = F.crop(label, *crop_params)
        return t1, t2, label

class ScaleRandomCrop(object):
    def __init__(self, scale = 1.2):
        self.scale = scale

    def __call__(self, t1, t2, label):
        origin_size = t1.size[0]
        scale_size = int(origin_size*self.scale)
        t1 = F.resize(t1, scale_size, interpolation=T.InterpolationMode.BICUBIC)
        t2 = F.resize(t2, scale_size, interpolation=T.InterpolationMode.BICUBIC)
        label = F.resize(label, scale_size, interpolation=T.InterpolationMode.NEAREST)
        
        crop_params = T.RandomCrop.get_params(t1, (origin_size, origin_size))
        t1 = F.crop(t1, *crop_params)
        t2 = F.crop(t2, *crop_params)
        label = F.crop(label, *crop_params)
        return t1, t2, label

class RandomBlur(object):
    def __call__(self, t1, t2, label):
        radius = random.random()
        t1 = t1.filter(ImageFilter.GaussianBlur(radius=radius))
        t2 = t2.filter(ImageFilter.GaussianBlur(radius=radius)) 

        return t1, t2, label

class ToTensor(object):
    def __call__(self, t1, t2, label):
        t1 = F.to_tensor(t1)
        t2 = F.to_tensor(t2)
        label = torch.as_tensor(np.array(label), dtype=torch.int64)
        return t1, t2, label

class Normalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, t1, t2, label):
        # t1 = F.normalize(t1, mean=self.mean, std=self.std)
        t1 = F.normalize(t1, mean=self.mean[0], std=self.std[0])
        # t2 = F.normalize(t2, mean=self.mean, std=self.std)
        t2 = F.normalize(t2, mean=self.mean[1], std=self.std[1])
        label[label>0] = 1
        
        return t1, t2, label