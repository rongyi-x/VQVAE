#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File ：dataset.py
@Date ：2024/11/29 14:51 
"""
import pyarrow.parquet as pq
from torch.utils.data import Dataset
from io import BytesIO
from PIL import Image


class CIFAR10Dataset(Dataset):
    def __init__(self, image_dir, transforms=None):
        super(CIFAR10Dataset, self).__init__()
        self.image_dir = image_dir
        self.transforms = transforms
        parquet_file = pq.ParquetFile(self.image_dir)
        self.data = parquet_file.read().to_pandas()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        my_data = BytesIO(self.data.iloc[item]['img']['bytes'])
        my_data = Image.open(my_data)
        if self.transforms:
            my_data = self.transforms(my_data)

        return my_data


