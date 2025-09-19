#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File ：utils.py
@Date ：2024/11/28 21:44 
"""
import os
import torch
from torchvision.transforms import transforms
from torch.utils.data import DataLoader
from dataset import CIFAR10Dataset

def get_dataloaders(config):
    train_transforms = transforms.Compose([
        transforms.Resize((config['height'], config['width'])),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [1.0, 1.0, 1.0])
    ])

    # valid_transforms = train_transforms

    # train_dataset = torchvision.datasets.CIFAR10('./CIFAR10', True, train_transforms,
    #                                             download=True)

    train_dataset = CIFAR10Dataset('./CIFAR10/plain_text/train-00000-of-00001.parquet', train_transforms)

    # train_dataset = load_dataset('./CIFAR10/', split='train')
    print(f"训练集大小: {len(train_dataset)}")

    train_dataloader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True,
                                  pin_memory=True)


    ratio = 0.01
    print(f"正在抽样计算训练集的方差, ratio: {ratio}")
    var_dataloader = DataLoader(train_dataset, batch_size=int(len(train_dataset) * ratio), shuffle=True)
    train = next(iter(var_dataloader))
    var = torch.var(train)
    print(f"抽样个数: {len(train)}, 方差:{var}")
    return train_dataloader, var


def load_model(model, optimizer, model_path):

    if os.path.exists(model_path):
        print(f"加载预训练模型 {model_path}")
        state = torch.load(model_path)
        initial_epoch = state['epoch'] + 1
        global_step = state['global_step']
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        return initial_epoch, global_step, model, optimizer
    else:
        print(f"未找到模型, 从头开始训练")
        initial_epoch = 1
        global_step = 0
        return initial_epoch, global_step, model, optimizer


def save_model(epoch, global_step, model: torch.nn.Module, optimizer: torch.optim.Adam, model_path):
    print(f"保存模型: {model_path}")
    torch.save({
        "epoch": epoch,
        "global": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
    }, model_path)