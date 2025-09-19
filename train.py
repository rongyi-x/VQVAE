#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File ：train.py
@Date ：2024/11/28 21:44
"""
import torch
from utils import get_dataloaders, load_model, save_model
from model import VQVAE
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from config import get_config
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


def train_model(config):
    # 准备工作
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用{device}训练模型")
    writer = SummaryWriter(config['loss'])

    # 获取数据 模型 获取训练集方差用于重构loss计算
    train_dataloader, x_train_var = get_dataloaders(config)
    model = VQVAE(128, 32, 2, 512, 64, 0.25).to(device)

    # 损失函数: 这里使用自己的loss tensorboard 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], amsgrad=True)

    # 导入预训练参数
    model_path = config['model_folder'] + config['preload_model']
    initial_epoch, global_step, model, optimizer = load_model(model, optimizer, model_path)

    # 训练
    for epoch in range(initial_epoch, config['epoch']):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Processing epoch {epoch:02d}")

        for x in batch_iterator:
            x = x.to(device)

            # loss
            embedding_loss, x_hat, perplexity = model(x)
            recon_loss = torch.mean((x_hat - x) ** 2) / x_train_var.to(device)
            loss = recon_loss + embedding_loss

            # 三件套
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 后处理
            batch_iterator.set_postfix({"loss:": f"{loss.item():6.3f}"})
            writer.add_scalar('train loss', loss.item(), global_step)
            writer.flush()
            global_step += 1

        # 模型保存参数选择
        os.makedirs(config['model_folder'], exist_ok=True)
        save_model(epoch, global_step, model, optimizer, model_path)


if __name__ == '__main__':
    config = get_config()
    train_model(config)
