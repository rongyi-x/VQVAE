#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File ：model.py
@Date ：2024/11/28 15:25
参考代码：https://github.com/MishaLaskin/vqvae
"""
import torch
import torch.nn as nn
import math

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class VectorQuantizer(nn.Module):
    """
    VQ-VAE的bottleneck部分
    """
    def __init__(self, num_emb, emb_dim, beta):
        super(VectorQuantizer, self).__init__()
        self.num_emb = num_emb
        self.emb_dim = emb_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.num_emb, self.emb_dim)
        # 均匀分布初始化嵌入层权重
        self.embedding.weight.data.uniform_(-1.0 / self.num_emb, 1.0 / self.num_emb)

    def forward(self, z: torch.Tensor):
        # (batch, channel, height, width) -> (batch, height, width, channel) and flatten
        z = z.permute(0, 2, 3, 1).contiguous()
        # (b*h*w, channel) -> (-1, emb_dim)
        z_flattened = z.view(-1, self.emb_dim)

        # z和嵌入层权重参数的距离
        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight ** 2, dim=1) - 2 * \
            torch.matmul(z_flattened, self.embedding.weight.t())

        # 找到最接近的下标 (-1, num_emb) -> (index, 1) 行
        min_encoding_indices = torch.argmin(d, dim=1).unsqueeze(1)
        min_encodings = torch.zeros(min_encoding_indices.shape[0], self.num_emb).to(device)
        # dim index src one-hot编码
        min_encodings.scatter_(1, min_encoding_indices, 1)

        # (-1, num_emb) -> (-1, emb_dim) -> (batch, height, width, channel)
        z_q = torch.matmul(min_encodings, self.embedding.weight).view(z.shape)

        # loss 分别将z_q和z看成常数: 让z去学习z_q, 让z_q等待z的学习 * beta
        loss = torch.mean((z_q.detach() - z) ** 2) + self.beta * torch.mean((z_q - z.detach()) ** 2)

        # 梯度复制 计算z_q和z的差异作为一个常数不参与求导 Why: z_q是由argmin函数得到, 此函数无法求导
        z_q = z + (z_q - z).detach()

        # perplexity 困惑度越小越好
        e_mean = torch.mean(min_encodings, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        # (batch, height, width, channel) -> (batch, channel, height, width)
        z_q = z_q.permute(0, 3, 1, 2)

        return loss, z_q, perplexity, min_encodings, min_encoding_indices


class ResidualLayer(nn.Module):
    def __init__(self, in_dim, h_dim, res_h_dim):
        """
        in_dim: 输入维度
        h_dim: 隐藏层维度
        res_h_dim: residual block 隐藏层维度
        """
        super(ResidualLayer, self).__init__()
        self.in_dim = in_dim
        self.h_dim = h_dim
        self.res_h_dim = res_h_dim

        self.res_block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(self.in_dim, self.res_h_dim, kernel_size=3, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(self.res_h_dim, self.h_dim, kernel_size=3, padding=1, bias=False)
        )

    def forward(self, x):
        x = x + self.res_block(x)
        return x


class ResidualStack(nn.Module):
    def __init__(self, in_dim, h_dim, res_h_dim, n_res_layers):
        super(ResidualStack, self).__init__()
        self.n_res_layers = n_res_layers
        self.stack = nn.ModuleList([ResidualLayer(in_dim, h_dim, res_h_dim)] * n_res_layers)

    def forward(self, x):
        for layer in self.stack:
            x = layer(x)
        x = torch.relu(x)
        return x


class Encoder(nn.Module):
    def __init__(self, in_dim: int, h_dim: int, res_h_dim, n_res_layers):
        super(Encoder, self).__init__()
        # (Height + 2*p - k) /2 +1
        self.encoder = nn.Sequential(
            nn.Conv2d(in_dim, h_dim // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(h_dim // 2, h_dim, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(h_dim, h_dim, kernel_size=3, padding=1),
            ResidualStack(h_dim, h_dim, res_h_dim, n_res_layers)
        )

    def forward(self, x):
        return self.encoder(x)

class Decoder(nn.Module):
    def __init__(self, in_dim, h_dim, res_h_dim, n_res_layers):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            # (Height - 1) * s -2*p + k = Height
            nn.ConvTranspose2d(in_dim, h_dim, kernel_size=3, padding=1),
            ResidualStack(h_dim, h_dim, res_h_dim, n_res_layers),
            nn.ConvTranspose2d(h_dim, h_dim // 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(h_dim // 2, 3, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, x):
        return self.decoder(x)


class VQVAE(nn.Module):
    def __init__(self, h_dim, res_h_dim, n_res_layers, num_emb, emb_dim, beta,
                 save_img_embedding_map=False):
        super(VQVAE, self).__init__()
        self.encoder = Encoder(3, h_dim, res_h_dim, n_res_layers)
        self.pre_quantization_conv = nn.Conv2d(h_dim, emb_dim, kernel_size=1)
        self.vector_quantization = VectorQuantizer(num_emb, emb_dim, beta)
        self.decoder = Decoder(emb_dim, h_dim, n_res_layers, res_h_dim)

        if save_img_embedding_map:
            self.img_to_embedding_map = {i: [] for i in range(num_emb)}
        else:
            self.img_to_embedding_map = None


    def forward(self, x, verbose=False):
        z_e = self.encoder(x)
        z_e = self.pre_quantization_conv(z_e)

        embedding_loss, z_q, perplexity, _, _ = self.vector_quantization(z_e)
        x_hat = self.decoder(z_q)

        if verbose:
            print("original data shape:", x.shape)
            print("encoded data shape:", z_e.shape)
            print("recon data shape:", x_hat.shape)
            assert False
        return embedding_loss, x_hat, perplexity



