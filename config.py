#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@File ：config.py
@Date ：2024/11/28 21:46 
"""
def get_config():
    return {
        "height": 128,
        "width": 128,
        "batch_size": 64,
        "loss": "./loss/",
        "lr": 3e-4,
        "model_folder": "./weights/",
        "preload_model": "VQVAE.pt",
        "epoch": 200,

    }







