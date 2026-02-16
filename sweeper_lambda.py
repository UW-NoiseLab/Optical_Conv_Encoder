import torch
from Dataset import get_dataset
from omegaconf import OmegaConf
from ConfigClasses import Config
from main import forward_and_recon
import os, time
import numpy as np
import matplotlib.pyplot as plt
import multiprocessing as mp
from main_parallel import multi_methods_parallel
from copy import deepcopy

# Please refer sweeper_lambda_savesubplots.py for TV sweep with plots saved in one single file.
# This file is to run the sweeper without plotting, saving results in different folders.

if __name__ == "__main__":


    mp.set_start_method('spawn', force=True)
    # log_10_lambdas = range(-10, 10, 1)
    log_10_lambdas = range(-10, 10, 1)

    os.makedirs('logs', exist_ok=True)
    verbose = False

    # For ariamp4 dataset, 256x256 images
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    father_output_dir = os.path.join('logs', timestamp + 'ariamp4')

    for log_10_lambda in log_10_lambdas:
        output_dir = os.path.join(father_output_dir, f"lambda:1e{log_10_lambda}")
        os.makedirs(output_dir, exist_ok=True)
        base_cfg = OmegaConf.structured(Config())
        base_cfg.ds_config.name = "ariamp4"
        # base_cfg.tv_config.iters = 5
        base_cfg.tv_config.tv_lambda = 10**log_10_lambda
        multi_methods_parallel(base_cfg, output_dir, verbose)



    # For celeba_hq dataset
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    father_output_dir = os.path.join('logs', timestamp + 'celeba_hq')

    for log_10_lambda in log_10_lambdas:
        output_dir = os.path.join(father_output_dir, f"lambda:1e{log_10_lambda}")
        os.makedirs(output_dir, exist_ok=True)
        base_cfg = OmegaConf.structured(Config())
        base_cfg.ds_config.name = "celeba_hq"
        # base_cfg.tv_config.iters = 5
        base_cfg.tv_config.tv_lambda = 10**log_10_lambda

        multi_methods_parallel(base_cfg, output_dir, verbose)


