import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from ConfigClasses import Config
from main_parallel import multi_methods_parallel, multi_methods_parallel_stride1
from copy import deepcopy

def run_tv_sweep(dataset_name, verbose=True):
    """Run TV sweep for a dataset and generate plots"""
    # log_10_lambdas = list(range(-3, 4, 1))  # [-1, 0]
    log_10_lambdas = list(range(-7, 4, 2)) 
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    father_output_dir = os.path.join('logs', f"{timestamp}_{dataset_name}")
    os.makedirs(father_output_dir, exist_ok=True)

    print(f"Running TV sweep for {dataset_name} ...")
    results_dict = {}

    # ---------------- Run experiments ----------------
    for log_10_lambda in log_10_lambdas:
        output_dir = os.path.join(father_output_dir, f"lambda_1e{log_10_lambda}")
        os.makedirs(output_dir, exist_ok=True)
        cfg = OmegaConf.structured(Config())
        cfg.ds_config.name = dataset_name
        cfg.tv_config.tv_lambda = 10 ** log_10_lambda
        ##
        # cfg.tv_config.iters = 5
        # Here you can choose which function to use:
        #   1. multi_methods_parallel: original version
        #   2. multi_methods_parallel_stride1: modified version with stride=1 and binning=(m,m)
        ############################################################
        # result = multi_methods_parallel(cfg, output_dir, verbose)
        result = multi_methods_parallel_stride1(cfg, output_dir, verbose)
        results_dict[log_10_lambda] = result

    print(f"{dataset_name} sweep done. Generating plots...")

    # ---------------- Plotting section ----------------
    metrics = results_dict[list(results_dict.keys())[0]]["metrics"]
    init_log = list(results_dict.keys())[0]
    init_result = results_dict[init_log]
    cr_list = np.array(init_result["cr_list"], dtype=object)
    method_names = init_result["methods"]
    num_methods = len(method_names)
    num_metrics = len(metrics)
    colors = plt.cm.tab10(np.linspace(0, 1, num_methods))
    sorted_lambdas = sorted(results_dict.keys())

    rows, cols = int(np.ceil(num_metrics / 2)), 2
    fig, axs = plt.subplots(rows, cols, figsize=(10, 15))
    axs = axs.flatten()

    lines = []
    for i, metric_name in enumerate(metrics):
        ax = axs[i]
        ax.set_title(metric_name)
        ax.set_xlabel("cr_list")
        ax.set_ylabel(metric_name)
        ax.grid(True, linestyle="--", alpha=0.4)

        metric_data = np.array(init_result["all_metrics_list"][i])  # [num_methods, len(m_list)]

        method_lines = []
        for j in range(num_methods):
            (line,) = ax.plot(
                cr_list[j], metric_data[j],
                color=colors[j], label=method_names[j], marker="o"
            )
            method_lines.append(line)
        lines.append(method_lines)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.04), frameon=False, fontsize=12)

    save_dir = os.path.join(father_output_dir, "frames")
    os.makedirs(save_dir, exist_ok=True)

    # ---------------- Frame generation ----------------
    for frame_idx, log_val in enumerate(sorted_lambdas):
        result = results_dict[log_val]
        all_metrics_list = np.array(result["all_metrics_list"])  # [len(metrics), num_methods, len(m_list)]

        for i in range(num_metrics):
            ax = axs[i]
            for j in range(num_methods):
                lines[i][j].set_ydata(all_metrics_list[i, j])
            ax.relim()
            ax.autoscale_view()

        fig.suptitle(f"{dataset_name}: log10(lambda) = {log_val}", fontsize=18)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        save_path = os.path.join(save_dir, f"lambda_1e{log_val}.png")
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved frame: {save_path}")
        time.sleep(0.5)

    plt.close(fig)
    print(f"All frames saved to: {save_dir}")

    return father_output_dir


if __name__ == "__main__":
    datasets = ["ariamp4"]
    for ds in datasets:
        try:
            run_tv_sweep(ds, verbose=False)
        except Exception as e:
            print(f"❌ Error on {ds}: {e}")
