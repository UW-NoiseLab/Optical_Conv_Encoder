import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from ConfigClasses import Config
from main_parallel import multi_methods_parallel, multi_methods_parallel_stride1
from copy import deepcopy
from functools import partial as bind

def run_tv_sweep_noise_resilience(dataset_name, verbose=True):
    """Run TV sweep for a dataset and generate plots"""

    snr_list = [0.5, 2, 8, 32, 128, 512, 2048]
    num_noise_trials = 3
    num_iterations = 1000

    # m_list, seed_list, skip_25_35  of the main_parallel function 
    m_list = np.arange(start=2, stop=13, step=4)
    seed_list = [1,2,3]
    skip_25_35=True

    main_parallel = bind(multi_methods_parallel_stride1, m_list=m_list, seed_list=seed_list, skip_25_35=skip_25_35)


    # log_10_lambdas = list(range(-3, 4, 1))  # [-1, 0]
    log_10_lambdas = list(range(-2, -1, 1)) # I only scan single lambda for now
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    father_output_dir = os.path.join('logs', f"{timestamp}_{dataset_name}")
    os.makedirs(father_output_dir, exist_ok=True)

    print(f"Running TV sweep for {dataset_name} ...")
    

    # ---------------- Run experiments without noise----------------
    
    results_dict = {}
    for log_10_lambda in log_10_lambdas:
        output_dir = os.path.join(father_output_dir, f"lambda_1e{log_10_lambda}")
        os.makedirs(output_dir, exist_ok=True)
        cfg = OmegaConf.structured(Config())
        cfg.ds_config.name = dataset_name
        cfg.tv_config.tv_lambda = 10 ** log_10_lambda
        cfg.tv_config.iters = num_iterations
        # Here you can choose which function to use:
        #   1. multi_methods_parallel: original version
        #   2. multi_methods_parallel_stride1: modified version with stride=1 and binning=(m,m)
        ############################################################
        result = main_parallel(base_cfg=cfg, output_dir=output_dir, verbose=verbose)

        results_dict[log_10_lambda] = result

    # # ---------------- Run experiments without noise----------------
    
    results_dict_noised = {}

    for log_10_lambda in log_10_lambdas:
        results_dict_noised[log_10_lambda] = {}

        for snr in snr_list:
            trial_results = []

            for trial in range(num_noise_trials):

                torch.manual_seed(trial)

                output_dir = os.path.join(
                    father_output_dir,
                    f"lambda_1e{log_10_lambda}_snr{snr}_seed{trial}"
                )
                os.makedirs(output_dir, exist_ok=True)

                cfg = OmegaConf.structured(Config())
                cfg.ds_config.name = dataset_name
                cfg.tv_config.tv_lambda = 10 ** log_10_lambda

                cfg.forward_config.forward_params["photons_per_unit"] = snr
                cfg.forward_config.forward_params["seed"] = trial
                cfg.tv_config.iters = num_iterations

                result = main_parallel(base_cfg=cfg, output_dir=output_dir, verbose=verbose)
                trial_results.append(result)

            noisy_metrics_trials = np.array(
                [np.array(t["all_metrics_list"]) for t in trial_results]
            )

            results_dict_noised[log_10_lambda][snr] = {
                "trials": trial_results,
                "mean": noisy_metrics_trials.mean(axis=0),
                "std": noisy_metrics_trials.std(axis=0),
            }




    print(f"{dataset_name} sweep done. Generating plots...")
    # ---------------------- Extract shared meta info ----------------------
    metrics = results_dict[list(results_dict.keys())[0]]["metrics"]
    method_names = results_dict[list(results_dict.keys())[0]]["methods"]
    num_methods = len(method_names)
    num_metrics = len(metrics)
    sorted_lambdas = sorted(results_dict.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, num_methods))

    save_dir = os.path.join(father_output_dir, "frames_noise_resilience")
    os.makedirs(save_dir, exist_ok=True)

    # ====================== Noise Resilience Analysis ======================
    # We plot:
    #   for each metric:
    #       1. clean curves  (multi-method)
    #       2. noised curves
    #       3. delta curves: (noised - clean)

    rows, cols = num_metrics, 3  # clean | noisy | delta
    fig, axs = plt.subplots(rows, cols, figsize=(18, 5 * num_metrics))
    axs = np.array(axs)
    plot_snr = snr_list[0]

    for frame_idx, log_val in enumerate(sorted_lambdas):
        clean_res = results_dict[log_val]
        clean_metrics = np.array(clean_res["all_metrics_list"])  # [metric, method, m_list]

        noisy_mean = results_dict_noised[log_val][plot_snr]["mean"]
        noisy_std  = results_dict_noised[log_val][plot_snr]["std"]

        noisy_mean = noisy_metrics_trials.mean(axis=0)  # same shape as clean_metrics
        noisy_std  = noisy_metrics_trials.std(axis=0)

        # delta = noisy_mean - clean
        delta_mean = noisy_mean - clean_metrics
        delta_std  = noisy_std

        cr_list = np.array(clean_res["cr_list"], dtype=object)

        # ---------------------- Plotting ----------------------
        for mi, metric_name in enumerate(metrics):

            # ---------------------- Clean ----------------------
            ax_clean = axs[mi, 0]
            ax_clean.clear()
            ax_clean.set_title(f"{metric_name} (clean)")
            ax_clean.set_xlabel("cr_list")
            ax_clean.set_ylabel(metric_name)
            ax_clean.grid(True, linestyle="--", alpha=0.4)

            for j in range(num_methods):
                ax_clean.plot(
                    cr_list[j],
                    clean_metrics[mi, j],
                    color=colors[j],
                    marker="o",
                    label=method_names[j],
                )
            if mi == 0:
                ax_clean.legend()

            # ---------------------- Noisy (mean ± std) ----------------------
            ax_noisy = axs[mi, 1]
            ax_noisy.clear()
            ax_noisy.set_title(f"{metric_name} (noisy mean ± std)")
            ax_noisy.set_xlabel("cr_list")
            ax_noisy.set_ylabel(metric_name)
            ax_noisy.grid(True, linestyle="--", alpha=0.4)

            for j in range(num_methods):
                ax_noisy.errorbar(
                    cr_list[j],
                    noisy_mean[mi, j],
                    yerr=noisy_std[mi, j],
                    color=colors[j],
                    marker="o",
                    capsize=3,
                )

            # ---------------------- Δ difference (mean ± std) ----------------------
            ax_delta = axs[mi, 2]
            ax_delta.clear()
            ax_delta.set_title(f"{metric_name} (Δ = noisy - clean)")
            ax_delta.set_xlabel("cr_list")
            ax_delta.set_ylabel("Δ")
            ax_delta.grid(True, linestyle="--", alpha=0.4)

            for j in range(num_methods):
                ax_delta.errorbar(
                    cr_list[j],
                    delta_mean[mi, j],
                    yerr=delta_std[mi, j],
                    color=colors[j],
                    marker="o",
                    capsize=3,
                )

        fig.suptitle(f"{dataset_name}: log10(lambda) = {log_val}", fontsize=20)
        fig.tight_layout(rect=[0, 0, 1, 0.97])

        # Save frame
        save_path = os.path.join(save_dir, f"noise_resilience_lambda_1e{log_val}.png")
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved noise resilience frame: {save_path}")

    plt.close(fig)
    print(f"🎉 Noise resilience comparison frames saved to: {save_dir}")


# for snr in snr_list:
#     noisy_mean = results_dict_noised[log_val][snr]["mean"]
#     noisy_std  = results_dict_noised[log_val][snr]["std"]

#     ax_noisy.errorbar(
#         cr_list[j],
#         noisy_mean[mi, j],
#         yerr=noisy_std[mi, j],
#         label=f"SNR={snr}",
#         marker="o",
#         capsize=3,
#     )


if __name__ == "__main__":
    # datasets = ["ariamp4", "celeba_hq"]
    datasets = ["ariamp4"]
    for ds in datasets:
        
        run_tv_sweep_noise_resilience(ds, verbose=False)
        



