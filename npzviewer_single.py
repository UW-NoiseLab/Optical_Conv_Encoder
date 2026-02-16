import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,          
    "axes.titlesize": 16,     # title
    "axes.labelsize": 14,     # x/y label
    "xtick.labelsize": 12,    # x tick
    "ytick.labelsize": 12,    # y tick
    "legend.fontsize": 12,    # legend
    "figure.titlesize": 16,
})
# This file is for visulization of noise resilience results.

logfile_folders = [
    '2025-12-15_01-09-23_stridem_std_ari',
    '2025-12-15_11-05-56_stride1_std_ari',
    '2025-12-15_19-50-06-stride1_std_celeba',
    '2025-12-16_04-36-41-stridem_std_celeba',

    '2026-01-12_22-15-58_arimp4_str1',
    '2026-01-13_20-02-24_celeba_str1'
]

logfile_folders = ['./logs/'+folder for folder in logfile_folders]

root = logfile_folders[-1]

mute_methods = [1, 2]

save_dir = os.path.join(f"./npzviewer/mute_m_{mute_methods}", root.split('/')[-1])
os.makedirs(save_dir, exist_ok=True)

sample_npz = np.load(
    os.path.join(os.path.join(root, 'metric_curves', 'result_dict.npz'))
)

metrics = sample_npz["metrics"]
methods = sample_npz["methods"]
num_metrics = len(metrics)
num_methods = len(methods)
cr_list = sample_npz['cr_list']

clean_metrics = sample_npz["all_metrics_list"] 
clean_metrics_std = sample_npz["all_metrics_list_std"]
colors = plt.cm.tab10(np.linspace(0, 1, num_methods))


# -------------- Plotting --------------
fig, axs = plt.subplots(num_metrics, 3, figsize=(18, 4 * num_metrics))
axs = np.array(axs)

# -------------- Plotting --------------
for mi, metric_name in enumerate(metrics):

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_title(f"{metric_name} (clean)")

    for j in range(num_methods):
        if j in mute_methods:
            continue
        ax.errorbar(
            cr_list[j],                      # x-axis (CR)
            clean_metrics[mi, j],            # y mean
            yerr=clean_metrics_std[mi, j],   # y std
            color=colors[j],
            marker="o",
            linestyle='-',
            capsize=3,
            label=methods[j]
        )

    ax.set_xlabel("Compression Ratio (CR)")
    ax.set_ylabel(metric_name)

    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()

    save_path = os.path.join(save_dir, f"{metric_name}_clean.png")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {save_path}")


print("\nDone!")
