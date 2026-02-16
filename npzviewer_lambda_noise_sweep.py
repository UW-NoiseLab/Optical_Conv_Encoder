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
# ---------- Config ----------
root = "./logs/2025-12-17_13-27-51_ariamp4_lam_sweep"
snr = "snr4"   # noisy subfolder name
# ---------- Visulizing ----------
mute_methods = [1, 2]
save_dir = os.path.join(root, "replot_noise_resilience_logviewer")
save_dir = save_dir.replace('./logs/', './sweep_lambda_visulize/mute_m_' + str(mute_methods) + '/')
os.makedirs(save_dir, exist_ok=True)

# Find all clean/noisy λ folders
clean_dict = {}
noisy_dict = {}

for d in os.listdir(root):
    full = os.path.join(root, d)
    if not os.path.isdir(full):
        continue
    if "lambda" in d:
        if snr in d:
            # noisy
            log_val = d.split("lambda_1e")[1].split(f"_{snr}")[0]
            noisy_dict.setdefault(log_val, []).append(
                os.path.join(full, "metric_curves")
            )
        else:
            # clean
            log_val = d.split("lambda_1e")[1]
            clean_dict[log_val] = os.path.join(full, "metric_curves")


print("Clean λ:", clean_dict.keys())
print("Noisy λ:", noisy_dict.keys())


# read meta info from any of the npz file
any_key = list(clean_dict.keys())[0]
sample_npz = np.load(
    os.path.join(clean_dict[any_key], 'result_dict.npz')
)

metrics = sample_npz["metrics"]
methods = sample_npz["methods"]
num_metrics = len(metrics)
num_methods = len(methods)

colors = plt.cm.tab10(np.linspace(0, 1, num_methods))

for log_val in sorted(clean_dict.keys()):
    clean_dir = clean_dict[log_val]

    # -------------- Clean metrics --------------
    clean_npz_path = os.path.join(clean_dir, 'result_dict.npz')
    clean_npz = np.load(clean_npz_path)
    clean_metrics = clean_npz["all_metrics_list"]       # [metric, method, m_list]
    clean_metrics_std = clean_npz["all_metrics_list_std"]
    cr_list = clean_npz["cr_list"]

    # -------------- Noisy metrics (multiple trials) --------------
    noisy_trials = []
    for noisy_dir in noisy_dict.get(log_val, []):
        for fname in os.listdir(noisy_dir):
            if fname.endswith(".npz"):
                npz = np.load(os.path.join(noisy_dir, fname))
                noisy_trials.append(npz["all_metrics_list"])
    noisy_trials = np.array(noisy_trials)   # [num_trials, metric, method, m_list]

    has_noisy = len(noisy_trials) > 0

    noisy_mean = noisy_trials.mean(axis=0)
    noisy_std  = noisy_trials.std(axis=0)

    delta_mean = noisy_mean - clean_metrics
    delta_std  = noisy_std

    # -------------- Plotting --------------
    if has_noisy:
        fig, axs = plt.subplots(num_metrics, 3, figsize=(18, 4 * num_metrics))
        axs = np.array(axs)

        for mi, metric_name in enumerate(metrics):
            # ---- clean ----
            ax = axs[mi, 0]
            ax.set_title(f"{metric_name} (clean)")
            for j in range(num_methods):
                if j in mute_methods:
                    continue
                ax.plot(cr_list[j], clean_metrics[mi, j],
                        color=colors[j], marker="o", label=methods[j])
            if mi == 0:
                ax.legend()
            ax.grid(True, ls="--", alpha=0.4)

            # ---- noisy mean±std ----
            ax = axs[mi, 1]
            ax.set_title(f"{metric_name} (noisy mean ± std)")
            for j in range(num_methods):
                if j in mute_methods:
                    continue
                ax.errorbar(
                    cr_list[j], noisy_mean[mi, j],
                    yerr=noisy_std[mi, j],
                    color=colors[j], marker="o", capsize=3
                )
            ax.grid(True, ls="--", alpha=0.4)

            # ---- delta ----
            ax = axs[mi, 2]
            ax.set_title(f"{metric_name} (Δ = noisy - clean)")
            for j in range(num_methods):
                if j in mute_methods:
                    continue
                ax.errorbar(
                    cr_list[j], delta_mean[mi, j],
                    yerr=delta_std[mi, j],
                    color=colors[j], marker="o", capsize=3
                )
            ax.grid(True, ls="--", alpha=0.4)

    else:
        # ===== clean-only plotting (newly added) =====
        fig, axs = plt.subplots(num_metrics, 1, figsize=(6, 4 * num_metrics))
        axs = np.atleast_1d(axs)

        for mi, metric_name in enumerate(metrics):
            ax = axs[mi]
            ax.set_title(f"{metric_name} (clean)")

            for j in range(num_methods):
                if j in mute_methods:
                    continue
                ax.errorbar(
                    cr_list[j],
                    clean_metrics[mi, j],
                    yerr=clean_metrics_std[mi, j],
                    color=colors[j],
                    marker="o",
                    capsize=3,
                    label=methods[j]
                )

            if mi == 0:
                ax.legend()
            ax.grid(True, ls="--", alpha=0.4)

    fig.suptitle(f"log10(lambda) = {log_val}", fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    save_path = os.path.join(save_dir, f"lambda_1e{log_val}.png")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

    print(f"Saved: {save_path}")

print("\nDone!")
