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
# ---------- Configs ----------
root = "./logs/2025-12-20_00-10-33_ariamp4_multi_snr"
snr = "snr"   # noisy subfolder name
# ---------- Visulizing ----------
mute_methods = [1, 2]
save_dir = os.path.join(root, "replot_noise_resilience_logviewer")
save_dir = save_dir.replace('./logs/', f'./sweep_snr_visulize/mute_m_{mute_methods}/')
os.makedirs(save_dir, exist_ok=True)

whether_plot_method25_35 = False
whether_plot_db = True

m_idx = [0, 2]   # The m value which decide compression ratio. 0,1,2 corresponding to 2,6,10 for now

# Locate all clean/noisy λ folders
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

            snr_val = float(d.split("_snr")[1].split("_")[0])

            seed_val = int(d.split("_seed")[1])

            noisy_dict \
                .setdefault(log_val, {}) \
                .setdefault(snr_val, []) \
                .append(os.path.join(full, "metric_curves"))
        else:
            # clean
            log_val = d.split("lambda_1e")[1]
            clean_dict[log_val] = os.path.join(full, "metric_curves")


print("Clean λ:", clean_dict.keys())
print("Noisy λ:", noisy_dict.keys())


# read meta info via any of the clean folder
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

    # ========== Clean ==========
    clean_npz_path = os.path.join(clean_dict[log_val], 'result_dict.npz')
    clean_npz = np.load(clean_npz_path)

    clean_metrics = clean_npz["all_metrics_list"]       # [metric, method, m]
    clean_metrics_std = clean_npz["all_metrics_list_std"]


    # clean baseline at this m
    if isinstance(m_idx, (list, tuple)):
        m0, m1 = m_idx
        clean_base = np.concatenate([
            clean_metrics[:, :3, m0],
            clean_metrics[:, 3:, m1],
        ], axis=1)

        clean_base_std = np.concatenate([
            clean_metrics_std[:, :3, m0],
            clean_metrics_std[:, 3:, m1],
        ], axis=1)
    else:
        clean_base = clean_metrics[:, :, m_idx]
        clean_base_std = clean_metrics_std[:, :, m_idx]

    # ========== Noisy: group by SNR ==========
    snr_dict = noisy_dict.get(log_val, {})
    snr_vals = sorted(snr_dict.keys())

    if len(snr_vals) == 0:
        continue

    noisy_mean = np.zeros((len(snr_vals), num_metrics, num_methods))
    noisy_std  = np.zeros_like(noisy_mean)

    for si, snr_val in enumerate(snr_vals):
        trials = []
        for noisy_dir in snr_dict[snr_val]:
            npz = np.load(os.path.join(noisy_dir, "result_dict.npz"))

            all_metrics = npz["all_metrics_list"]
            if isinstance(m_idx, (list, tuple)):
                m0, m1 = m_idx
                trial = np.concatenate([
                    all_metrics[:, :3, m0],
                    all_metrics[:, 3:, m1],
                ], axis=1)
            else:
                trial = all_metrics[:, :, m_idx]
            trials.append(trial)

        trials = np.array(trials)   # [seed, metric, method]
        noisy_mean[si] = trials.mean(axis=0)
        noisy_std[si]  = trials.std(axis=0)



    # whether_plot_db = True / False decides whether to plot dB difference
    num_rows = 2 if whether_plot_db else 1

    fig, axs = plt.subplots(
        num_rows,
        num_metrics,
        figsize=(5 * num_metrics, 4 * num_rows),
        sharex="col",
        constrained_layout=True,
        gridspec_kw=dict(
            height_ratios=[1] * num_rows,
            width_ratios=[1] * num_metrics
        )
    )

    axs = np.atleast_2d(axs)

    ref_idx = -1

    for mi, metric_name in enumerate(metrics):
        ax = axs[0, mi]
        ax.set_title(metric_name)
        ax.set_box_aspect(1)

        for j in range(num_methods):
            if not whether_plot_method25_35 and (j == 2 or j == 4):
                continue
            if j in mute_methods:
                continue
            ax.errorbar(
                snr_vals,
                noisy_mean[:, mi, j],
                yerr=noisy_std[:, mi, j],
                marker="o",
                capsize=3,
                color=colors[j],
                label=methods[j]
            )

            ax.axhline(
                clean_base[mi, j],
                color=colors[j],
                linestyle="--",
                alpha=0.5
            )

        ax.set_xscale("log")
        ax.grid(True, ls="--", alpha=0.4)

        if whether_plot_db:
            ax_db = axs[1, mi]
            ax_db.set_title(f"{metric_name} (dB rel. max SNR)")
            ax_db.set_box_aspect(1)

            for j in range(num_methods):
                if not whether_plot_method25_35 and (j == 2 or j == 4):
                    continue
                if j in mute_methods:
                    continue

                # ref_val = noisy_mean[ref_idx, mi, j]
                ref_val = clean_base[mi, j] 
                db_curve = 10 * np.log10(
                    noisy_mean[:, mi, j] / ref_val
                )

                ax_db.plot(
                    snr_vals,
                    db_curve,
                    marker="o",
                    color=colors[j]
                )

            ax_db.axhline(0, color="k", lw=1, ls="--", alpha=0.4)
            ax_db.set_xscale("log")
            ax_db.set_xlabel("SNR")
            ax_db.set_ylabel("Δ (dB)")
            ax_db.grid(True, ls="--", alpha=0.4)

    axs[0, 0].set_ylabel("Metric value")
    axs[0, 0].legend()

    fig.suptitle(f"log10(lambda) = {log_val}", fontsize=16, y=1.02)

    save_path = os.path.join(
        save_dir,
        f"lambda_1e{log_val}_snr{'_db' if whether_plot_db else ''}_m{m_idx}.png"
    )
    fig.savefig(save_path, dpi=150)
    plt.close(fig)



print(f"\nDone! Save to {save_path}")
