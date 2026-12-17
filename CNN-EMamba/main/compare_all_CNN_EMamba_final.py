#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IceMamba / CNN-EMamba evaluation and plotting.

Legend style: IceMamba curves/legend are solid. CNN-EMamba curves are dashed,
and legend-only handles display clearly visible dashes without overlaid markers.

Inputs: predicted SIC arrays, ground truth SIC, and an optional domain mask.
Outputs: six individual PNG/PDF figures, one combined PNG/PDF figure,
and all_metrics.npz. --metrics_npz can redraw existing evaluation results.

IMPORTANT: --gt_offset_months defaults to 0 to preserve the original script.
Verify forecast/GT calendar alignment before interpreting evaluation results.
"""
import argparse
import gc
import os
import re
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import binary_erosion, distance_transform_edt, sobel, uniform_filter

try:
    import torch
except ImportError:
    torch = None

ROOT = "/data/run01/scxj877/qi"
DEFAULT_GT = os.path.join(ROOT, "data_preprocess", "SIC",
                          "g2202_197901_202312.npy")
ICEMAMBA_DIR = os.path.join(ROOT, "newmodel", "Icemamba12", "prediction1")
CNN_MAMBA_DIR = os.path.join(ROOT, "newmodel", "hybridnew", "prediction1")
DEFAULT_OUT_DIR = "./figs"
DEFAULT_NUM_FORECAST = 12
SIC_THRESHOLD = 0.15
GRID_KM = 25.0
METRICS = ("RMSE", "MAE", "SSIM", "Gradient Error", "IIEE", "Ice Edge Error")
METRIC_PLOTS = (
    ("RMSE", "RMSE", "Fig1_RMSE.png", False),
    ("MAE", "MAE", "Fig2_MAE.png", False),
    ("SSIM", "SSIM", "Fig3_SSIM.png", False),
    ("Gradient Error", "Gradient Error", "Fig4_Gradient_Error.png", True),
    ("IIEE", r"IIEE ($10^6$ km$^2$)", "Fig5_IIEE.png", False),
    ("Ice Edge Error", "Ice Edge Error (km)", "Fig6_Ice_Edge_Error.png", False),
)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
})


# ------------------------- Data loading -------------------------

def load_array(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return np.asarray(np.load(path, allow_pickle=True))
    if ext == ".npz":
        with np.load(path, allow_pickle=True) as obj:
            keys = list(obj.files)
            if not keys:
                raise ValueError(f"Empty npz: {path}")
            if "arr_0" in keys:
                return np.asarray(obj["arr_0"])
            if len(keys) == 1:
                return np.asarray(obj[keys[0]])
            raise ValueError(f"Multiple arrays in {path}: {keys}")
    if ext in (".pt", ".pth"):
        if torch is None:
            raise ImportError("Please install PyTorch to read .pt/.pth.")
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict):
            for key in ("pred", "prediction", "predictions", "output",
                        "outputs", "x_hat", "data"):
                if key in obj:
                    obj = obj[key]
                    break
        if torch.is_tensor(obj):
            obj = obj.detach().cpu().numpy()
        return np.asarray(obj)
    raise ValueError(f"Unsupported file extension: {ext}")


def clean_prediction(array):
    array = np.asarray(array, dtype=np.float32)
    if not array.flags.writeable:
        array = array.copy()
    np.nan_to_num(array, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    return array


def to_nthw(array, num_forecast, name="prediction"):
    """Accept [N,T,H,W], [N,H,W,T], or [N,H,W] and return [N,T,H,W]."""
    array = clean_prediction(array)
    if array.ndim == 3:
        return array[:, None, :, :]
    if array.ndim != 4:
        raise ValueError(f"{name}: invalid shape {array.shape}")
    axes = [axis for axis in (1, 3)
            if array.shape[axis] == num_forecast]
    if len(axes) == 1:
        return array if axes[0] == 1 else array.transpose(0, 3, 1, 2)
    if array.shape[1] <= 24 < min(array.shape[2:]):
        return array
    if array.shape[3] <= 24 < min(array.shape[1:3]):
        return array.transpose(0, 3, 1, 2)
    raise ValueError(f"{name}: cannot infer forecast dimension "
                     f"from {array.shape}; check --num_forecast.")


def load_ground_truth(path, num_samples, num_forecast, offset_months):
    """Construct forecast windows exactly as in the old code, plus offset."""
    cube = clean_prediction(load_array(path))
    if cube.ndim != 3 or cube.shape[:2] != (448, 304):
        raise ValueError(f"GT must be [448,304,Time]; received {cube.shape}.")
    if offset_months < 0:
        raise ValueError("--gt_offset_months cannot be negative.")
    required = offset_months + num_samples + num_forecast - 1
    if cube.shape[2] < required:
        raise ValueError(f"GT needs at least {required} months, "
                         f"but contains {cube.shape[2]}.")
    gt_time = cube.transpose(2, 0, 1)
    gt = np.stack(
        [gt_time[offset_months+i:offset_months+i+num_forecast]
         for i in range(num_samples)],
        axis=0,
    )
    del gt_time, cube
    gc.collect()
    print("GT final shape [N,T,H,W]:", gt.shape)
    return gt


def load_mask(mask_path, n, t, h, w):
    if not mask_path:
        return np.broadcast_to(np.ones((1, 1, h, w), bool), (n, t, h, w))
    mask = np.asarray(load_array(mask_path), dtype=bool)
    if mask.ndim == 2 and mask.shape == (h, w):
        mask = mask[None, None, :, :]
    elif mask.ndim == 3:
        if mask.shape == (t, h, w):
            mask = mask[None, :, :, :]
        elif mask.shape == (n, h, w):
            mask = mask[:, None, :, :]
        else:
            raise ValueError(f"Invalid mask shape: {mask.shape}")
    elif mask.ndim != 4:
        raise ValueError(f"Invalid mask shape: {mask.shape}")
    try:
        return np.broadcast_to(mask, (n, t, h, w))
    except ValueError as exc:
        raise ValueError(f"Mask {mask.shape} cannot broadcast "
                         f"to {(n, t, h, w)}") from exc


def discover_experiments(path, prefix):
    """Find runs named IceMamba_1_2015-2022.npy or
    CNN-EMamba_1_2015_2022.npy; also accept a single input file."""
    if os.path.isfile(path):
        if not path.lower().endswith((".npy", ".npz", ".pt", ".pth")):
            raise ValueError(f"Invalid prediction file: {path}")
        return [(prefix, path)]
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{prefix} directory not found: {path}")
    tail = "2015-2022" if prefix == "IceMamba" else "2015_2022"
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)_{tail}\.npy$",
                         flags=re.IGNORECASE)
    found = []
    for fname in os.listdir(path):
        match = pattern.fullmatch(fname)
        if match:
            number = int(match.group(1))
            found.append((number, f"{prefix}_{number}",
                          os.path.join(path, fname)))
    found.sort(key=lambda item: item[0])
    if not found:
        raise FileNotFoundError(
            f"No {prefix} prediction files in {path}\n"
            f"Expected: {prefix}_1_{tail}.npy, etc.")
    result = [(name, filename) for _, name, filename in found]
    for name, filename in result:
        print(f"  Found {name}: {filename}")
    return result


# ---------------------- Evaluation metrics ---------------------

def masked_mae(pred, gt, mask):
    values = np.abs(pred - gt)[mask]
    return float(values.mean()) if values.size else np.nan


def masked_rmse(pred, gt, mask):
    values = (pred - gt)[mask]
    return float(np.sqrt(np.mean(values ** 2))) if values.size else np.nan


def ssim_2d(pred, gt, mask, data_range=1.0, win_size=7):
    min_dim = min(pred.shape)
    if min_dim < 7:
        win_size = max(3, min_dim if min_dim % 2 else min_dim - 1)
    if win_size < 3:
        return np.nan
    mux = uniform_filter(pred, size=win_size, mode="nearest")
    muy = uniform_filter(gt, size=win_size, mode="nearest")
    vx = np.maximum(uniform_filter(pred * pred, win_size, mode="nearest")
                    - mux * mux, 0.0)
    vy = np.maximum(uniform_filter(gt * gt, win_size, mode="nearest")
                    - muy * muy, 0.0)
    cov = uniform_filter(pred * gt, win_size, mode="nearest") - mux * muy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mux * muy + c1) * (2 * cov + c2)) / (
        (mux * mux + muy * muy + c1) * (vx + vy + c2) + 1e-12)
    values = ssim_map[mask]
    return float(values.mean()) if values.size else np.nan


def gradient_map(x):
    gx = sobel(x, axis=1, mode="nearest")
    gy = sobel(x, axis=0, mode="nearest")
    return np.sqrt(gx * gx + gy * gy)


def gradient_error(pred, gt, mask):
    values = np.abs(gradient_map(pred) - gradient_map(gt))[mask]
    return float(values.mean()) if values.size else np.nan


def calculate_iiee(pred, gt, mask, threshold, grid_km):
    mismatch = ((pred >= threshold) & mask) ^ ((gt >= threshold) & mask)
    return float(np.sum(mismatch, dtype=np.int64)
                 * grid_km * grid_km / 1e6)


def extract_edge(ice_mask):
    ice_mask = np.asarray(ice_mask, dtype=bool)
    if not np.any(ice_mask):
        return np.zeros_like(ice_mask, dtype=bool)
    interior = binary_erosion(ice_mask, structure=np.ones((3, 3), bool),
                              border_value=0)
    return ice_mask & ~interior


def ice_edge_error(pred, gt, mask, threshold, grid_km):
    pred_edge = extract_edge((pred >= threshold) & mask)
    gt_edge = extract_edge((gt >= threshold) & mask)
    if not pred_edge.any() and not gt_edge.any():
        return 0.0
    if not pred_edge.any() or not gt_edge.any():
        h, w = pred.shape
        return float(np.sqrt(h * h + w * w) * grid_km)
    d_gt = distance_transform_edt(~gt_edge)[pred_edge]
    d_pred = distance_transform_edt(~pred_edge)[gt_edge]
    return float(0.5 * (np.mean(d_gt) + np.mean(d_pred)) * grid_km)


def evaluate_model(pred, gt, mask, threshold, grid_km):
    if pred.shape != gt.shape:
        raise ValueError(f"Prediction and GT shapes differ: "
                         f"{pred.shape} versus {gt.shape}")
    n, t, _, _ = pred.shape
    results = {metric: np.full(t, np.nan, np.float64)
               for metric in METRICS}
    for lead in range(t):
        per_sample = {metric: [] for metric in METRICS}
        for sample in range(n):
            valid = mask[sample, lead]
            if not valid.any():
                continue
            p = np.ascontiguousarray(pred[sample, lead])
            y = np.ascontiguousarray(gt[sample, lead])
            data_range = 2.0 if p.min() < 0 or y.min() < 0 else 1.0
            values = (
                masked_rmse(p, y, valid),
                masked_mae(p, y, valid),
                ssim_2d(p, y, valid, data_range=data_range),
                gradient_error(p, y, valid),
                calculate_iiee(p, y, valid, threshold, grid_km),
                ice_edge_error(p, y, valid, threshold, grid_km),
            )
            for name, value in zip(METRICS, values):
                per_sample[name].append(value)
        for name in METRICS:
            if per_sample[name]:
                results[name][lead] = np.nanmean(per_sample[name])
        print(f"  Lead {lead+1:02d}/{t:02d}: "
              f"RMSE={results['RMSE'][lead]:.6f}, "
              f"MAE={results['MAE'][lead]:.6f}, "
              f"SSIM={results['SSIM'][lead]:.6f}", flush=True)
    return results


# ---------------------- Saved metric data ----------------------

def save_metrics(all_metrics, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    filename = os.path.join(out_dir, "all_metrics.npz")
    packed = {f"{model}_{metric.replace(' ', '_')}": values
              for model, data in all_metrics.items()
              for metric, values in data.items()}
    np.savez(filename, **packed)
    print("Saved metrics:", filename)


def load_metrics_npz(path):
    """Reload an existing all_metrics.npz to redraw figures without evaluation."""
    result = {}
    with np.load(path, allow_pickle=False) as arrays:
        for key in arrays.files:
            for metric in METRICS:
                suffix = "_" + metric.replace(" ", "_")
                if key.endswith(suffix):
                    model = key[:-len(suffix)]
                    if not model:
                        raise ValueError(f"Missing model name in key: {key}")
                    result.setdefault(model, {})[metric] = np.asarray(arrays[key])
                    break
    if not result:
        raise ValueError(f"No recognized model metrics in {path}")
    for model, values in result.items():
        missing = set(METRICS) - set(values)
        if missing:
            raise ValueError(f"{model} missing metrics: {sorted(missing)}")
        widths = [len(values[key]) for key in METRICS]
        if any(width != widths[0] for width in widths):
            raise ValueError(f"{model} has inconsistent forecast lengths.")
    return result


def print_metric_table(all_metrics):
    print("\nFINAL METRIC RESULTS")
    names = list(all_metrics)
    print("Lead", *names, sep="\t")
    for metric in METRICS:
        print(f"\n{metric}")
        count = len(all_metrics[names[0]][metric])
        for lead in range(count):
            values = [f"{all_metrics[name][metric][lead]:.6f}"
                      for name in names]
            print(lead + 1, *values, sep="\t")


# ------------------- Consistent line styles -------------------

def is_cnn_emamba(model):
    """Recognize CNN-EMamba; also tolerate legacy CNN-Mamba labels in saved npz."""
    return str(model).lower().startswith(("cnn-emamba", "cnn-mamba"))


def get_model_plot_style(model):
    """
    IceMamba: solid line.
    CNN-EMamba: clearly dashed line, colors unchanged by experiment.
    Other optional baselines retain their previous styles.
    """
    lower = str(model).lower()
    match = re.search(r"_(\d+)$", str(model))
    number = int(match.group(1)) if match else None
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    if is_cnn_emamba(model):
        line_style = (0, (6, 3))
        color = palette[(5 + number - 1) % len(palette)] if number else None
    elif lower.startswith("icemamba"):
        line_style = "-"
        color = palette[(number - 1) % len(palette)] if number else None
    elif lower == "cnn":
        line_style, color = "-.", "#4D9221"
    elif lower == "persistence":
        line_style, color = ":", "#762A83"
    else:
        line_style, color = "-", None

    return line_style, color


def legend_handle(model, line):
    """
    Use a marker-free proxy for CNN-EMamba in the legend.
    Removing its middle circle allows several dashes to remain visible.
    The actual plotted curve keeps circular markers.
    """
    if is_cnn_emamba(model):
        return Line2D(
            [0], [0],
            color=line.get_color(),
            linestyle=(0, (6, 3)),
            linewidth=line.get_linewidth(),
            marker=None,
            dash_capstyle="butt",
        )
    return line


def plot_metric(all_metrics, metric, ylabel, filename, out_dir,
                scientific=False):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    count = len(next(iter(all_metrics.values()))[metric])
    x = np.arange(1, count + 1)
    legend_handles, legend_labels = [], []
    for model, values in all_metrics.items():
        linestyle, color = get_model_plot_style(model)
        line, = ax.plot(x, values[metric], marker="o", markersize=5,
                        linewidth=2.0, linestyle=linestyle, color=color)
        # CNN-EMamba gets an unambiguous dashed sample in the legend.
        legend_handles.append(legend_handle(model, line))
        legend_labels.append(model)
    ax.set(xlabel="Lead Month", ylabel=ylabel, xticks=x)
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.45)
    ax.tick_params(which="both", direction="in")
    if scientific:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    many = len(legend_labels) > 8
    if many:
        ax.legend(legend_handles, legend_labels, loc="center left",
                  bbox_to_anchor=(1.02, 0.5), fontsize=7.5, frameon=True,
                  handlelength=4.0)
    else:
        ax.legend(legend_handles, legend_labels, loc="best",
                  fontsize=8.5, frameon=True, handlelength=4.0)
    fig.tight_layout(rect=[0, 0, 0.76 if many else 0.98, 1])
    save_stem = os.path.join(out_dir, os.path.splitext(filename)[0])
    fig.savefig(save_stem + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(save_stem + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved:", save_stem + ".png", save_stem + ".pdf")


def plot_combined_metrics(all_metrics, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.6))
    axes = axes.ravel()
    legend_handles, legend_labels = [], []
    count = len(next(iter(all_metrics.values()))["RMSE"])
    x = np.arange(1, count + 1)
    for idx, (metric, ylabel, _, scientific) in enumerate(METRIC_PLOTS):
        ax = axes[idx]
        for model, values in all_metrics.items():
            linestyle, color = get_model_plot_style(model)
            line, = ax.plot(x, values[metric], marker="o", markersize=4.0,
                            linewidth=2.0, linestyle=linestyle, color=color)
            # Collect shared legend once; CNN-EMamba samples have no markers.
            if idx == 0:
                legend_handles.append(legend_handle(model, line))
                legend_labels.append(model)
        ax.set(title=f"({chr(ord('a')+idx)}) {metric}",
               xlabel="Lead Month", ylabel=ylabel, xticks=x)
        ax.title.set_fontsize(12)
        ax.grid(True, linestyle="--", linewidth=0.65, alpha=0.45)
        ax.tick_params(which="both", direction="in", labelsize=9)
        if scientific:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ncol = min(5, len(legend_labels))
    nrows = int(np.ceil(len(legend_labels) / ncol))
    fig.legend(handles=legend_handles, labels=legend_labels,
               loc="lower center", bbox_to_anchor=(0.5, 0.032),
               ncol=ncol, frameon=True, fontsize=8.0,
               handlelength=4.0, handletextpad=0.55, columnspacing=1.0)
    bottom = min(0.28, 0.055 + 0.030 * nrows)
    fig.tight_layout(rect=[0.015, bottom, 0.995, 0.995],
                     w_pad=2.0, h_pad=2.1)
    stem = os.path.join(out_dir, "Fig_All_Metrics_Combined")
    fig.savefig(stem + ".png", dpi=600, bbox_inches="tight")
    fig.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved:", stem + ".png", stem + ".pdf")


def plot_all(all_metrics, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for metric, ylabel, filename, scientific in METRIC_PLOTS:
        plot_metric(all_metrics, metric, ylabel, filename, out_dir, scientific)
    plot_combined_metrics(all_metrics, out_dir)


# ------------------------- CLI / main -------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="IceMamba / CNN-EMamba evaluation and figures.")
    parser.add_argument("--gt", default=DEFAULT_GT)
    parser.add_argument("--icemamba", default=ICEMAMBA_DIR)
    parser.add_argument("--cnn_mamba", default=CNN_MAMBA_DIR)
    parser.add_argument("--cnn", default="")
    parser.add_argument("--persistence", default="")
    parser.add_argument("--mask", default="")
    parser.add_argument("--num_forecast", type=int, default=DEFAULT_NUM_FORECAST)
    parser.add_argument("--num_samples", type=int, default=73)
    parser.add_argument("--gt_offset_months", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=SIC_THRESHOLD)
    parser.add_argument("--grid_km", type=float, default=GRID_KM)
    parser.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--metrics_npz", default="",
                        help="Only regenerate figures from all_metrics.npz.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.metrics_npz:
        print("Plot only:", args.metrics_npz)
        all_metrics = load_metrics_npz(args.metrics_npz)
        print_metric_table(all_metrics)
        plot_all(all_metrics, args.out_dir)
        return

    if args.num_forecast < 1 or args.num_samples < 1:
        raise ValueError("num_forecast and num_samples must be positive.")
    gt = load_ground_truth(args.gt, args.num_samples, args.num_forecast,
                           args.gt_offset_months)
    n, t, h, w = gt.shape
    mask = load_mask(args.mask, n, t, h, w)
    print(f"GT: {gt.shape}; valid domain fraction={mask.mean():.4f}")

    experiment_files = discover_experiments(args.icemamba, "IceMamba")
    if args.cnn_mamba:
        experiment_files += discover_experiments(args.cnn_mamba, "CNN-EMamba")
    if args.cnn:
        experiment_files += [("CNN", args.cnn)]
    if args.persistence:
        experiment_files += [("Persistence", args.persistence)]

    all_metrics = {}
    for model, path in experiment_files:
        print(f"\nEvaluating {model}: {path}", flush=True)
        pred = to_nthw(load_array(path), t, model)
        if pred.shape != gt.shape:
            raise ValueError(f"{model} {pred.shape} != GT {gt.shape}")
        all_metrics[model] = evaluate_model(
            pred, gt, mask, args.threshold, args.grid_km)
        del pred
        gc.collect()
    print_metric_table(all_metrics)
    save_metrics(all_metrics, args.out_dir)
    plot_all(all_metrics, args.out_dir)
    print("Finished. Results saved in:", args.out_dir)


if __name__ == "__main__":
    main()
