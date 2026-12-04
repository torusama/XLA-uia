"""Build charts and a reproducible ZIP from a completed paired comparison."""
import csv
import io
import json
import re
import threading
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

from .history import METRIC_KEYS

MODEL_STYLES = {
    "vit_detail": {"label": "ViT-Detail", "color": "#137e75"},
    "vit_linear": {"label": "ViT Linear", "color": "#2563eb"},
    "efficientvit": {"label": "EfficientViT", "color": "#c8773e"},
    "vit": {"label": "ViT", "color": "#0f766e"},
}
DEFAULT_MODEL_ORDER = ("vit_detail", "vit_linear", "vit", "efficientvit")
CHARTS = {
    "accuracy.png": "Độ chính xác và dự đoán nhầm",
    "precision-recall.png": "Precision, Recall và độ chính xác pixel",
    "paired-dice.png": "Dice từng ảnh có u",
    "latency.png": "Phân bố độ trễ và thông lượng",
    "complexity.png": "Số tham số và GFLOPs",
    "resources.png": "RAM, CPU và VRAM",
}
REPORT_LOCK = threading.Lock()
CHART_TEXT_EN = {
    "Độ chính xác và dự đoán nhầm": "Accuracy and false positives",
    "Precision, Recall và độ chính xác pixel": "Precision, recall and pixel accuracy",
    "Dice từng ảnh có u": "Dice per tumor image",
    "Phân bố độ trễ và thông lượng": "Latency distribution and throughput",
    "Số tham số và GFLOPs": "Parameter count and GFLOPs",
    "RAM, CPU và VRAM": "RAM, CPU and VRAM",
    "Không có số đo (N/A)": "No measurements (N/A)",
    "Điểm bằng nhau": "Equal scores",
    "Dice gộp": "Micro Dice", "IoU gộp": "Micro IoU", "Điểm": "Score",
    "Ảnh thường tô nhầm": "Normal images with false positives", "Tỷ lệ": "Rate",
    "Precision gộp": "Micro precision", "Recall gộp": "Micro recall",
    "Độ trễ mỗi ảnh": "Latency per image", "Độ trễ p95": "p95 latency",
    "Thông lượng forward": "Forward throughput", "ảnh/s": "images/s",
    "Số tham số": "Parameters", "triệu": "millions",
    "Phép tính mỗi lượt": "Operations per inference", "RAM tăng thêm": "RAM increase",
    "lõi tương đương": "equivalent cores", "VRAM tăng thêm": "VRAM increase",
}


def get_report(history, job_id, language="vi"):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise LookupError("Lượt so sánh không tồn tại")
    # Matplotlib font/render state is shared by all HTTP threads.
    with REPORT_LOCK:
        return build_report(history, job_id, language)


def _ordered_models(model_names):
    known = [name for name in DEFAULT_MODEL_ORDER if name in model_names]
    extras = sorted(name for name in model_names if name not in DEFAULT_MODEL_ORDER)
    return tuple([*known, *extras])


@lru_cache(maxsize=3)
def build_report(history, job_id, language="vi"):
    with history.connect() as connection:
        job = connection.execute("SELECT * FROM batch_jobs WHERE id=?", (job_id,)).fetchone()
    if job is None:
        raise LookupError("Lượt so sánh không tồn tại")
    if not job["selection"] or job["state"] != "complete" or job["completed"] != job["total"]:
        raise ValueError("Cần hoàn tất lượt so sánh trên tập ảnh đã kiểm tra")
    selection = json.loads(job["selection"])
    data = history.query(limit=2000, batch_id=job_id)
    rows = data["rows"]
    pairs = defaultdict(list)
    by_model = defaultdict(list)
    for row in rows:
        pairs[row["sample_index"]].append(row)
        by_model[row["model"]].append(row)
    models = _ordered_models(by_model.keys())
    expected = {sample["index"]: sample for sample in selection["included"]}
    if (len(models) < 2
            or set(expected) != set(pairs) or len(expected) != job["total"]
            or len(rows) != len(models) * job["total"]
            or any({row["model"] for row in pair} != set(models)
                   or len({row["group_id"] for row in pair}) != 1
                   or any(row["sample_label"] != expected[index]["label"] for row in pair)
                   for index, pair in pairs.items())):
        raise ValueError("Số liệu không đủ các mô hình cho từng ảnh trong danh sách")
    if sorted(summary["model"] for summary in data["summaries"]) != sorted(models):
        raise ValueError("Lượt chạy có nhiều cấu hình đo cho cùng mô hình")
    summaries = {summary["model"]: summary for summary in data["summaries"]}
    for model in models:
        summary = summaries[model]
        tumor = [row for row in by_model[model] if row["sample_label"] == "tumor"]
        normal = [row for row in by_model[model] if row["sample_label"] == "normal"]
        summary["tumor_mean_dice"] = mean(row["dice"] for row in tumor) if tumor else None
        summary["tumor_mean_iou"] = mean(row["iou"] for row in tumor) if tumor else None
        summary["normal_false_positive_count"] = sum(row["fp"] > 0 for row in normal)
        summary["normal_count"] = len(normal)
        summary["normal_false_positive_rate"] = (
            summary["normal_false_positive_count"] / len(normal) if normal else None
        )
    overview = {
        "job_id": job_id,
        "created_at": job["created_at"],
        "completed_at": job["updated_at"],
        "image_count": len(expected),
        "included_by_label": selection["included_by_label"],
        "models": list(models),
        "model_labels": {model: MODEL_STYLES.get(model, {"label": model})["label"] for model in models},
        "charts": {name: CHART_TEXT_EN.get(title, title) if language == "en" else title for name, title in CHARTS.items()},
        "summaries": summaries,
    }
    files = render_charts(summaries, by_model, models, language)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(f"charts/{name}", content)
        archive.writestr("summary.json", json.dumps(overview, indent=2, ensure_ascii=False))
        archive.writestr("selection.json", json.dumps(selection, indent=2, ensure_ascii=False))
        archive.writestr(
            "per-image.csv",
            make_csv(rows, ["sample_index", "sample_name", "sample_label", "model", "created_at", *METRIC_KEYS]),
        )
        fields = [field for field in summaries[models[0]] if field != "config"]
        archive.writestr("summary.csv", make_csv([summaries[model] for model in models], fields))
        model_desc = ", ".join(overview["model_labels"][model] for model in models)
        archive.writestr(
            "method.txt",
            "Image selection: decode, format, checksum, annotation and mask validation, "
            "then retain one copy per identical image hash. No model scores enter selection.\n"
            f"All models ({model_desc}) predict the same 224x224 images in fixed order "
            "with one timed forward pass per model per image. No flip ensemble.\n"
            "Micro Dice/IoU/Precision/Recall pool foreground pixels from all included images. "
            "Pixel accuracy averages TP+TN over total pixels when TN is recorded. "
            "Tumor means average only positive images. A normal image is flagged when "
            "it has at least one predicted foreground pixel.\n"
            "Latency p95 uses nearest rank. Throughput is images / total forward time. "
            "It excludes loading, rendering, and extra FLOP profiling.\n"
            "Boxplots: median, quartiles and Tukey 1.5xIQR whiskers. Outliers appear "
            "in the CSV. RSS covers the full process. CPU is measured in equivalent "
            "cores and VRAM is tensor memory above the baseline. Blank = unavailable.\n",
        )
    files["report.zip"] = buffer.getvalue()
    return overview, files


def make_csv(rows, fields):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def render_charts(summaries, rows, models=("vit", "efficientvit"), language="vi"):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    labels = [MODEL_STYLES.get(model, {"label": model})["label"] for model in models]
    colors = [MODEL_STYLES.get(model, {"color": "#64748b"})["color"] for model in models]
    files = {}
    def tr(text):
        return CHART_TEXT_EN.get(text, text) if language == "en" else text

    def bars(axis, key, title, unit, upper=None):
        values = [summaries[model].get(key) for model in models]
        for index, value in enumerate(values):
            if value is not None:
                bar = axis.bar(index, value, color=colors[index], width=0.55)
                axis.bar_label(bar, labels=[f"{value:.3g}"], padding=4)
            else:
                axis.text(index, 0.05, "N/A", ha="center", transform=axis.get_xaxis_transform())
        axis.set_xticks(range(len(labels)), labels, fontsize=9)
        axis.set(title=tr(title), ylabel=tr(unit))
        axis.set_ylim(0, upper or max((value or 0) for value in values) * 1.25 or 1)

    def boxes(axis, key, title, unit):
        available = False
        for index, model in enumerate(models):
            values = [row[key] for row in rows[model] if row.get(key) is not None]
            if values:
                available = True
                axis.boxplot(
                    values,
                    positions=[index],
                    widths=0.46,
                    patch_artist=True,
                    boxprops={"facecolor": colors[index], "alpha": 0.65},
                    medianprops={"color": "#172c35", "linewidth": 2},
                    showfliers=False,
                )
            else:
                axis.text(index, 0.4, "N/A", ha="center", transform=axis.get_xaxis_transform())
        axis.set_xticks(range(len(labels)), labels, fontsize=9)
        axis.set(xlim=(-0.55, len(models) - 0.45), title=tr(title), ylabel=tr(unit))
        axis.set_ylim(bottom=0)
        if not available:
            axis.text(0.5, 0.6, tr("Không có số đo (N/A)"), ha="center", transform=axis.transAxes)

    def paired_dice(axis, model_x, model_y):
        scores_x = {row["sample_index"]: row["dice"] for row in rows[model_x] if row["sample_label"] == "tumor"}
        scores_y = {row["sample_index"]: row["dice"] for row in rows[model_y] if row["sample_label"] == "tumor"}
        indices = sorted(set(scores_x) & set(scores_y))
        label_x = MODEL_STYLES.get(model_x, {"label": model_x})["label"]
        label_y = MODEL_STYLES.get(model_y, {"label": model_y})["label"]
        color_x = MODEL_STYLES.get(model_x, {"color": "#0f766e"})["color"]
        axis.plot([0, 1], [0, 1], "--", color="#7a909c", label=tr("Điểm bằng nhau"))
        axis.scatter(
            [scores_x[i] for i in indices],
            [scores_y[i] for i in indices],
            color=color_x,
            alpha=0.5,
            edgecolors="none",
            s=17,
        )
        axis.set(
            xlim=(-0.02, 1.02),
            ylim=(-0.02, 1.02),
            xlabel=f"Dice {label_x}",
            ylabel=f"Dice {label_y}",
            aspect="equal",
        )
        axis.legend(loc="upper left", frameon=False)

    def chart(name, panels):
        figure = Figure(
            figsize=(max(5.2, 3.6 * len(panels)), 3.7),
            layout="constrained",
            facecolor="white",
        )
        figure.suptitle(tr(CHARTS[name]), fontsize=13, fontweight="bold", color="#172c35")
        for axis, (draw, *args) in zip(figure.subplots(1, len(panels), squeeze=False)[0], panels):
            draw(axis, *args)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#e0e8eb", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
        canvas = FigureCanvasAgg(figure)
        buffer = io.BytesIO()
        canvas.print_png(buffer)
        files[name] = buffer.getvalue()

    chart(
        "accuracy.png",
        [
            (bars, "micro_dice", "Dice gộp", "Điểm", 1.12),
            (bars, "micro_iou", "IoU gộp", "Điểm", 1.12),
            (bars, "normal_false_positive_rate", "Ảnh thường tô nhầm", "Tỷ lệ", 1.12),
        ],
    )
    chart(
        "precision-recall.png",
        [
            (bars, "micro_precision", "Precision gộp", "Điểm", 1.12),
            (bars, "micro_recall", "Recall gộp", "Điểm", 1.12),
            (bars, "pixel_accuracy", "Pixel Accuracy", "Điểm", 1.12),
        ],
    )
    scatter_pairs = list(combinations(models, 2))
    chart("paired-dice.png", [(paired_dice, m_x, m_y) for m_x, m_y in scatter_pairs])
    chart(
        "latency.png",
        [
            (boxes, "latency_ms", "Độ trễ mỗi ảnh", "ms"),
            (bars, "p95_ms", "Độ trễ p95", "ms"),
            (bars, "throughput_ips", "Thông lượng forward", "ảnh/s"),
        ],
    )
    chart(
        "complexity.png",
        [
            (bars, "mean_params_m", "Số tham số", "triệu"),
            (bars, "mean_gflops", "Phép tính mỗi lượt", "GFLOPs"),
        ],
    )
    chart(
        "resources.png",
        [
            (boxes, "rss_delta_mb", "RAM tăng thêm", "MiB"),
            (boxes, "cpu_cores", "CPU", "lõi tương đương"),
            (boxes, "gpu_delta_mb", "VRAM tăng thêm", "MiB"),
        ],
    )
    return files
