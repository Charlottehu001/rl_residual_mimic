"""Build one presentation video per dataset from the frozen five-model reviews.

This only reorganizes existing five_methods_sync.mp4 files. It does not rerun
inference, alter predictions, or introduce ground-truth data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path("artifacts/rgb_only/hand_bench/expanded_v1")
OUT = ROOT / "dataset_report_v1"
FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
SIZE = (1800, 1060)

DATASETS = {
    "hot3d": [
        "hot3d_clip-001849",
        "hot3d_clip-001949",
        "hot3d_clip-002199",
        "hot3d_clip-002350",
        "hot3d_clip-002549",
    ],
    "oakink2": [
        "oakink2_01",
        "oakink2_02",
        "oakink2_03",
        "oakink2_04",
        "oakink2_05",
    ],
    "epic_kitchens": [
        "epic_P01_01",
        "epic_P02_01_t210",
        "epic_P03_02",
        "epic_P04_01_t090",
        "epic_P05_01",
    ],
}

DISPLAY_NAMES = {
    "hot3d": "HOT3D",
    "oakink2": "OakInk2（第一视角）",
    "epic_kitchens": "EPIC-KITCHENS",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def centered(draw: ImageDraw.ImageDraw, text: str, y: int, fnt, fill="white") -> None:
    box = draw.textbbox((0, 0), text, font=fnt)
    draw.text(((SIZE[0] - (box[2] - box[0])) // 2, y), text, font=fnt, fill=fill)


def card(title: str, lines: list[str]) -> np.ndarray:
    im = Image.new("RGB", SIZE, "#14202e")
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, SIZE[0], 18), fill="#42c5e8")
    centered(draw, title, 245, font(68, True), "#ffffff")
    y = 385
    for line in lines:
        centered(draw, line, y, font(34), "#dceaf2")
        y += 68
    centered(draw, "青色轮廓是模型预测，不是正确答案", 805, font(31, True), "#ffcc66")
    centered(draw, "覆盖率与时间连续性不能替代三维精度评估", 866, font(29), "#ffcc66")
    return np.asarray(im)


def label_frame(frame: np.ndarray, dataset: str, example: str, number: int) -> np.ndarray:
    src = Image.fromarray(frame).convert("RGB")
    canvas = Image.new("RGB", SIZE, "#14202e")
    fitted = ImageOps.contain(src, (SIZE[0], SIZE[1] - 66))
    canvas.paste(fitted, ((SIZE[0] - fitted.width) // 2, 66 + (SIZE[1] - 66 - fitted.height) // 2))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, SIZE[0], 66), fill="#14202e")
    draw.text((24, 12), f"{DISPLAY_NAMES[dataset]}  |  示例 {number}/5：{example}", font=font(29, True), fill="white")
    right = "RGB输入 + HaMeR / WiLoR / Hamba / MobRecon / HaWoR"
    box = draw.textbbox((0, 0), right, font=font(24))
    draw.text((SIZE[0] - (box[2] - box[0]) - 24, 17), right, font=font(24), fill="#8ee6ff")
    return np.asarray(canvas)


def build(dataset: str) -> dict:
    names = DATASETS[dataset]
    sources = [ROOT / "comparisons" / name / "five_methods_sync.mp4" for name in names]
    assert all(path.is_file() for path in sources), sources
    OUT.mkdir(parents=True, exist_ok=True)

    with imageio.get_reader(sources[0]) as reader:
        fps = float(reader.get_meta_data()["fps"])
    output = OUT / f"{dataset}_five_examples_five_models.mp4"
    intro_frames = round(2 * fps)
    chapter_frames = round(1 * fps)
    end_frames = round(2 * fps)
    written = 0
    previews = []

    with imageio.get_writer(output, fps=fps, codec="libx264", macro_block_size=1) as writer:
        intro = card(
            f"{DISPLAY_NAMES[dataset]}：五个示例 × 五种手网格模型",
            ["每个示例保留原始150帧并同步展示五种模型", "本视频仅重新编排已有结果，没有重新推理或修改预测"],
        )
        for _ in range(intro_frames):
            writer.append_data(intro)
            written += 1
        for number, (name, source) in enumerate(zip(names, sources), 1):
            chapter = card(
                f"示例 {number}/5：{name}",
                [f"数据来源：{DISPLAY_NAMES[dataset]}", "下一画面从左到右、从上到下同步比较RGB与五种模型"],
            )
            for _ in range(chapter_frames):
                writer.append_data(chapter)
                written += 1
            with imageio.get_reader(source) as reader:
                source_count = 0
                for frame in reader:
                    composed = label_frame(frame, dataset, name, number)
                    writer.append_data(composed)
                    if source_count == 75:
                        previews.append(Image.fromarray(composed))
                    source_count += 1
                    written += 1
            assert source_count == 150, (name, source_count)
        ending = card(
            f"{DISPLAY_NAMES[dataset]} 汇报视频结束",
            ["五个示例均已完整展示", "详细逐模型视频和诊断指标仍保留在 expanded_v1 原目录"],
        )
        for _ in range(end_frames):
            writer.append_data(ending)
            written += 1

    with imageio.get_reader(output) as reader:
        verified = reader.count_frames()
    assert verified == written, (verified, written)

    preview = Image.new("RGB", (900, 5 * 560), "#14202e")
    for i, image in enumerate(previews):
        tile = ImageOps.contain(image, (900, 530))
        preview.paste(tile, ((900 - tile.width) // 2, i * 560 + 30))
    preview_path = OUT / f"{dataset}_preview.png"
    preview.save(preview_path, compress_level=1)
    return {
        "dataset": dataset,
        "examples": names,
        "source_frames_per_example": 150,
        "fps": fps,
        "output_frames": verified,
        "duration_seconds": verified / fps,
        "video": output.name,
        "preview": preview_path.name,
        "prediction_changed": False,
        "gt_used": False,
    }


def write_index(results: list[dict]) -> None:
    audit = {item["dataset"]: item for item in results}
    (OUT / "delivery_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    cards = []
    for item in results:
        dataset = item["dataset"]
        cards.append(
            f'<section><h2>{DISPLAY_NAMES[dataset]}</h2>'
            f'<video controls preload="metadata" src="{item["video"]}"></video>'
            f'<p><a href="{item["video"]}">直接打开MP4</a> · '
            f'<a href="{item["preview"]}">五示例预览图</a></p>'
            f'<img src="{item["preview"]}"></section>'
        )
    html = """<!doctype html><meta charset="utf-8"><title>三数据集五模型汇报视频</title>
<style>body{font:18px sans-serif;max-width:1500px;margin:30px auto;background:#14202e;color:#eee}a{color:#76ddff}video,img{max-width:100%;height:auto}section{margin:40px 0;padding:20px;border:1px solid #456}code{color:#ffdb8a}</style>
<h1>三数据集 × 五示例 × 五模型：汇报视频</h1>
<p>每个数据集一条视频，依次串联五个固定示例。每个示例同步显示原始RGB与 HaMeR、WiLoR、Hamba、MobRecon、HaWoR。这里只重新编排已有输出，没有重新推理、平滑或修改预测。</p>
<p><strong>阅读边界：</strong>青色轮廓是预测，不是真值；有输出和画面平稳不等于三维准确。详细指标仍以原 <a href="../report.md">中文报告</a> 为准。</p>
""" + "\n".join(cards) + '<p><a href="delivery_audit.json">帧数与交付核验</a></p>'
    (OUT / "index.html").write_text(html)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    args = parser.parse_args()
    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    current = {}
    audit_path = OUT / "delivery_audit.json"
    if audit_path.exists():
        current = json.loads(audit_path.read_text())
    for dataset in selected:
        current[dataset] = build(dataset)
        print("REPORT_VIDEO_READY", dataset, current[dataset]["video"], flush=True)
    write_index([current[key] for key in DATASETS if key in current])


if __name__ == "__main__":
    main()
