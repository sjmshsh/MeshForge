"""Two-sheet local VLM annotation. Views are zero-based and parts are one-based."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from typing import Annotated

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, StringConstraints

from meshforge.annotate.part_segment import contact_sheet, mesh_path, render_images
from meshforge.contracts import AssetRecord
from meshforge.ops.annotate import DEFAULT_VLM_MODEL
from meshforge.ops.base import BaseOp, register_op

_Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _Part(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    part_id: int = Field(ge=1)
    label: _Label = Field(validation_alias=AliasChoices("name", "label"))
    material: _Label
    finish: _Label


class _Description(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    global_short_caption: _Label
    global_detailed_caption: _Label
    category: _Label
    parts: list[_Part]
    material_tags: list[_Label]
    front_view_index: int = Field(ge=0)
    is_multiview_consistent: bool


def parse_hierarchical_annotation(text: str, part_bboxes: list, num_views: int) -> dict:
    """Repair wrapper text, trailing commas and quoted IDs, then validate strictly.

    Never allow model-generated geometry, invent missing parts or clamp a bad
    camera index. The caller can retry a failed response with the original images.
    """
    bounds = np.asarray(part_bboxes, dtype=float)
    if (
        bounds.ndim != 3
        or not len(bounds)
        or bounds.shape[1:] != (2, 3)
        or not np.isfinite(bounds).all()
        or (bounds[:, 0] > bounds[:, 1]).any()
    ):
        raise ValueError("Expected valid per-part XYZ bounds")
    begin, end = text.find("{"), text.rfind("}")
    if begin < 0 or end <= begin:
        raise ValueError("Expected an annotation object")
    data = text[begin : end + 1]
    try:
        raw = json.loads(data)
    except json.JSONDecodeError:
        raw = json.loads(re.sub(r",\s*([}\]])", r"\1", data))
    if isinstance(raw.get("parts"), list):
        for part in raw["parts"]:
            if isinstance(part, dict) and re.fullmatch(r"#?\d+", str(part.get("part_id"))):
                part["part_id"] = int(str(part["part_id"]).lstrip("#"))
    index = raw.get("front_view_index")
    if isinstance(index, str) and index.isdecimal():
        raw["front_view_index"] = int(index)
    result = _Description.model_validate(raw).model_dump()
    if result["front_view_index"] >= num_views:
        raise ValueError("Front view is outside the supplied views")
    result["parts"].sort(key=lambda part: part["part_id"])
    if [part["part_id"] for part in result["parts"]] != list(range(1, len(bounds) + 1)):
        raise ValueError("Expected every segmented part ID exactly once")
    for part, bbox in zip(result["parts"], bounds, strict=True):
        label = part["label"]
        if not any(c.isalpha() for c in label) or re.fullmatch(
            r"(?:part|segment|region|component)(?:\s*#?\d+)?", label, flags=re.IGNORECASE
        ):
            raise ValueError("Part labels must name physical components")
        part["bbox_3d"] = bbox.tolist()
    result["material_tags"] = list(
        dict.fromkeys("_".join(tag.lower().split()) for tag in result["material_tags"])
    )
    return result


def _with_crops(overlay, images, segmentation, width):
    """Append an RGB cutout for each ID from its most visible camera."""
    with np.load(segmentation["part_views_path"], allow_pickle=False) as archive:
        maps = archive["parts"]
    if maps.shape != (len(images), images[0].height, images[0].width):
        raise ValueError("Part projections and RGB views have incompatible shapes")
    size = width // 4
    count = segmentation["num_parts"]
    height = overlay.height + size * ((count + 3) // 4)
    sheet = Image.new("RGB", (width, height), "white")
    sheet.paste(overlay, (0, 0))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=max(10, round(size * 0.103)))
    header = max(14, size // 7)
    for part_id in range(1, count + 1):
        best = np.argmax((maps == part_id).sum(axis=(1, 2)))
        mask = maps[best] == part_id
        if not mask.any():
            continue
        y, x = np.nonzero(mask)
        box = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
        target = np.asarray(images[best]).copy()
        target[~mask] = [233, 236, 242]
        tile = ImageOps.pad(
            Image.fromarray(target).crop(box), (size - 8, size - header - 4), color="#e9ecf2"
        )
        left = (part_id - 1) % 4 * size
        top = overlay.height + (part_id - 1) // 4 * size
        sheet.paste(tile, (left, top + header))
        draw.text(
            (left + size // 2, top + header // 2),
            f"Part #{part_id}",
            anchor="mm",
            font=font,
            fill="#172334",
        )
    return sheet


def _sheets(record: AssetRecord, width: int) -> list[Image.Image]:
    segmentation = record.extra["part_segmentation"]
    images = render_images(record)
    font = ImageFont.load_default(size=max(14, images[0].width // 15))
    labeled = [image.copy() for image in images]
    for i, image in enumerate(labeled):
        ImageDraw.Draw(image).text(
            (8, 8), f"View {i}", fill="black", font=font, stroke_width=2, stroke_fill="white"
        )
    rgb = contact_sheet(labeled)
    with Image.open(segmentation["part_preview_png"]) as overlay:
        if overlay.size != rgb.size:
            raise ValueError("RGB and part sheets must have matching layouts")
        parts = overlay.convert("RGB")
    for sheet in (rgb, parts):
        sheet.thumbnail((width, width), Image.Resampling.LANCZOS)
    if segmentation.get("part_views_path"):
        parts = _with_crops(parts, images, segmentation, width)
    return [rgb, parts]


def _part_hints(record: AssetRecord, boxes: list) -> str:
    """Bind IDs to their actual overlay colors and relative vertical extents."""
    colors = (
        "blue",
        "orange",
        "green",
        "purple",
        "red",
        "yellow",
        "indigo",
        "lime",
        "pink",
        "turquoise",
        "brown",
        "grey",
    )
    bounds = np.asarray(boxes, dtype=float)
    if not 2 <= len(bounds) <= len(colors) or bounds.shape[1:] != (2, 3):
        raise ValueError("Invalid part count or bounds")
    gltf = mesh_path(record).suffix.lower() in {".glb", ".gltf"}
    up = 1 if gltf else 2
    limits = bounds[:, :, up]
    relative = (limits - limits.min()) / max(np.ptp(limits), 1e-9)
    key = (
        " Segment key (height 0% at bottom, 100% at top): "
        + ", ".join(
            f"#{i + 1} {colors[i]} at {lo:.0%}-{hi:.0%}" for i, (lo, hi) in enumerate(relative)
        )
        + "."
    )
    if record.extra["part_segmentation"].get("part_views_path"):
        key += (
            " Below the overlay, each Part #N tile isolates the corresponding component in "
            "original RGB, with everything else removed. Use these individual crops in ID "
            "order for the name, material and finish of each part."
        )
    return key


def _prompt(n_parts: int, n_views: int) -> str:
    return (
        f"These are two aligned contact sheets of ONE 3D asset in {n_views} views, in row "
        "order. First image: original RGB. Second: matching 3D segments numbered #1 through "
        f"#{n_parts}, with the same color and number across all views. Infer physical "
        "materials and colors from RGB only. Describe the object in English, not the sheets. "
        "Match each numbered colored region to its actual location in the RGB views. "
        "An ID may be only a panel or a strip. Multiple IDs can name similar components. "
        "Do not list components that have no ID. Return one JSON object, without markdown. "
        "Required keys: global_short_caption (common object name and one distinguishing feature), "
        "global_detailed_caption (two sentences), "
        "category (specific object type), material_tags (array of snake_case substances like "
        "brushed_metal, wood or glass), front_view_index (integer View number of the most "
        f"direct front-facing view, between 0 and {n_views - 1}, pick the best even if "
        "symmetric), is_multiview_consistent (boolean), parts (array of objects). "
        f"Return exactly {n_parts} parts, in order, with integer part_id values "
        f"{list(range(1, n_parts + 1))}. Each part must have only part_id, name (short "
        "physical component name based on its numbered location), material (one substance), "
        "finish (such as matte or polished). Use unknown when uncertain."
    )


class _Replica:
    def __init__(self, model_path, device):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map={"": device},
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.processor.tokenizer.padding_side = "left"

    def generate(self, sheets, prompts, max_tokens):
        import torch

        texts = []
        for prompt in prompts:
            content = [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]
            texts.append(
                self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        inputs = self.processor(
            text=texts,
            images=[im for pair in sheets for im in pair],
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        return self.processor.batch_decode(
            output[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )


@register_op("hierarchical_vlm")
class HierarchicalVLMOp(BaseOp):
    """One persistent Qwen replica per device, with left-padded generation batches."""

    def __init__(self, **config):
        super().__init__(**config)
        self.model_path = config.get("model_path", DEFAULT_VLM_MODEL)
        self.devices = config.get("devices", [config.get("device", "cuda")])
        self.batch_size = int(config.get("batch_size", 4))
        self.retries = int(config.get("retries", 2))
        self.image_size = int(config.get("image_size", 1008))
        self.max_tokens = int(config.get("max_tokens", 896))
        if not isinstance(self.devices, (list, tuple)) or not self.devices:
            raise ValueError("Expected a nonempty list of devices")
        if self.image_size < 112 or min(self.batch_size, self.max_tokens) <= 0 or self.retries < 0:
            raise ValueError("Invalid generation limits")

    @cached_property
    def _replicas(self):
        return [_Replica(self.model_path, device) for device in self.devices]

    def _batch(self, replica, records):
        sheets = [_sheets(record, self.image_size) for record in records]
        boxes = [record.extra["part_segmentation"]["part_bboxes"] for record in records]
        views = [len(record.render.rgb_paths) for record in records]
        prompts = [
            _prompt(len(boxes[i]), views[i]) + _part_hints(record, boxes[i])
            for i, record in enumerate(records)
        ]
        pending = list(range(len(records)))
        results = {}
        for attempt in range(self.retries + 1):
            responses = replica.generate(
                [sheets[i] for i in pending], [prompts[i] for i in pending], self.max_tokens
            )
            for i, response in zip(pending, responses, strict=True):
                try:
                    results[i] = parse_hierarchical_annotation(response, boxes[i], views[i])
                except ValueError as exc:
                    if attempt == self.retries:
                        raise ValueError(f"Invalid annotation for {records[i].asset_id}") from exc
                    prompts[i] += (
                        f" Repair the output. Supply all {len(boxes[i])} IDs, "
                        "all required keys, physical nouns for name (for example 'seat', "
                        "never '#1' or 'part 1'), JSON strings for material and finish, "
                        "and no extra keys or trailing commas."
                    )
            pending = [i for i in pending if i not in results]
            if not pending:
                break
        for i, result in results.items():
            records[i].extra["hierarchical_annotation"] = result

    def process(self, record: AssetRecord) -> AssetRecord:
        return self.process_batch([record])[0]

    def process_batch(self, records: list[AssetRecord]) -> list[AssetRecord]:
        if not records:
            return records
        batches = [
            records[i : i + self.batch_size] for i in range(0, len(records), self.batch_size)
        ]
        replicas = self._replicas

        def infer(rank):
            for batch in batches[rank :: len(replicas)]:
                self._batch(replicas[rank], batch)

        if len(replicas) == 1:
            infer(0)
        else:
            with ThreadPoolExecutor(len(replicas)) as pool:
                list(pool.map(infer, range(min(len(batches), len(replicas)))))
        return records
