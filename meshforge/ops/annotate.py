"""Visual annotation through a local OpenAI-compatible server or Transformers."""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import math
import os
import time
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from meshforge.contracts import AnnotationRecord, AssetRecord, RenderBundle
from meshforge.ops.base import BaseOp, register_op

DEFAULT_VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def model_http_opener(endpoint: str):
    hostname = urlsplit(endpoint).hostname
    try:
        local = ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        local = hostname == "localhost"
    return build_opener(ProxyHandler({})) if local else build_opener()


class _VisualAnnotation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    short_caption: Label
    detailed_caption: Label
    category: Label
    parts: list[Label]
    materials: list[Label]
    style_tags: list[Label] = Field(default_factory=list)
    orientation_ok: bool
    orientation_fix_hint: Label | None
    has_clutter_or_floor: bool


def parse_annotation(text: str, model_name: str = "", elapsed: float = 0.0) -> AnnotationRecord:
    """Extract an annotation object from JSON, fenced JSON, or surrounding prose."""
    decoder = json.JSONDecoder()
    last_error = None
    offset = 0
    while (start := text.find("{", offset)) != -1:
        try:
            payload, offset = decoder.raw_decode(text, start)
        except json.JSONDecodeError as exc:
            last_error = exc
            offset = start + 1
            continue
        try:
            result = _VisualAnnotation.model_validate(payload)
            if result.orientation_ok == bool(result.orientation_fix_hint):
                raise ValueError("Set orientation_fix_hint only when orientation_ok is false")
        except ValueError as exc:
            last_error = exc
            continue
        return AnnotationRecord(
            **result.model_dump(), model_name=model_name, annotate_time_sec=elapsed
        )
    raise ValueError("VLM output did not contain a valid annotation JSON object") from last_error


def _contact_sheet(bundle: RenderBundle, image_size: int) -> Image.Image:
    if bundle.contact_sheet_path and Path(bundle.contact_sheet_path).is_file():
        with Image.open(bundle.contact_sheet_path) as image:
            sheet = image.convert("RGB")
        sheet.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)
        return sheet
    if not bundle.rgb_paths:
        raise ValueError("VLM annotation requires a contact sheet or RGB render paths")

    cols = math.ceil(math.sqrt(len(bundle.rgb_paths)))
    rows = math.ceil(len(bundle.rgb_paths) / cols)
    tile_size = max(1, image_size // cols)
    sheet = Image.new("RGB", (cols * tile_size, rows * tile_size), (235, 235, 235))
    for index, path in enumerate(bundle.rgb_paths):
        with Image.open(path) as image:
            tile = ImageOps.contain(image.convert("RGBA"), (tile_size, tile_size))
        x = (index % cols) * tile_size + (tile_size - tile.width) // 2
        y = (index // cols) * tile_size + (tile_size - tile.height) // 2
        sheet.paste(tile, (x, y), tile)
    return sheet


def _prompt(record: AssetRecord, include_geometry: bool) -> str:
    prompt = (
        "Describe this one 3D asset and screen it for two defects. If its legs stick up "
        "from its seat, report upside-down orientation. If it includes a broad floor slab "
        "and it is not part of the main object, report clutter or floor. Return JSON fields "
        "orientation_ok (boolean), orientation_fix_hint (null or meaningful rotation), "
        "has_clutter_or_floor (boolean), short_caption, detailed_caption, category (specific "
        "object name), parts, materials, style_tags (string arrays). The world's up axis is "
        "Z, so an upside-down object needs a half-turn around X or Y."
    )
    audit = (record.repair.post_audit if record.repair else None) or record.audit
    if include_geometry and audit:
        metadata = {
            "face_count": audit.face_count,
            "component_count": audit.component_count,
            "bbox_extents": audit.bbox_extents,
            "material_count": audit.material_count,
            "is_watertight": audit.is_watertight,
            "has_uv": audit.has_uv,
            "has_textures": audit.has_textures,
        }
        prompt += f" Mesh metadata: {json.dumps(metadata)}."
    return (
        f"{prompt} All panels are different camera views of the SAME single 3D asset. "
        "Describe one object in the singular in both captions and category. "
        "Never describe a grid, set, or multiple objects based on the number of panels. "
        "Use physical substances for materials, such as wood, metal, plastic, ceramic, fabric, "
        "glass, or stone. Leave the array empty when uncertain. Colors belong in captions."
    )


@register_op("vlm_annotate")
class VLMAnnotateOp(BaseOp):
    """Configure backend='http' (default) or backend='transformers'."""

    def __init__(self, **config: Any) -> None:
        super().__init__(**config)
        self.backend = config.get("backend", "http")
        if self.backend not in {"http", "transformers"}:
            raise ValueError("VLM backend must be 'http' or 'transformers'")
        self.model_name = config.get("model", DEFAULT_VLM_MODEL)
        self.model_path = config.get("model_path", self.model_name)
        self.include_geometry = config.get("include_geometry_metadata", True)
        self.image_size = int(config.get("image_size", 960))
        self.max_tokens = int(config.get("max_tokens", 384))
        self.retries = int(config.get("retries", 1))
        self.batch_size = int(config.get("batch_size", 1))
        if min(self.image_size, self.max_tokens, self.batch_size) < 1 or self.retries < 0:
            raise ValueError("VLM sizes must be positive and retries must be nonnegative")

    def _generate_http(self, image: Image.Image, prompt: str) -> str:
        endpoint = self.config.get("endpoint", "http://127.0.0.1:8000/v1").rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        encoded_image = io.BytesIO()
        image.save(encoded_image, format="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(encoded_image.getvalue()).decode(
            "ascii"
        )
        body = {
            "model": self.model_name,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json"}
        if api_key := self.config.get("api_key") or os.environ.get("MESHF_VLM_API_KEY"):
            headers["Authorization"] = f"Bearer {api_key}"
        request = Request(endpoint, data=json.dumps(body).encode(), headers=headers)
        with model_http_opener(endpoint).open(
            request, timeout=self.config.get("timeout_sec", 120)
        ) as response:
            message = json.load(response)["choices"][0]["message"]["content"]
        if not isinstance(message, str):
            raise TypeError("VLM response content must be text")
        return message

    @cached_property
    def _local_backend(self) -> tuple[Any, Any, str]:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        dtype = self.config.get(
            "dtype", "bfloat16" if str(device).startswith("cuda") else "float32"
        )
        model = (
            AutoModelForImageTextToText.from_pretrained(
                self.model_path, torch_dtype=getattr(torch, dtype)
            )
            .to(device)
            .eval()
        )
        processor = AutoProcessor.from_pretrained(self.model_path)
        processor.tokenizer.padding_side = "left"
        return model, processor, device

    def _generate_local(self, images: list[Image.Image], prompts: list[str]) -> list[str]:
        responses, self._local_usage = self.generate_local_messages(
            [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                for prompt in prompts
            ],
            images,
            self.max_tokens,
        )
        return responses

    def generate_local_messages(
        self, messages: list[list[dict]], images: list[Image.Image], max_tokens: int,
    ) -> tuple[list[str], list[dict[str, int]]]:
        import torch

        model, processor, device = self._local_backend
        texts = [
            processor.apply_chat_template(item, tokenize=False, add_generation_prompt=True)
            for item in messages
        ]
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
        prompt_counts = inputs.attention_mask.sum(dim=1).tolist()
        merge = processor.image_processor.merge_size
        image_counts = (inputs.image_grid_thw.prod(dim=1) // merge**2).tolist()
        inputs = inputs.to(device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        generated = output[:, inputs.input_ids.shape[1] :].tolist()
        eos = model.generation_config.eos_token_id
        stop_tokens = {eos} if isinstance(eos, int) else set(eos or [])
        usage = []
        for prompt, image, ids in zip(prompt_counts, image_counts, generated, strict=True):
            completion = next((i + 1 for i, token in enumerate(ids) if token in stop_tokens),
                              len(ids))
            usage.append({
                "prompt_tokens": prompt, "image_tokens": image,
                "completion_tokens": completion, "total_tokens": prompt + completion,
            })
        return processor.batch_decode(generated, skip_special_tokens=True), usage

    def _annotate_batch(self, records: list[AssetRecord]) -> None:
        started = time.perf_counter()
        images = []
        prompts = []
        for record in records:
            if record.render is None:
                raise ValueError(f"Asset {record.asset_id!r} has no render bundle")
            images.append(_contact_sheet(record.render, self.image_size))
            prompts.append(_prompt(record, self.include_geometry))

        results: dict[int, AnnotationRecord] = {}
        usages: dict[int, dict[str, int]] = {}
        errors: dict[int, Exception] = {}
        pending = list(range(len(records)))
        for attempt in range(self.retries + 1):
            if self.backend == "transformers":
                self._local_usage = []
                responses = dict(
                    zip(
                        pending,
                        self._generate_local(
                            [images[index] for index in pending],
                            [prompts[index] for index in pending],
                        ),
                        strict=True,
                    )
                )
                for index, usage in zip(pending, self._local_usage):
                    total = usages.setdefault(index, {})
                    for key, value in usage.items():
                        total[key] = total.get(key, 0) + value
            else:
                responses = {}
                for index in pending:
                    try:
                        responses[index] = self._generate_http(images[index], prompts[index])
                    except (
                        URLError,
                        TimeoutError,
                        KeyError,
                        IndexError,
                        ValueError,
                        TypeError,
                    ) as exc:
                        errors[index] = exc
            for index, response in responses.items():
                try:
                    results[index] = parse_annotation(
                        response, self.model_name, (time.perf_counter() - started) / len(records)
                    )
                except ValueError as exc:
                    errors[index] = exc
                    if attempt == 0:
                        prompts[index] += " Output valid JSON only, with every required key."
            pending = [index for index in pending if index not in results]
            if not pending:
                break
        if pending:
            index = pending[0]
            raise ValueError(f"Annotation failed for asset {records[index].asset_id!r}") from (
                errors[index]
            )
        for index, result in results.items():
            records[index].annotation = result
            if index in usages:
                records[index].extra["vlm_usage"] = usages[index]

    def process(self, record: AssetRecord) -> AssetRecord:
        return self.process_batch([record])[0]

    def process_batch(self, records: list[AssetRecord]) -> list[AssetRecord]:
        for offset in range(0, len(records), self.batch_size):
            self._annotate_batch(records[offset : offset + self.batch_size])
        return records
