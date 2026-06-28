from __future__ import annotations

import argparse
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any, Dict, Tuple

from openai import OpenAI
from tqdm import tqdm

DEFAULT_PROMPT = """You are given a chart image. Convert its data into a strict JSON with this schema:

{
  "title": "<string or N/A>",
  "values": {
    "<series_or_None>": {
      "<x_label_or_category>": "<numeric_or_text_value_as_string>",
      ...
    },
    ...
  }
}

Rules:
- If the chart has no legend/series, use the single key "None" inside "values".
- Keep numbers as strings (e.g., "12.3").
- Include all visible categories/years/labels on X-axis as keys.
- Do NOT add explanations or code. Output ONLY the JSON object.
"""


def encode_image(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1 :]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def _extract_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        char = text[i]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def parse_to_unified(content: str) -> dict[str, Any]:
    if not isinstance(content, str):
        return {"title": "N/A", "values": {}}

    cleaned = _strip_code_fences(content)
    json_str = _extract_json_object(cleaned) or cleaned
    try:
        data = json.loads(json_str)
    except Exception:
        return {"title": "N/A", "values": {}}

    title = data.get("title", "N/A")
    values = data.get("values", {})
    if not isinstance(title, str):
        title = "N/A"
    if not isinstance(values, dict):
        values = {}

    if values and all(not isinstance(v, dict) for v in values.values()):
        values = {"None": values}
    if "None" not in values and len(values) == 0:
        values["None"] = {}
    return {"title": title, "values": values}


def build_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    mime = "image/png"
    if suffix in {".jpg", ".jpeg"}:
        mime = "image/jpeg"
    elif suffix == ".webp":
        mime = "image/webp"
    return f"data:{mime};base64,{encode_image(image_path)}"


def resolve_image_path(image_folder: Path, image_rel: str) -> Path:
    rel_path = Path(image_rel)
    candidate = image_folder / rel_path
    if candidate.exists():
        return candidate

    if rel_path.parts and rel_path.parts[0] in {image_folder.name, "image", "images", "chartp_images"} and len(rel_path.parts) > 1:
        alt = image_folder / Path(*rel_path.parts[1:])
        if alt.exists():
            return alt

    raise FileNotFoundError(f"Cannot find image for {image_rel} under {image_folder}")


def call_gpt_on_item(
    idx: int,
    item: Dict[str, Any],
    *,
    client: OpenAI,
    image_folder: Path,
    model_name: str,
    prompt: str,
    timeout: int,
    max_retries: int,
) -> Tuple[int, Dict[str, Any]]:
    image_rel = item["image"]
    image_path = resolve_image_path(image_folder, image_rel)
    data_url = build_data_url(image_path)

    img_part = {"type": "image_url", "image_url": {"url": data_url}}
    text_part = {"type": "text", "text": prompt}

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": [text_part, img_part]}],
                timeout=timeout,
            )
            content = (resp.choices[0].message.content or "").strip()
            pred = parse_to_unified(content)
            return idx, {"image": image_rel, "pred": pred}
        except FileNotFoundError as exc:
            print(f"[{idx}] {exc}")
            return idx, {"image": image_rel, "pred": {"title": "N/A", "values": {}}}
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"[{idx}] {exc}")
            if attempt == max_retries:
                return idx, {"image": image_rel, "pred": {"title": "N/A", "values": {}}}
            time.sleep(min(2**attempt, 10))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ChartP-Bench with an OpenAI-compatible vision model.")
    parser.add_argument("--input-json", required=True, help="Path to chartp_annotations.json.")
    parser.add_argument("--image-folder", required=True, help="Path to chartp_images/.")
    parser.add_argument("--output-json", default=None, help="Where to write the predictions JSON.")
    parser.add_argument("--model-name", default="gpt-4o")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    client_kwargs: dict[str, Any] = {}
    if args.base_url:
        client_kwargs["base_url"] = args.base_url
    if args.api_key:
        client_kwargs["api_key"] = args.api_key
    client = OpenAI(**client_kwargs)

    input_json = Path(args.input_json).expanduser().resolve()
    image_folder = Path(args.image_folder).expanduser().resolve()
    if args.output_json:
        output_json = Path(args.output_json).expanduser().resolve()
    else:
        output_json = Path(__file__).resolve().parent / "outputs" / f"chartp_{args.model_name}.json"

    with input_json.open("r", encoding="utf-8") as f:
        dataset = json.load(f)
    if not isinstance(dataset, list):
        raise ValueError(f"Expected a list in {input_json}")

    results: list[dict[str, Any] | None] = [None] * len(dataset)
    completed = 0

    worker = partial(
        call_gpt_on_item,
        client=client,
        image_folder=image_folder,
        model_name=args.model_name,
        prompt=DEFAULT_PROMPT,
        timeout=args.timeout,
        max_retries=args.max_retries,
    )

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {executor.submit(worker, i, item): i for i, item in enumerate(dataset)}
            with tqdm(total=len(futures), desc=f"{args.model_name} evaluating (x{args.concurrency})") as pbar:
                for future in as_completed(futures):
                    idx, res = future.result()
                    results[idx] = res
                    completed += 1
                    pbar.update(1)
                    if completed % args.checkpoint_every == 0:
                        output_json.parent.mkdir(parents=True, exist_ok=True)
                        with output_json.open("w", encoding="utf-8") as f:
                            json.dump(results, f, indent=2, ensure_ascii=False)
    except KeyboardInterrupt:
        print("\n^C detected, saving partial results...")
    finally:
        for i in range(len(results)):
            if results[i] is None:
                results[i] = {"image": dataset[i]["image"], "pred": {"title": "N/A", "values": {}}}

        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(results)} predictions to {output_json}")


if __name__ == "__main__":
    main()
