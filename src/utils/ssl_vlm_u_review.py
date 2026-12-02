"""Frozen image review, exact payload cache and isolated local inference."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
import json
import math
import os


PROMPTS = {
    "P1": (
        "Inspect the marked region on this chest radiograph for [CLASS]. "
        "Does it show the named finding at that location? Return only the specified JSON. "
        "Use uncertain when location or image evidence is insufficient."
    ),
    "P2": (
        "Inspect the marked region, then check adjacent anatomy for overlap or normal structures "
        "that could mimic [CLASS]. Decide whether the marked site supports or rejects the named "
        "finding. If either location or finding is unclear, use uncertain. Return only the specified JSON."
    ),
}
SCHEMA = (
    '\nReturn one JSON object: {"verdict":"support|reject|uncertain","region":"yes|no|uncertain"}. '
    'Use "yes" for a clearly identified relevant region. Use "reject" only with evidence '
    'against the named finding in that region.'
)


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(data):
    return sha256(data).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return _stream_digest(stream)

def _stream_digest(stream):
    result = sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        result.update(chunk)
    return result.hexdigest()


def publish(path, data):
    """Publish without overwriting, including when two processes race."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _unique_keys(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON keys")
    return result


def parse_verdict(raw):
    try:
        value = json.loads(raw, object_pairs_hook=_unique_keys)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, dict) or set(value) != {"verdict", "region"}:
        return None
    if (value["verdict"] not in ("support", "reject", "uncertain")
            or value["region"] not in ("yes", "no", "uncertain")):
        return None
    return value["verdict"], value["region"]


def render(path, box, *, crop=False, control="real", donor=None):
    from PIL import Image, ImageDraw

    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("Bounding box must contain four finite coordinates")
    x1, y1, x2, y2 = box
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ValueError("Bounding box must be inside the original image")
    coordinate_scale = (1, 1)
    if control == "blank":
        image = Image.new("RGB", image.size)
    elif control == "shuffled":
        with Image.open(donor) as source:
            coordinate_scale = (source.width / width, source.height / height)
            image = source.convert("RGB").resize(image.size)
    elif control == "shifted":
        dx, dy = x2 - x1, y2 - y1
        options = [(0, y1), (width - dx, y1), (x1, 0), (x1, height - dy)]
        x, y = max(options, key=lambda point: abs(point[0] - x1) + abs(point[1] - y1))
        if max(abs(x - x1) / dx, abs(y - y1) / dy) < 1.0:
            raise ValueError("A disjoint shifted outline is unavailable")
        x1, y1, x2, y2 = x, y, x + dx, y + dy
    elif control != "real":
        raise ValueError(f"Unknown control: {control}")

    sx, sy = coordinate_scale
    coordinates = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
    if crop:
        pad_x, pad_y = (x2 - x1) * .25, (y2 - y1) * .25
        image = image.crop((max(0, math.floor(x1 - pad_x)), max(0, math.floor(y1 - pad_y)),
                            min(width, math.ceil(x2 + pad_x)), min(height, math.ceil(y2 + pad_y))))
    else:
        # On the full image only, add the outline after projecting to original space.
        ImageDraw.Draw(image).rectangle(
            (math.floor(x1), math.floor(y1), math.ceil(x2) - 1, math.ceil(y2) - 1),
            outline="red", width=max(2, round(.003 * min(width, height))),
        )
    image.info.clear()
    result = BytesIO()
    image.save(result, format="PNG")
    return result.getvalue(), coordinates


class ReviewCache:
    def __init__(self, root, *, role, provenance, generate=None, before_call=None):
        if role not in ("VAL_DEV", "VAL_GATE"):
            raise ValueError("Review cache must be assigned a validation role")
        self.root = Path(root) / role
        self.role = role
        self.provenance = provenance
        self.generate = generate
        self.before_call = before_call

    def review(self, image, prompt, *, crop, control, box, donor_id=None):
        request = {
            "role": self.role, "model": self.provenance, "image_sha256": digest(image),
            "prompt": prompt, "crop": crop, "control": control,
        }
        key = digest(json_bytes(request))
        path = self.root / (key + ".json")
        hit = path.exists()
        if not hit:
            if self.generate is None:
                raise FileNotFoundError(f"No cached response for {key}")
            attempts = []
            for _ in range(2):
                if self.before_call is not None:
                    self.before_call()
                raw, status, elapsed = self.generate(image, prompt)
                attempts.append({"raw": raw, "status": status, "seconds": elapsed})
                if status != "timeout":
                    break
            record = {"request": request, "raw": raw, "status": status, "seconds": elapsed,
                      "attempts": attempts}
            record["record_sha256"] = digest(json_bytes(record))
            # Transient failures are logged by the caller and may be retried.
            if status != "timeout":
                try:
                    publish(path, json_bytes(record))
                except FileExistsError:
                    hit = True
        if hit:
            record = json.loads(path.read_bytes())
            saved_digest = record.pop("record_sha256")
            if record["request"] != request or digest(json_bytes(record)) != saved_digest:
                raise ValueError(f"Cache integrity mismatch for {key}")
            record["record_sha256"] = saved_digest
        verdict = parse_verdict(record["raw"]) if record["status"] == "complete" else None
        return {
            "key": key, "cache_hit": hit, "box": list(box), "donor_id": donor_id,
            **record, "verdict": verdict,
        }


def local_medgemma(snapshot, *, max_tokens, timeout, expected_files):
    """Load only a local snapshot whose complete file inventory was locked."""
    snapshot = Path(snapshot)
    if not 1 <= max_tokens <= 128 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid locked decoding configuration")
    observed = {file.relative_to(snapshot).as_posix(): file_digest(file)
                for file in snapshot.rglob("*") if file.is_file()}
    if not expected_files or observed != expected_files:
        raise ValueError("VLM snapshot files differ from the locked inventory")

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Local VLM inference requires CUDA with BF16 support")
    options = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(str(snapshot), **options)
    model = AutoModelForImageTextToText.from_pretrained(
        str(snapshot), torch_dtype=torch.bfloat16, **options,
    ).to("cuda").eval()

    def generate(image, prompt):
        started = monotonic()
        with Image.open(BytesIO(image)) as source:
            rgb = source.convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": rgb},
            {"type": "text", "text": prompt},
        ]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt",
        )
        inputs = {key: value.to("cuda", dtype=torch.bfloat16) if value.is_floating_point()
                  else value.to("cuda") for key, value in inputs.items()}
        remaining = timeout - (monotonic() - started)
        if remaining <= 0:
            return "", "timeout", monotonic() - started
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                    num_beams=1, max_time=remaining)
        elapsed = monotonic() - started
        new_tokens = output[0, inputs["input_ids"].shape[-1]:]
        response = processor.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return response, "timeout" if elapsed >= timeout else "complete", elapsed

    return generate
