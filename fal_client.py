import base64
import os
import time
from typing import Dict, List, Optional, Tuple

import httpx


_PRESETS: Dict[str, Dict[str, str]] = {
    "banana": {"label": "Nano Banana (text + image-to-image)"},
    "lightning": {"label": "SDXL Lightning (text + image-to-image)"},
}

_SELECTED_PRESET: Optional[str] = None


def list_presets() -> List[Dict[str, str]]:
    return [{"id": key, "label": meta["label"]} for key, meta in _PRESETS.items()]


def set_preset(preset: str) -> str:
    """Set the active preset explicitly and return it."""
    global _SELECTED_PRESET
    preset_key = preset.strip().lower()
    if preset_key not in _PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available: {list(_PRESETS.keys())}")
    _SELECTED_PRESET = preset_key
    print(f"[anim-fal] Active preset set to: {_SELECTED_PRESET}")
    return _SELECTED_PRESET


def current_preset() -> str:
    return _preset()


def _preset() -> str:
    global _SELECTED_PRESET
    if _SELECTED_PRESET:
        return _SELECTED_PRESET

    env_value = (os.environ.get("FAL_PRESET") or os.environ.get("USE_MODEL") or "banana").strip().lower()
    env_key = "banana" if env_value.startswith("banan") else "lightning"
    if env_key not in _PRESETS:
        env_key = "banana"
    _SELECTED_PRESET = env_key
    print(f"[anim-fal] Using preset: {_SELECTED_PRESET} (from env: {env_value})")
    return _SELECTED_PRESET


def _endpoints() -> Tuple[str, str]:
    # Returns (t2i_url, i2i_url)
    if _preset() == "banana":
        return (
            "https://fal.run/fal-ai/nano-banana",                   # T2I
            "https://fal.run/fal-ai/nano-banana/edit",              # I2I
        )
    else:
        return (
            "https://fal.run/fal-ai/fast-lightning-sdxl",           # T2I
            "https://fal.run/fal-ai/fast-lightning-sdxl/image-to-image",  # I2I
        )


def _parse_resp_json(obj: dict) -> Optional[bytes | str]:
    if not isinstance(obj, dict):
        return None
    if obj.get("image") and isinstance(obj["image"], dict) and obj["image"].get("data"):
        return base64.b64decode(obj["image"]["data"])  # inline base64 image
    if obj.get("images") and isinstance(obj["images"], list) and obj["images"]:
        first = obj["images"][0]
        if isinstance(first, dict) and first.get("url"):
            return first["url"]
    if obj.get("output") and isinstance(obj["output"], list) and obj["output"]:
        first = obj["output"][0]
        if isinstance(first, dict) and first.get("url"):
            return first["url"]
    if obj.get("image") and isinstance(obj["image"], dict) and obj["image"].get("url"):
        return obj["image"]["url"]
    return None


async def fal_generate_edit(png_image: bytes, prompt: str) -> Optional[bytes]:
    api_key = os.environ.get("FAL_API_KEY") or os.environ.get("FAL_KEY")
    if not api_key:
        print("[fal] ERROR: missing FAL_API_KEY", flush=True)
        return None

    _, i2i_url = _endpoints()
    headers = {"Authorization": f"Key {api_key}", "Content-Type": "application/json"}
    b64 = base64.b64encode(png_image).decode()
    data_url = f"data:image/png;base64,{b64}"
    payload = {"prompt": prompt, "image_urls": [data_url], "num_images": 1, "output_format": "png"}

    print(f"[anim-fal:i2i:{_preset()}] Starting image-to-image generation...")
    print(f"[anim-fal:i2i:{_preset()}] URL: {i2i_url}")
    print(f"[anim-fal:i2i:{_preset()}] Input image size: {len(png_image)} bytes")

    async with httpx.AsyncClient(timeout=120) as client:
        try:
            start = time.time()
            resp = await client.post(i2i_url, json=payload, headers=headers)
            elapsed = int((time.time() - start) * 1000)

            print(f"[anim-fal:i2i:{_preset()}] Response status: {resp.status_code}")
            print(f"[anim-fal:i2i:{_preset()}] Response time: {elapsed}ms")

            if not (200 <= resp.status_code < 300):
                print(f"[anim-fal:i2i:{_preset()}] ERROR: HTTP {resp.status_code}")
                return None

            ctype = resp.headers.get("content-type", "")
            body = await resp.aread()
            if "application/json" in ctype:
                try:
                    data = resp.json()
                except Exception as e:
                    print(f"[anim-fal:i2i:{_preset()}] ERROR parsing JSON response: {e}")
                    return None
                img_or_url = _parse_resp_json(data) if isinstance(data, dict) else None
                if isinstance(img_or_url, (bytes, bytearray)):
                    return bytes(img_or_url)
                if isinstance(img_or_url, str):
                    if img_or_url.startswith("data:"):
                        try:
                            head, b64data = img_or_url.split(",", 1)
                            return base64.b64decode(b64data)
                        except Exception:
                            pass
                    try:
                        got = await client.get(img_or_url)
                        got.raise_for_status()
                        return got.content
                    except Exception:
                        return None
            else:
                if body:
                    return body
        except Exception as e:
            print(f"[anim-fal:i2i:{_preset()}] Exception during request: {e}")
            return None
    return None


async def fal_text_to_image(prompt: str, width: int = 256, height: int = 256) -> Optional[bytes]:
    api_key = os.environ.get("FAL_API_KEY") or os.environ.get("FAL_KEY")
    if not api_key:
        print("[fal] ERROR: missing FAL_API_KEY", flush=True)
        return None

    t2i_url, _ = _endpoints()
    headers = {"Authorization": f"Key {api_key}", "Content-Type": "application/json"}

    # Use a standard payload format that should work with most FAL models
    payload = {
        "prompt": prompt,
        "image_size": "square_hd",
        "num_inference_steps": 4,
        "num_images": 1
    }

    print(f"[anim-fal:t2i:{_preset()}] Starting text-to-image generation...")
    print(f"[anim-fal:t2i:{_preset()}] URL: {t2i_url}")
    print(f"[anim-fal:t2i:{_preset()}] Prompt length: {len(prompt)} characters")

    async with httpx.AsyncClient(timeout=120) as client:
        try:
            resp = await client.post(t2i_url, json=payload, headers=headers)
            print(f"[anim-fal:t2i:{_preset()}] Response status: {resp.status_code}")

            if not (200 <= resp.status_code < 300):
                print(f"[anim-fal:t2i:{_preset()}] ERROR: HTTP {resp.status_code}")
                return None

            ctype = resp.headers.get("content-type", "")
            body = await resp.aread()
            if "application/json" in ctype:
                try:
                    data = resp.json()
                except Exception as e:
                    print(f"[anim-fal:t2i:{_preset()}] ERROR parsing JSON response: {e}")
                    return None
                img_or_url = _parse_resp_json(data) if isinstance(data, dict) else None
                if isinstance(img_or_url, (bytes, bytearray)):
                    return bytes(img_or_url)
                if isinstance(img_or_url, str):
                    try:
                        got = await client.get(img_or_url)
                        got.raise_for_status()
                        return got.content
                    except Exception:
                        return None
            else:
                if body:
                    return body
        except Exception as e:
            print(f"[anim-fal:t2i:{_preset()}] Exception during request: {e}")
            return None
    return None
