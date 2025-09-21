#!/usr/bin/env python3
"""
Simple animator that creates a 4x2 grid of images using text-to-image generation
for the first image and image-to-image generation for subsequent images.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fal_client import (
    fal_generate_edit,
    fal_text_to_image,
    list_presets as fal_list_presets,
    set_preset as fal_set_preset,
    current_preset as fal_current_preset,
)


RUN_ROOT = Path("images")
DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512

# Global variable to store the session directory when specified via command line
SESSION_DIR = None
CURRENT_MODEL: Optional[str] = None

MODEL_STATE_FILE = RUN_ROOT / ".current_model"


# ---------------------------------------------------------------------------
# FastAPI setup
# ---------------------------------------------------------------------------
app = FastAPI(title="Simple Image Grid Generator", version="1.0.0")


@app.on_event("startup")
async def _ensure_storage_dir() -> None:
    RUN_ROOT.mkdir(exist_ok=True)
    try:
        _get_current_model()
    except Exception as exc:
        print(f"[anim] Warning: failed to initialize model selection: {exc}")


app.mount("/images", StaticFiles(directory=RUN_ROOT), name="images")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    index: int = Field(..., ge=0, le=7)


# ---------------------------------------------------------------------------
# Helpers for filesystem state
# ---------------------------------------------------------------------------
def _random_session_id(length: int = 4) -> str:
    import random
    import string
    return "".join(random.choice(string.ascii_lowercase) for _ in range(length))


def _get_current_session_dir(force_new: bool = False) -> Path:
    """Get the current session directory, creating one if it doesn't exist."""
    global SESSION_DIR

    # Reuse active session when available unless a new one is explicitly requested
    if not force_new and SESSION_DIR:
        if SESSION_DIR.exists():
            return SESSION_DIR
        print(f"[anim] Warning: Specified session directory {SESSION_DIR} does not exist, creating new session")
        SESSION_DIR = None

    session_file = RUN_ROOT / ".current_session"
    RUN_ROOT.mkdir(exist_ok=True)

    # Check if we have an active session persisted on disk
    if not force_new and session_file.exists():
        try:
            session_id = session_file.read_text().strip()
            session_dir = RUN_ROOT / session_id
            if session_dir.exists():
                SESSION_DIR = session_dir
                return session_dir
        except Exception:
            pass

    # Create a brand-new session
    for _ in range(4096):
        session_id = _random_session_id(6)  # Shorter ID for sessions
        candidate = RUN_ROOT / session_id
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=True)
            (candidate / ".down").mkdir(parents=True, exist_ok=True)
            (candidate / ".up").mkdir(parents=True, exist_ok=True)
            session_file.write_text(session_id)
            SESSION_DIR = candidate
            return candidate
    raise RuntimeError("failed to allocate a unique session directory under images/")


def _save_image(session_dir: Path, index: int, image_bytes: bytes, prompt: str, upload_bytes: Optional[bytes] = None) -> None:
    """Save an image and its metadata."""
    # Save the final image (processed/generated)
    image_path = session_dir / f"image_{index:02d}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(image_bytes)

    # Save the raw downloaded image from FAL
    down_path = session_dir / ".down" / f"image_{index:02d}.png"
    down_path.write_bytes(image_bytes)

    # Save the uploaded image (what was sent to FAL for processing)
    if upload_bytes is not None:
        up_path = session_dir / ".up" / f"image_{index:02d}.png"
        up_path.write_bytes(upload_bytes)

    # Save metadata
    metadata_path = session_dir / f"image_{index:02d}.json"
    metadata = {"prompt": prompt, "index": index}
    metadata_path.write_text(json.dumps(metadata, indent=2))


def _get_image_url(session_dir: Path, index: int) -> Optional[str]:
    """Get the URL for a saved image."""
    image_path = session_dir / f"image_{index:02d}.png"
    if image_path.exists():
        return f"/images/{session_dir.name}/image_{index:02d}.png"
    return None


def _get_session_images(session_dir: Path) -> Dict[str, Any]:
    """Get all images and metadata for a session."""
    images = []
    for i in range(8):
        image_url = _get_image_url(session_dir, i)
        metadata_path = session_dir / f"image_{i:02d}.json"
        prompt = "No prompt yet"

        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text())
                prompt = metadata.get("prompt", "No prompt yet")
            except:
                pass

        images.append({
            "index": i,
            "image_url": image_url,
            "prompt": prompt
        })

    return {"images": images, "session_id": session_dir.name}


def _get_available_models() -> List[Dict[str, str]]:
    models = fal_list_presets()
    if not models:
        raise RuntimeError("no FAL presets available")
    return models


def _set_current_model(model_id: str) -> str:
    """Persist and activate the chosen model."""
    global CURRENT_MODEL

    valid_ids = {model["id"] for model in _get_available_models()}
    if model_id not in valid_ids:
        raise ValueError(f"Unknown model '{model_id}'")

    fal_set_preset(model_id)

    CURRENT_MODEL = model_id
    RUN_ROOT.mkdir(exist_ok=True)
    MODEL_STATE_FILE.write_text(model_id)
    return CURRENT_MODEL


def _get_current_model() -> str:
    """Return the active model, loading from disk if needed."""
    global CURRENT_MODEL

    valid_models = _get_available_models()
    valid_ids = {model["id"] for model in valid_models}

    if CURRENT_MODEL and CURRENT_MODEL in valid_ids:
        return CURRENT_MODEL

    RUN_ROOT.mkdir(exist_ok=True)
    if MODEL_STATE_FILE.exists():
        try:
            stored = MODEL_STATE_FILE.read_text().strip()
            if stored in valid_ids:
                CURRENT_MODEL = stored
                fal_set_preset(stored)
                return CURRENT_MODEL
        except Exception:
            pass

    default_model = fal_current_preset()
    if default_model not in valid_ids:
        default_model = valid_models[0]["id"]
    CURRENT_MODEL = default_model
    fal_set_preset(default_model)
    MODEL_STATE_FILE.write_text(default_model)
    return CURRENT_MODEL


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.post("/api/test-fal")
async def test_fal_api():
    """Test the FAL API connection and get detailed error information."""
    try:
        print("[test-fal] === TESTING FAL API CONNECTION ===")

        # Test text-to-image with a simple prompt
        test_prompt = "a simple test image"
        print(f"[test-fal] Testing text-to-image with prompt: '{test_prompt}'")

        result = await fal_text_to_image(test_prompt, width=256, height=256)
        if result:
            print(f"[test-fal] SUCCESS: Text-to-image test generated {len(result)} bytes")
            return {"status": "success", "bytes": len(result), "type": "text-to-image"}
        else:
            print("[test-fal] FAILED: Text-to-image test returned None")
            return {"status": "failed", "error": "Text-to-image returned None", "type": "text-to-image"}

    except Exception as e:
        print(f"[test-fal] EXCEPTION: {e}")
        import traceback
        print(f"[test-fal] TRACEBACK: {traceback.format_exc()}")
        return {"status": "error", "error": str(e), "type": "exception"}


@app.get("/api/sessions")
async def get_available_sessions() -> Dict[str, Any]:
    """Get all available session directories."""
    sessions = []
    if RUN_ROOT.exists():
        for item in RUN_ROOT.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                # Check if directory has images
                has_images = any((item / f"image_{i:02d}.png").exists() for i in range(8))
                sessions.append({
                    "name": item.name,
                    "has_images": has_images
                })
    return {"sessions": sessions}


@app.post("/api/session/{session_name}")
async def switch_session(session_name: str) -> Dict[str, Any]:
    """Switch to a different session directory."""

    global SESSION_DIR

    if session_name == "new":
        session_dir = _get_current_session_dir(force_new=True)
    else:
        # Switch to existing session
        candidate = RUN_ROOT / session_name
        if candidate.exists() and candidate.is_dir():
            SESSION_DIR = candidate
            # Ensure expected subdirectories exist for consistency
            (candidate / ".down").mkdir(parents=True, exist_ok=True)
            (candidate / ".up").mkdir(parents=True, exist_ok=True)
            RUN_ROOT.mkdir(exist_ok=True)
            (RUN_ROOT / ".current_session").write_text(session_name)
            session_dir = SESSION_DIR
        else:
            raise HTTPException(status_code=404, detail=f"Session '{session_name}' not found")

    return _get_session_images(session_dir)


@app.get("/api/session")
async def get_session_images() -> Dict[str, Any]:
    """Get all images and metadata for the current session."""
    session_dir = _get_current_session_dir()
    return _get_session_images(session_dir)


@app.get("/api/models")
async def get_models() -> Dict[str, Any]:
    """List available models and indicate the active one."""
    try:
        current = _get_current_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"models": _get_available_models(), "current": current}


@app.post("/api/models/{model_id}")
async def switch_model(model_id: str) -> Dict[str, Any]:
    """Switch between available generation models."""
    try:
        current = _set_current_model(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"current": current}


@app.post("/api/generate")
async def generate_image(payload: GenerateRequest) -> Dict[str, Any]:
    """Generate an image at the specified index."""
    # Get the current session directory (reuses existing or creates new)
    session_dir = _get_current_session_dir()

    index = payload.index
    prompt = payload.prompt

    try:
        print(f"[anim] === GENERATING IMAGE {index} ===")
        print(f"[anim] Prompt: {prompt}")
        print(f"[anim] Session directory: {session_dir}")

        # CRYSTAL CLEAR LOGIC:
        # - Index 0: ALWAYS use text-to-image (first image or regenerating first image)
        # - Index > 0: Use image-to-image with IMMEDIATE previous frame (index-1), otherwise error

        # Check for immediate previous frame for non-first frames
        previous_image_bytes = None
        if index > 0:
            # Look specifically for the immediate previous frame (index-1)
            expected_prev_index = index - 1
            print(f"[anim] Index {index} detected - checking for immediate previous frame (index {expected_prev_index})...")

            # Check main directory first
            prev_image_path = session_dir / f"image_{expected_prev_index:02d}.png"
            if prev_image_path.exists():
                previous_image_bytes = prev_image_path.read_bytes()
                print(f"[anim] Found previous image at index {expected_prev_index} in main directory ({len(previous_image_bytes)} bytes)")
            else:
                # Check .down directory
                down_image_path = session_dir / ".down" / f"image_{expected_prev_index:02d}.png"
                if down_image_path.exists():
                    previous_image_bytes = down_image_path.read_bytes()
                    print(f"[anim] Found previous image at index {expected_prev_index} in .down directory ({len(previous_image_bytes)} bytes)")
                else:
                    # Immediate previous frame not found - return error
                    raise HTTPException(
                        status_code=400,
                        detail=f"Previous frame (index {expected_prev_index}) is not present. Please generate frame {expected_prev_index} first."
                    )

        # Generate the image
        if index == 0:
            # FIRST IMAGE: ALWAYS use text-to-image
            print(f"[anim] Using TEXT-TO-IMAGE for index {index}")
            image_bytes = await fal_text_to_image(prompt, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT)
            if not image_bytes:
                raise HTTPException(status_code=502, detail="FAILED: Text-to-image generation returned no image data")
            print(f"[anim] SUCCESS: Text-to-image generated {len(image_bytes)} bytes")

            # For text-to-image, upload_bytes is None (no input image was uploaded)
            upload_bytes = None

        else:
            # INDEX > 0: Use image-to-image with immediate previous frame
            print(f"[anim] Using IMAGE-TO-IMAGE with previous image")
            # For image-to-image, upload_bytes is the previous image that gets sent to FAL
            upload_bytes = previous_image_bytes
            image_bytes = await fal_generate_edit(previous_image_bytes, prompt)
            if not image_bytes:
                raise HTTPException(status_code=502, detail="FAILED: Image-to-image generation returned no image data")
            print(f"[anim] SUCCESS: Image-to-image generated {len(image_bytes)} bytes")

        # Save the image and metadata
        print(f"[anim] Saving image {index} to {session_dir}")
        _save_image(session_dir, index, image_bytes, prompt, upload_bytes)

        # Return the image URL
        image_url = _get_image_url(session_dir, index)
        if not image_url:
            print(f"[anim] WARNING: Failed to generate image URL")

        return {"image_url": image_url, "index": index, "prompt": prompt}

    except HTTPException:
        raise
    except Exception as exc:
        print(f"[anim] UNEXPECTED ERROR: {exc}")
        import traceback
        print(f"[anim] TRACEBACK: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Generation error: {exc}") from exc


# ---------------------------------------------------------------------------
# HTML UI (simple 4x2 grid interface)
# ---------------------------------------------------------------------------
INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Simple Image Grid Generator</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 0; background: #f5f5f5; color: #333; }
    h1 { margin: 0; padding: 20px 24px; background: #2c3e50; color: white; text-align: center; position: relative; }
    .session-selector { position: absolute; top: 20px; left: 24px; display: flex; gap: 12px; align-items: center; }
    .session-selector select {
      padding: 8px 12px; border-radius: 6px; border: 2px solid #34495e;
      background: white; color: #2c3e50; font-weight: 600; min-width: 150px;
    }
    main { padding: 20px; max-width: 1400px; margin: 0 auto; display: flex; gap: 24px; }
    .sidebar { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); width: 300px; flex-shrink: 0; }
    .content { background: white; border-radius: 12px; padding: 24px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); flex: 1; }
    .sidebar h3 { margin-top: 0; color: #2c3e50; }
    .prompt-suggestion { background: #f8f9fa; border: 2px solid #e9ecef; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
    .prompt-text { font-family: monospace; font-size: 0.9rem; line-height: 1.4; color: #495057; margin-bottom: 12px; }
    .copy-btn { padding: 8px 16px; background: #28a745; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 0.9rem; }
    .copy-btn:hover { background: #218838; }

    .input-section { margin-bottom: 24px; }
    .input-section h2 { margin-top: 0; color: #2c3e50; }
    textarea {
      width: 100%; padding: 12px; border-radius: 8px; border: 2px solid #ddd;
      background: white; color: #333; font-size: 1rem; resize: vertical; min-height: 80px;
    }
    button {
      padding: 12px 24px; background: #3498db; color: white; border: none; border-radius: 8px;
      font-weight: 600; cursor: pointer; font-size: 1rem; margin-top: 12px;
    }
    button:hover:not(:disabled) { background: #2980b9; }
    button:disabled { background: #bdc3c7; cursor: not-allowed; }

    .grid { display: grid; grid-template-columns: repeat(4, 1fr); grid-template-rows: repeat(2, auto); gap: 20px; margin-top: 24px; }
    .grid-item {
      background: white; border: 2px solid #ecf0f1; border-radius: 12px; padding: 16px;
      box-shadow: 0 2px 8px rgba(0,0,0,0.1); transition: transform 0.2s ease;
    }
    .grid-item:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,0.15); }
    .grid-item.completed { border-color: #27ae60; background: #f8fff8; }
    .grid-item.selected { border-color: #3498db; background: #ebf5fb; box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.3); }

    .image-container { width: 100%; aspect-ratio: 1 / 1; border-radius: 8px; border: 2px dashed #bdc3c7;
      background: #f8f9fa; display: flex; align-items: center; justify-content: center;
      overflow: hidden; margin-bottom: 12px; position: relative; }
    .image-container img { max-width: 100%; max-height: 100%; display: block; }
    .image-container .placeholder { color: #7f8c8d; font-size: 0.9rem; text-align: center; }

    .prompt-input {
      width: 100%; padding: 8px; border-radius: 6px; border: 1px solid #ddd;
      background: white; color: #333; font-size: 0.85rem; resize: vertical; min-height: 60px;
      font-family: inherit;
    }
    .prompt-input:focus {
      outline: none; border-color: #3498db; box-shadow: 0 0 0 2px rgba(52, 152, 219, 0.2);
    }
    .box-actions { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
    .generate-btn { padding: 6px 12px; background: #3498db; color: white; border: none; border-radius: 4px;
      font-weight: 600; cursor: pointer; font-size: 0.8rem; }
    .generate-btn:hover:not(:disabled) { background: #2980b9; }
    .generate-btn:disabled { background: #bdc3c7; cursor: not-allowed; }
    .grid-index { font-weight: bold; color: #2c3e50; margin-bottom: 8px; }

    .status { margin-top: 16px; padding: 12px; border-radius: 8px; font-weight: 500; }
    .status.loading { background: #e8f4fd; color: #3498db; }
    .status.success { background: #d4edda; color: #155724; }
    .status.error { background: #f8d7da; color: #721c24; }

    .box-status { margin-top: 8px; padding: 6px; border-radius: 4px; font-weight: 500; font-size: 0.8rem; display: none; }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <h1>Simple Image Grid Generator
    <div class="session-selector">
      <select id="session-select">
        <option value="">Loading sessions...</option>
      </select>
      <select id="model-select">
        <option value="">Loading models...</option>
      </select>
    </div>
  </h1>
  <main>
    <div class="sidebar">
      <h3>Prompt Suggestions</h3>
      <div class="prompt-suggestion">
        <div class="prompt-text">a sleek tanto sword, pixel art style, transparent background</div>
        <button class="copy-btn" onclick="copyPrompt()">Copy to All Boxes</button>
      </div>
      <div class="prompt-suggestion">
        <div class="prompt-text">a magical sword with glowing runes, fantasy art style, dark background</div>
        <button class="copy-btn" onclick="copyToSingleBox('a magical sword with glowing runes, fantasy art style, dark background')">Copy This Prompt</button>
      </div>
      <div class="prompt-suggestion">
        <div class="prompt-text">a cute cartoon robot, colorful design, white background</div>
        <button class="copy-btn" onclick="copyToSingleBox('a cute cartoon robot, colorful design, white background')">Copy This Prompt</button>
      </div>
      <div class="prompt-suggestion">
        <div class="prompt-text">a beautiful mountain landscape, digital art style, sunset colors</div>
        <button class="copy-btn" onclick="copyToSingleBox('a beautiful mountain landscape, digital art style, sunset colors')">Copy This Prompt</button>
      </div>
    </div>
    <div class="content">
      <div class="grid" id="image-grid"></div>
    </div>
  </main>

  <script>
    const state = {
      images: new Array(8).fill(null),
      prompts: new Array(8).fill('')
    };

    const gridEl = document.getElementById('image-grid');
    const sessionSelect = document.getElementById('session-select');
    const modelSelect = document.getElementById('model-select');

    // Load available models into dropdown
    async function loadModels() {
      if (!modelSelect) {
        return;
      }
      try {
        const response = await fetch('/api/models');
        if (response.ok) {
          const data = await response.json();
          modelSelect.innerHTML = '';

          data.models.forEach(model => {
            const option = document.createElement('option');
            option.value = model.id;
            option.textContent = model.label;
            modelSelect.appendChild(option);
          });

          if (data.current) {
            modelSelect.value = data.current;
          }
        }
      } catch (error) {
        console.log('Error loading models:', error);
      }
    }

    // Load available sessions into dropdown
    async function loadSessions() {
      if (!sessionSelect) {
        return;
      }
      try {
        const response = await fetch('/api/sessions');
        if (response.ok) {
          const data = await response.json();
          sessionSelect.innerHTML = '<option value="new">Create New Session</option>';

          data.sessions.forEach(session => {
            const option = document.createElement('option');
            option.value = session.name;
            option.textContent = `${session.name}${session.has_images ? ' (has images)' : ' (empty)'}`;
            if (session.has_images) {
              option.style.fontWeight = 'bold';
            }
            sessionSelect.appendChild(option);
          });

          // Get current session and select it
          const currentResponse = await fetch('/api/session');
          if (currentResponse.ok) {
            const currentData = await currentResponse.json();
            sessionSelect.value = currentData.session_id;
          }
        }
      } catch (error) {
        console.log('Error loading sessions:', error);
      }
    }

    // Handle session change
    async function changeSession(sessionName) {
      try {
        const response = await fetch(`/api/session/${sessionName}`, {
          method: 'POST'
        });

        if (response.ok) {
          const sessionData = await response.json();

          // Update state with new session data
          for (let i = 0; i < sessionData.images.length; i++) {
            const imageData = sessionData.images[i];
            if (imageData.image_url) {
              state.images[i] = imageData.image_url;
            } else {
              state.images[i] = null;
            }
            if (imageData.prompt && imageData.prompt !== 'No prompt yet') {
              state.prompts[i] = imageData.prompt;
            } else {
              state.prompts[i] = '';
            }
          }

          updateGrid();
          console.log('Switched to session:', sessionData.session_id);

          if (sessionSelect) {
            const hasImages = sessionData.images.some(image => Boolean(image.image_url));
            let option = sessionSelect.querySelector(`option[value="${sessionData.session_id}"]`);
            if (!option) {
              option = document.createElement('option');
              option.value = sessionData.session_id;
              sessionSelect.appendChild(option);
            }
            option.textContent = `${sessionData.session_id}${hasImages ? ' (has images)' : ' (empty)'}`;
            sessionSelect.value = sessionData.session_id;
          }
        } else {
          const error = await response.json();
          alert(`Error switching session: ${error.detail}`);
        }
      } catch (error) {
        console.log('Error changing session:', error);
        alert('Error switching session');
      }
    }

    async function changeModel(modelId) {
      if (!modelId) {
        return;
      }
      try {
        const response = await fetch(`/api/models/${modelId}`, {
          method: 'POST'
        });

        if (response.ok) {
          const data = await response.json();
          if (modelSelect && data.current) {
            modelSelect.value = data.current;
          }
          console.log('Switched to model:', data.current);
        } else {
          const error = await response.json().catch(() => ({ detail: 'Unable to switch model' }));
          alert(`Error switching model: ${error.detail}`);
        }
      } catch (error) {
        console.log('Error switching model:', error);
        alert('Error switching model');
      }
    }

    // Load existing session data on page load
    async function loadSessionData() {
      try {
        const response = await fetch('/api/session');
        if (response.ok) {
          const sessionData = await response.json();
          const images = sessionData.images;

          for (let i = 0; i < images.length; i++) {
            const imageData = images[i];
            if (imageData.image_url) {
              state.images[i] = imageData.image_url;
            }
            if (imageData.prompt && imageData.prompt !== 'No prompt yet') {
              state.prompts[i] = imageData.prompt;
            }
          }

          updateGrid();
          console.log('Loaded session data:', sessionData.session_id);
        }
      } catch (error) {
        console.log('No existing session data to load');
      }
    }

    function showBoxStatus(boxIndex, message, type = 'loading') {
      const box = gridEl.children[boxIndex];
      if (!box) return;

      let statusEl = box.querySelector('.box-status');
      if (!statusEl) {
        statusEl = document.createElement('div');
        statusEl.className = 'box-status';
        box.appendChild(statusEl);
      }

      statusEl.textContent = message;
      statusEl.className = `box-status status ${type}`;
      statusEl.style.display = 'block';
    }

    function hideBoxStatus(boxIndex) {
      const box = gridEl.children[boxIndex];
      if (!box) return;

      const statusEl = box.querySelector('.box-status');
      if (statusEl) {
        statusEl.style.display = 'none';
      }
    }

    function updateGrid() {
      gridEl.innerHTML = '';
      for (let i = 0; i < 8; i++) {
        const item = document.createElement('div');
        item.className = `grid-item${state.images[i] ? ' completed' : ''}`;
        item.dataset.index = i;

        const indexEl = document.createElement('div');
        indexEl.className = 'grid-index';
        indexEl.textContent = `Box ${i + 1}`;

        const imageContainer = document.createElement('div');
        imageContainer.className = 'image-container';

        const promptInput = document.createElement('textarea');
        promptInput.className = 'prompt-input';
        promptInput.placeholder = 'Enter prompt for this image...';
        promptInput.value = state.prompts[i] || '';

        const actionsDiv = document.createElement('div');
        actionsDiv.className = 'box-actions';

        const generateBtn = document.createElement('button');
        generateBtn.className = 'generate-btn';
        generateBtn.textContent = 'Generate';
        generateBtn.dataset.index = i;

        if (state.images[i]) {
          const img = document.createElement('img');
          img.src = state.images[i];
          img.alt = `Generated image ${i + 1}`;
          imageContainer.appendChild(img);
        } else {
          const placeholder = document.createElement('div');
          placeholder.className = 'placeholder';
          placeholder.textContent = 'No image yet';
          imageContainer.appendChild(placeholder);
        }

        // Add event listener for prompt input
        promptInput.addEventListener('input', (e) => {
          state.prompts[i] = e.target.value;
        });

        generateBtn.addEventListener('click', () => {
          generateImage(i);
        });

        actionsDiv.appendChild(generateBtn);
        item.appendChild(indexEl);
        item.appendChild(imageContainer);
        item.appendChild(promptInput);
        item.appendChild(actionsDiv);
        gridEl.appendChild(item);
      }
    }

    function canGenerateForBox(boxIndex) {
      return state.prompts[boxIndex] && state.prompts[boxIndex].trim().length > 0;
    }

    async function generateImage(boxIndex) {
      const prompt = state.prompts[boxIndex];
      if (!prompt || !prompt.trim()) {
        showBoxStatus(boxIndex, 'Please enter a prompt first.', 'error');
        return;
      }

      // Find the generate button for this box and disable it
      const box = gridEl.children[boxIndex];
      const generateBtn = box.querySelector('.generate-btn');
      generateBtn.disabled = true;
      generateBtn.textContent = 'Generating...';

      try {
        const response = await fetch('/api/generate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt: prompt.trim(), index: boxIndex })
        });

        if (!response.ok) {
          const errorData = await response.json().catch(() => ({ detail: 'Generation failed' }));
          throw new Error(errorData.detail || 'Generation failed');
        }

        const result = await response.json();
        state.images[boxIndex] = result.image_url;

        updateGrid();
        showBoxStatus(boxIndex, `Image ${boxIndex + 1} generated successfully!`, 'success');

        // Hide status after 2 seconds
        setTimeout(() => {
          hideBoxStatus(boxIndex);
        }, 2000);

      } catch (error) {
        showBoxStatus(boxIndex, error.message, 'error');
        generateBtn.textContent = 'Generate';
      } finally {
        generateBtn.disabled = false;
      }
    }


    function copyPrompt(specificPrompt) {
      const prompt = specificPrompt || 'a sleek tanto sword, pixel art style, transparent background';

      // Copy to all boxes
      for (let i = 0; i < 8; i++) {
        state.prompts[i] = prompt;

        // Update the textarea in each box
        const box = gridEl.children[i];
        if (box) {
          const textarea = box.querySelector('.prompt-input');
          if (textarea) {
            textarea.value = prompt;
          }

          // Update the prompt display
          const promptText = box.querySelector('.prompt-text');
          if (promptText) {
            promptText.textContent = prompt;
            promptText.style.display = 'block';
          }
        }
      }

      // Show success message
      alert(`Prompt copied to all boxes:\n"${prompt}"`);
    }

    function copyToSingleBox(prompt) {
      // Copy to currently selected box
      const selectedIndex = 0; // Default to first box
      state.prompts[selectedIndex] = prompt;

      // Update the textarea in the selected box
      const box = gridEl.children[selectedIndex];
      if (box) {
        const textarea = box.querySelector('.prompt-input');
        if (textarea) {
          textarea.value = prompt;
        }

        // Update the prompt display
        const promptText = box.querySelector('.prompt-text');
        if (promptText) {
          promptText.textContent = prompt;
          promptText.style.display = 'block';
        }
      }

      alert(`Prompt copied to box 1:\n"${prompt}"`);
    }

    // Initialize
    if (sessionSelect) {
      sessionSelect.addEventListener('change', (e) => {
        const selected = e.target.value;
        if (!selected) {
          return;
        }
        changeSession(selected);
      });
    }

    if (modelSelect) {
      modelSelect.addEventListener('change', (e) => {
        const selectedModel = e.target.value;
        if (!selectedModel) {
          return;
        }
        changeModel(selectedModel);
      });
    }

    loadModels()
      .then(() => loadSessions())
      .then(() => loadSessionData())
      .then(() => {
        updateGrid();
      }).catch(error => {
        console.log('Initialization error:', error);
        updateGrid();
      });
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Uvicorn entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Simple Image Grid Generator web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default 8000)")
    parser.add_argument("--session", help="Session directory to load (e.g., 'nishid' or full path)")
    args = parser.parse_args()

    # Store the session directory for global use
    if args.session:
        if Path(args.session).is_absolute():
            globals()['SESSION_DIR'] = Path(args.session)
        else:
            globals()['SESSION_DIR'] = RUN_ROOT / args.session

    uvicorn.run("animator:app", host=args.host, port=args.port, reload=False)
