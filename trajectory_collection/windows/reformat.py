#!/usr/bin/env python3
"""Convert Windows collection.json episodes to the canonical OSReward schema.

The Windows collector writes one aggregate JSON file::

    collection.json
    screenshots/<episode-id>/step_<n>.png

This adapter emits one canonical ``<trace_id>.json`` per episode and copies
screenshots below ``<out_root>/<trace_id>/``.  Collection runs do not have a
validator score, so ``orm_label.score`` remains ``None`` and no success label
is inferred from the episode's ``done`` flag.

Usage::

    python reformat.py --collection_json results/collection.json \
        --out_root results/reformatted

For convenience, ``--result_dir`` may point at the directory containing
``collection.json``.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SOURCE = "osreward_windows"
PLATFORM = "Windows"
DEFAULT_SCREEN_WIDTH = 1920
DEFAULT_SCREEN_HEIGHT = 1200

# WAA/Navi actions are generally Python snippets. Keep the original command
# and extract coordinates when the snippet contains a common mouse operation.
_MOUSE_CALL_RE = r"(?:click|doubleClick|rightClick|moveTo|dragTo|mouseDown|mouseUp)"
_COORD_RE = re.compile(
    _MOUSE_CALL_RE + r"\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
)
_KEYWORD_COORD_RE = re.compile(
    _MOUSE_CALL_RE + r"\s*\([^)]*?\bx\s*=\s*(-?\d+(?:\.\d+)?)"
    r"[^)]*?\by\s*=\s*(-?\d+(?:\.\d+)?)"
)
_SCROLL_RE = re.compile(r"scroll\s*\(\s*(-?\d+(?:\.\d+)?)")


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _screen_size(metadata: Dict[str, Any]) -> Tuple[float, float]:
    value = metadata.get("screen_resolution") or metadata.get("screen_size")
    if isinstance(value, str):
        match = re.search(r"(\d+)\s*[xX]\s*(\d+)", value)
        if match:
            return float(match.group(1)), float(match.group(2))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError):
            pass
    return DEFAULT_SCREEN_WIDTH, DEFAULT_SCREEN_HEIGHT


def _relative(point: Tuple[float, float], width: float, height: float) -> Dict[str, List[float]]:
    x, y = point
    return {
        "absolute": [round(x), round(y)],
        "relative": [round(x / width, 6), round(y / height, 6)],
    }


def _action(value: Any, width: float, height: float) -> Tuple[Dict[str, Any], Optional[List[int]], Optional[List[List[int]]]]:
    """Return canonical action plus legacy 0..1000 coordinate fields."""
    command = "" if value is None else str(value)
    action: dict[str, Any] = {"type": "pyautogui", "command": command}
    matches = _KEYWORD_COORD_RE.findall(command) or _COORD_RE.findall(command)
    points = [(float(x), float(y)) for x, y in matches]
    if points:
        action["coordinates"] = [_relative(point, width, height) for point in points]
        first = points[0]
        coordinate = [round(first[0] / width * 1000), round(first[1] / height * 1000)]
        coordinate2 = (
            [[round(x / width * 1000), round(y / height * 1000)] for x, y in points[:2]]
            if len(points) > 1 else None
        )
        return action, coordinate, coordinate2
    scroll = _SCROLL_RE.search(command)
    if scroll:
        action["type"] = "scroll"
        action["amount"] = float(scroll.group(1))
    return action, None, None


def _copy_screenshot(source_ref: Any, collection_root: Path, out_root: Path, trace_id: str, index: int) -> Optional[str]:
    if not source_ref:
        return None
    destination_rel = Path(trace_id) / f"step_{index:04d}.png"
    destination = out_root / destination_rel
    destination.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(source_ref, str) and source_ref.startswith("data:image/"):
        try:
            encoded = source_ref.split(",", 1)[1]
            destination.write_bytes(base64.b64decode(encoded))
            return destination_rel.as_posix()
        except (IndexError, ValueError, binascii.Error) as exc:
            raise ValueError(f"invalid embedded screenshot for {trace_id} step {index}") from exc

    source = Path(str(source_ref))
    if source.is_absolute():
        resolved = source.resolve()
    else:
        resolved = (collection_root / source).resolve()
    if not resolved.is_file():
        print(f"  [warn] missing screenshot: {resolved}")
        return None
    shutil.copyfile(resolved, destination)
    return destination_rel.as_posix()


def process_episode(episode: Dict[str, Any], collection_root: Path, out_root: Path, metadata: Dict[str, Any]) -> Optional[Path]:
    steps = episode.get("steps")
    if not isinstance(steps, list) or not steps:
        return None
    trace_id = str(episode.get("id") or "episode")
    width, height = _screen_size(metadata)
    trajectory: List[Dict[str, Any]] = []

    for position, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        # The collector can record multiple actions with the same loop step.
        # Canonical indices must represent actual record order and be unique.
        index = position
        screenshot = _copy_screenshot(step.get("screenshot"), collection_root, out_root, trace_id, index)
        action, coordinate, coordinate2 = _action(step.get("action"), width, height)
        item: dict[str, Any] = {
            "step_index": index,
            "state": {"screenshot_path": screenshot} if screenshot else {},
            "screenshot_path": screenshot,
            "raw_response": step.get("response") or step.get("model_output") or "",
            "thought": step.get("model_output") or "",
            "action": action,
            "coordinate": coordinate,
            "coordinate2": coordinate2,
            "prm_label": {"is_error": False, "correction": None},
        }
        if step.get("info"):
            item["info"] = step["info"]
        trajectory.append(item)

    if not trajectory:
        return None
    record: Dict[str, Any] = {
        "trace_id": trace_id,
        "task_id": trace_id,
        "task_source": SOURCE,
        "platform": PLATFORM,
        "subdomain": "Windows 11",
        "environment_details": {
            "screen_resolution": f"{int(width)}x{int(height)}",
            "observation_type": metadata.get("observation_type", ""),
            "action_space": metadata.get("action_space", ""),
        },
        "instruction": episode.get("instruction", ""),
        "agent": metadata.get("agent_name", ""),
        "agent_metadata": {"model": metadata.get("model", "")},
        "trajectory": trajectory,
        "trajectory_length": len(trajectory),
        "orm_label": {"score": None, "binary_reward": None, "rationale": ""},
        "annotation_metadata": {},
    }
    output = out_root / f"{trace_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Reformat Windows collection.json into the unified OSReward schema.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--collection_json", type=Path, help="Path to collection.json")
    source.add_argument("--result_dir", type=Path, help="Directory containing collection.json")
    parser.add_argument("--out_root", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    collection_json = args.collection_json or (args.result_dir / "collection.json")
    if not collection_json.is_file():
        raise SystemExit(f"Collection JSON not found: {collection_json}")
    payload = _load(collection_json)
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        raise SystemExit(f"Expected an object with an 'episodes' list: {collection_json}")
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    converted = 0
    for episode in payload["episodes"]:
        if isinstance(episode, dict):
            output = process_episode(episode, collection_json.parent, out_root, metadata)
            if output:
                converted += 1
                print(f"[ok] {episode.get('id', 'episode')} -> {output}")
    print(f"Converted {converted}/{len(payload['episodes'])} episodes into {out_root}")


if __name__ == "__main__":
    main()
