import json
import re
import shutil
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Iterable

SAFE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


class PackError(ValueError):
    pass


def safe_pack_id(model_id: str) -> str:
    model_id = (model_id or "").strip()
    if not SAFE_ID.fullmatch(model_id):
        raise PackError("Model id must be 1–64 characters: letters, digits, '.', '_' or '-'")
    return model_id


def _root(models_dir: str) -> Path:
    path = Path(models_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def pack_dir(models_dir: str, model_id: str) -> Path:
    root = _root(models_dir)
    dest = (root / safe_pack_id(model_id)).resolve()
    if dest == root or root not in dest.parents:
        raise PackError("Invalid model path")
    return dest


def list_packs(models_dir: str, loaded_ids: Iterable[str]) -> list[dict]:
    loaded = set(loaded_ids)
    root = Path(models_dir)
    if not root.exists():
        return []
    packs = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        config_path = child / "model.json"
        item = {
            "id": child.name,
            "has_config": config_path.is_file(),
            "checkpoint_name": None,
            "checkpoint_present": False,
            "loaded": child.name in loaded,
            "engine": None,
            "method": None,
            "name": child.name,
            "files": sorted(p.name for p in child.iterdir() if p.is_file()),
        }
        if config_path.is_file():
            try:
                meta = json.loads(config_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                item["has_config"] = False
            else:
                if isinstance(meta, dict):
                    item["checkpoint_name"] = meta.get("checkpoint_name")
                    item["engine"] = meta.get("engine")
                    item["method"] = meta.get("method")
                    item["name"] = meta.get("name") or child.name
        if item["checkpoint_name"]:
            item["checkpoint_present"] = (child / str(item["checkpoint_name"])).is_file()
        packs.append(item)
    return packs


def _assert_inside(root: Path, target: Path) -> None:
    root = root.resolve()
    target = target.resolve()
    if target != root and root not in target.parents:
        raise PackError("Path escapes models directory")


def _unwrap_single_root(dest: Path) -> None:
    entries = [p for p in dest.iterdir() if p.name not in (".", "..")]
    if len(entries) == 1 and entries[0].is_dir() and not (dest / "model.json").is_file():
        inner = entries[0]
        for child in inner.iterdir():
            shutil.move(str(child), str(dest / child.name))
        inner.rmdir()


def _require_model_json(dest: Path) -> None:
    if not (dest / "model.json").is_file():
        raise PackError("Pack must contain model.json")


def install_zip(models_dir: str, model_id: str, zip_bytes: bytes, max_uncompressed: int) -> str:
    dest_id = safe_pack_id(model_id)
    dest = pack_dir(models_dir, dest_id)
    incoming = dest.parent / f".incoming-{dest_id}"
    if incoming.exists():
        shutil.rmtree(incoming)
    incoming.mkdir(parents=True)

    try:
        try:
            zf = zipfile.ZipFile(BytesIO(zip_bytes))
        except zipfile.BadZipFile as exc:
            raise PackError("Not a valid zip file") from exc
        with zf:
            total = 0
            for info in zf.infolist():
                if info.is_dir():
                    continue
                total += max(info.file_size, 0)
                if total > max_uncompressed:
                    raise PackError("Uncompressed zip exceeds maximum size")
                name = info.filename.replace("\\", "/")
                if name.startswith("/") or ".." in Path(name).parts:
                    raise PackError("Illegal path in zip")
                target = (incoming / name).resolve()
                _assert_inside(incoming, target)
                if name.endswith("/"):
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
        _unwrap_single_root(incoming)
        _require_model_json(incoming)
        if dest.exists():
            shutil.rmtree(dest)
        incoming.rename(dest)
    except Exception:
        if incoming.exists():
            shutil.rmtree(incoming, ignore_errors=True)
        raise
    return dest_id


def install_files(models_dir: str, model_id: str, files: list[tuple[str, bytes]]) -> str:
    dest_id = safe_pack_id(model_id)
    dest = pack_dir(models_dir, dest_id)
    incoming = dest.parent / f".incoming-{dest_id}"
    if incoming.exists():
        shutil.rmtree(incoming)
    incoming.mkdir(parents=True)
    try:
        if not files:
            raise PackError("No files uploaded")
        for filename, content in files:
            name = Path(filename.replace("\\", "/")).name
            if not name or name in (".", ".."):
                raise PackError("Illegal filename")
            target = (incoming / name).resolve()
            _assert_inside(incoming, target)
            target.write_bytes(content)
        _require_model_json(incoming)
        if dest.exists():
            shutil.rmtree(dest)
        incoming.rename(dest)
    except Exception:
        if incoming.exists():
            shutil.rmtree(incoming, ignore_errors=True)
        raise
    return dest_id


def delete_pack(models_dir: str, model_id: str) -> None:
    dest = pack_dir(models_dir, model_id)
    if not dest.exists():
        raise FileNotFoundError(model_id)
    shutil.rmtree(dest)
