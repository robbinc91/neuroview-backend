import io
import json
import zipfile
from pathlib import Path

import pytest

from packs import PackError, delete_pack, install_files, install_zip, list_packs, safe_pack_id


def test_safe_pack_id_rejects_traversal():
    with pytest.raises(PackError):
        safe_pack_id("../etc")
    with pytest.raises(PackError):
        safe_pack_id("a/b")
    assert safe_pack_id("unet_brain_v1") == "unet_brain_v1"


def test_install_files_and_list(tmp_path):
    install_files(
        str(tmp_path),
        "brain_v1",
        [
            (
                "model.json",
                json.dumps(
                    {
                        "checkpoint_name": "w.pt",
                        "engine": "torch",
                        "method": "segmentation",
                        "name": "Brain",
                    }
                ).encode(),
            ),
            ("w.pt", b"weights"),
        ],
    )
    packs = list_packs(str(tmp_path), loaded_ids=["brain_v1"])
    assert len(packs) == 1
    assert packs[0]["checkpoint_present"] is True
    assert packs[0]["loaded"] is True
    delete_pack(str(tmp_path), "brain_v1")
    assert list_packs(str(tmp_path), []) == []


def test_install_zip_unwraps_folder(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "pack/model.json",
            json.dumps({"checkpoint_name": "w.pt", "engine": "torch", "method": "segmentation"}),
        )
        zf.writestr("pack/w.pt", b"weights")
    install_zip(str(tmp_path), "zip_model", buf.getvalue(), 1_000_000)
    assert (tmp_path / "zip_model" / "model.json").is_file()
    assert (tmp_path / "zip_model" / "w.pt").is_file()


def test_zip_slip_rejected(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.json", "{}")
    with pytest.raises(PackError):
        install_zip(str(tmp_path), "ok_id", buf.getvalue(), 1_000_000)
    assert not (tmp_path / "evil.json").exists()
    assert not Path(tmp_path).parent.joinpath("evil.json").exists()
