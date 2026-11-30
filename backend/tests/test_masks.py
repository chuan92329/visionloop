"""Black-and-white PNG masks: one per confirmed image, objects white on black."""

import io
import zipfile

from PIL import Image as PILImage

from .conftest import upload


def test_masks_cover_confirmed_images_without_a_split(client, project):
    pid = project["id"]
    cid = project["classes"][0]["id"]
    created = upload(client, pid, ["a.jpg", "b.jpg", "c.jpg"])["created"]
    a, b, _ = created
    triangle = [[10, 10], [50, 10], [10, 40]]
    client.put(f"/api/images/{a['id']}/annotations", json={"mark_reviewed": True, "boxes": [
        {"class_id": cid, "x": 10, "y": 10, "w": 40, "h": 30, "polygon": triangle},
        {"class_id": cid, "x": 60, "y": 5, "w": 10, "h": 10},  # box only: a filled rectangle
    ]})
    client.put(f"/api/images/{b['id']}/annotations", json={"mark_reviewed": True, "boxes": []})
    # c stays unlabeled: not exported

    r = client.get(f"/api/projects/{pid}/export", params={"format": "mask"})
    assert r.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = sorted(zf.namelist())
    assert len([n for n in names if n.startswith("images/")]) == 2
    masks = [n for n in names if n.startswith("masks/")]
    assert len(masks) == 2 and all(n.endswith(".png") for n in masks)

    first = PILImage.open(io.BytesIO(zf.read(sorted(masks)[0])))
    source = PILImage.open(io.BytesIO(zf.read(sorted(n for n in names if n.startswith("images/"))[0])))
    assert first.size == source.size and first.mode == "L"
    assert set(first.getdata()) <= {0, 255}
    assert first.getpixel((15, 15)) == 255  # inside the triangle
    assert first.getpixel((45, 35)) == 0  # inside its box, outside the triangle
    assert first.getpixel((65, 10)) == 255  # the box-only object
    assert first.getpixel((first.width - 1, first.height - 1)) == 0

    empty = PILImage.open(io.BytesIO(zf.read(sorted(masks)[1])))
    assert set(empty.getdata()) == {0}


def test_mask_export_without_confirmed_images_is_409(client, project):
    upload(client, project["id"], ["a.jpg"])
    r = client.get(f"/api/projects/{project['id']}/export", params={"format": "mask"})
    assert r.status_code == 409 and "確認" in r.json()["detail"]
