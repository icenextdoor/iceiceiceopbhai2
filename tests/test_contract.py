import io, re, collections
from pathlib import Path
import numpy as np, cv2, yaml, pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "app/templates/index.html").read_text()


def test_dataset_yaml_has_four_expected_classes():
    c = yaml.safe_load((ROOT / "data/underwater_reduced_label.yaml").read_text())
    assert c["nc"] == 4 and c["names"] == ["animal", "plant", "rov", "trash"] and c["is_coco"] is False


def test_no_generic_surveillance_labels_in_frontend():
    for w in ("weapon", "firearm", "person detection", "surveillance"):
        assert w not in HTML.lower()


def test_frontend_has_no_duplicate_ids():  # a duplicate id once silently broke the enhance toggle
    ids = re.findall(r'\sid="([^"]+)"', HTML)
    assert [k for k, v in collections.Counter(ids).items() if v > 1] == []


def _scene():
    h, w = 720, 1080
    yy = np.mgrid[0:h, 0:w][0]
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0], img[..., 1], img[..., 2] = 150 - 60 * yy / h, 120 - 40 * yy / h, 40
    cv2.rectangle(img, (200, 400), (330, 560), (40, 60, 200), -1)
    cv2.circle(img, (880, 560), 45, (30, 200, 230), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def client():
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c


def test_status_and_health(client):
    s = client.get("/api/status").json()
    assert s["ok"] and s["classes"] and "trained" in s
    assert client.get("/health").json()["ok"]


def test_detect_returns_normalised_boxes(client):
    ok, buf = cv2.imencode(".jpg", _scene())
    r = client.post("/api/detect", files={"file": ("a.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")})
    assert r.status_code == 200
    d = r.json()["detections"]
    assert d, "expected at least one detection on a scene with obvious objects (demo engine)"
    for x in d:
        x1, y1, x2, y2 = x["box"]
        assert 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and 0 <= x["score"] <= 1


def test_rejects_non_image(client):
    r = client.post("/api/detect", files={"file": ("a.jpg", io.BytesIO(b"not an image"), "image/jpeg")})
    assert r.status_code == 400


def test_rejects_non_checkpoint_upload(client):
    r = client.post("/api/model/upload", files={"file": ("x.txt", io.BytesIO(b"x"), "text/plain")})
    assert r.status_code in (400, 401, 403)
