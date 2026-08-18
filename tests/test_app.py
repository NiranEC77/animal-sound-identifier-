from animal_id.app import create_app
from animal_id.cli import build_parser
from animal_id.identify import Identification


def _fake_identify(path, **kwargs):
    return Identification(
        animal="Dog",
        confidence=0.91,
        hits=[],
        raw_top=[],
        message="Dog (91%)",
    )


def _client(**kwargs):
    from fastapi.testclient import TestClient

    app = create_app(identify=_fake_identify, **kwargs)
    return TestClient(app)


def test_index_serves_html():
    response = _client().get("/")
    assert response.status_code == 200
    assert "Which animal was that?" in response.text


def test_health_reports_auth_off():
    payload = _client().get("/api/health").json()
    assert payload["ok"] is True
    assert payload["auth"] is False


def test_identify_upload(tmp_path):
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFF")
    response = _client().post("/api/identify", files={"file": ("clip.wav", wav.read_bytes(), "audio/wav")})
    assert response.status_code == 200
    body = response.json()
    assert body["animal"] == "Dog"
    assert body["detected"] is True
    assert body["confidence"] == 0.91


def test_empty_upload_is_400():
    response = _client().post("/api/identify", files={"file": ("empty.wav", b"", "audio/wav")})
    assert response.status_code == 400


def test_token_required_when_configured():
    client = _client(token="secret")
    denied = client.post("/api/identify", files={"file": ("clip.wav", b"abcd", "audio/wav")})
    assert denied.status_code == 401
    allowed = client.post(
        "/api/identify",
        files={"file": ("clip.wav", b"abcd", "audio/wav")},
        headers={"X-Animal-Id-Token": "secret"},
    )
    assert allowed.status_code == 200
    assert client.get("/api/health").json()["auth"] is True


def test_cli_serve_flags():
    parser = build_parser()
    args = parser.parse_args(["--serve", "--host", "0.0.0.0", "--port", "9090", "--token", "x"])
    assert args.serve is True
    assert args.host == "0.0.0.0"
    assert args.port == 9090
    assert args.token == "x"
    assert parser.parse_args(["--ui"]).serve is True
    assert parser.parse_args(["--serve"]).port == 8765
