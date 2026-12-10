import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import MEDIA_DIR, app
from scripts.generate_demo_song import generate_demo_pop_song

client = TestClient(app)


def test_health_and_patterns():
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "desktop_capture_available" in data

    p = client.get("/api/patterns")
    assert p.status_code == 200
    assert len(p.json()["patterns"]) >= 8

    apps = client.get("/api/capture/apps")
    assert apps.status_code == 200
    assert "apps" in apps.json()

    st = client.get("/api/capture/status")
    assert st.status_code == 200
    assert st.json()["active"] is False


def test_demo_rearrange_patch_and_exports():
    # 1. Generate & analyze demo
    r = client.post("/api/demo")
    assert r.status_code == 200
    spec = r.json()
    sid = spec["meta"]["song_id"]
    assert spec["meta"]["capo"] == 3
    assert len(spec["measures"]) >= 16

    # 2. Live rearrange (Capo 1 + beginner difficulty + simple_strum style)
    r2 = client.post(
        f"/api/songs/{sid}/rearrange",
        json={"capo": 1, "difficulty": "beginner", "arrangement_style": "simple_strum"},
    )
    assert r2.status_code == 200
    spec2 = r2.json()
    assert spec2["meta"]["capo"] == 1
    assert spec2["meta"]["difficulty"] == "beginner"
    assert spec2["meta"]["arrangement_style"] == "simple_strum"
    assert all(
        m["pattern_id"].startswith("strum_") or m["pattern_id"].startswith("hold_")
        for m in spec2["measures"]
    )

    # 3. Interactive measure patch (change chord, pattern, lyrics + apply_scope)
    r3 = client.patch(
        f"/api/songs/{sid}/measures/4",
        json={
            "play_chords": [{"symbol": "Cadd9", "beat_offset": 0.0, "duration_beats": 4.0, "confidence": 1.0}],
            "pattern_id": "strum_44_folk",
            "lyrics_text": "修改后的测试歌词",
            "apply_scope": "section",
        },
    )
    assert r3.status_code == 200
    m4 = r3.json()["measures"][4]
    assert m4["play_chords"][0]["symbol"] == "Cadd9"
    assert m4["pattern_id"] == "strum_44_folk"
    assert "".join(tok["text"] for tok in m4["lyrics"]) == "修改后的测试歌词"

    # 4. Exports: MusicXML (valid XML!), MIDI (valid MThd!), JSON
    ex_xml = client.get(f"/api/songs/{sid}/export/musicxml")
    assert ex_xml.status_code == 200
    root = ET.fromstring(ex_xml.text)
    assert root.tag == "score-partwise"

    ex_mid = client.get(f"/api/songs/{sid}/export/midi")
    assert ex_mid.status_code == 200
    assert ex_mid.content.startswith(b"MThd")
    assert b"MTrk" in ex_mid.content

    ex_json = client.get(f"/api/songs/{sid}/export/json")
    assert ex_json.status_code == 200
    assert ex_json.json()["meta"]["song_id"] == sid

    # 5. Alternate Chord Voicing Switcher & New Groove Patterns
    v_opts = client.get(f"/api/songs/{sid}/voicing-options")
    assert v_opts.status_code == 200
    counts = v_opts.json()["counts"]
    multi_sym = next((s for s, c in counts.items() if c > 1), None)
    assert multi_sym is not None
    orig_frets = spec2["chord_diagrams"][multi_sym]["frets"]
    v_swap = client.post(f"/api/songs/{sid}/voicing", json={"symbol": multi_sym})
    assert v_swap.status_code == 200
    swapped_body = v_swap.json()
    assert swapped_body["total_options"] > 1
    assert swapped_body["spec"]["chord_diagrams"][multi_sym]["frets"] != orig_frets


def test_upload_analyze_endpoint(tmp_path: Path):
    wav_path = tmp_path / "upload_test.wav"
    gt = generate_demo_pop_song(wav_path)
    with wav_path.open("rb") as f:
        r = client.post(
            "/api/analyze",
            files={"audio": ("upload_test.wav", f, "audio/wav")},
            data={
                "title": "上传验证曲",
                "artist": "Tester",
                "lyrics": str(gt["lrc"]),
                "beats_per_measure": "4",
                "difficulty": "standard",
                "prefer_demucs": "false",
            },
        )
    assert r.status_code == 200
    body = r.json()
    sid = body["meta"]["song_id"]
    try:
        assert body["meta"]["title"] == "上传验证曲"
        assert body["meta"]["capo"] == 3
    finally:
        shutil.rmtree(MEDIA_DIR / sid, ignore_errors=True)
