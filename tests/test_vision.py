"""Vision stub tests — structure is fixed, nothing is faked."""
from vision import describe_scene, format_scene_for_hud, is_image_path


def test_is_image_path():
    assert is_image_path("photo.jpg") is True
    assert is_image_path("scene.png") is True
    assert is_image_path("a red bike") is False


def test_describe_scene_has_fixed_shape():
    scene = describe_scene("a red bike by a door")
    assert set(scene.keys()) == {"objects", "text_seen", "summary", "source", "detected"}
    assert isinstance(scene["objects"], list)
    assert isinstance(scene["text_seen"], str)
    assert isinstance(scene["summary"], str)


def test_describe_scene_never_claims_detection():
    # Phase 0 must not invent detections — detected is always False.
    assert describe_scene("a red bike by a door")["detected"] is False
    assert describe_scene("photo.jpg")["detected"] is False
    assert describe_scene("photo.jpg")["objects"] == []


def test_describe_missing_image_file_is_honest():
    # Phase 1: an image path that does not exist is an honest
    # error, not a stub claim and not a fake detection.
    scene = describe_scene("photo.jpg")
    assert scene["detected"] is False
    assert "not found" in scene["summary"].lower()


def test_format_scene_for_hud_returns_summary_when_not_detected():
    scene = describe_scene("a red bike by a door")
    assert format_scene_for_hud(scene) == scene["summary"]


def test_describe_empty_scene():
    scene = describe_scene("")
    assert scene["detected"] is False
    assert scene["objects"] == []
