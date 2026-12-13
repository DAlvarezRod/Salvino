"""Agent tests — end-to-end command handling via the HUD."""
from agent import Agent
from camera import Camera


def make_agent(tmp_path):
    return Agent(camera=Camera(data_file=tmp_path / "captures.json"))


def test_help_lists_commands(tmp_path):
    text, should_exit = make_agent(tmp_path).handle("help")
    assert "photo" in text.lower()
    assert should_exit is False


def test_photo_command_saves_and_shows_filename(tmp_path):
    agent = make_agent(tmp_path)
    text, _ = agent.handle("photo")
    assert "IMG_" in text
    assert len(agent.camera.list_captures()) == 1


def test_record_command_toggles(tmp_path):
    agent = make_agent(tmp_path)
    text, _ = agent.handle("record")
    assert "Recording started" in text
    text, _ = agent.handle("record")
    assert "VID_" in text


def test_look_stores_scene_and_what_do_you_see_recalls_it(tmp_path):
    agent = make_agent(tmp_path)
    text, _ = agent.handle("look a red bike by a door")
    assert "red bike" in text
    text, _ = agent.handle("what do you see")
    assert "red bike" in text


def test_what_do_you_see_with_no_scene(tmp_path):
    text, _ = make_agent(tmp_path).handle("what do you see")
    assert "Nothing yet" in text


def test_ask_not_found_is_honest(tmp_path):
    # Phase 1: ask is real (Wikipedia). A provider that finds
    # nothing must say so honestly, never invent an answer.
    class NoPage:
        def ask(self, question):
            return {"answer": None, "detail": f"No Wikipedia page found for '{question}'.",
                    "source": "Wikipedia", "source_url": "", "provider": "wikipedia",
                    "found": False, "error": ""}

    agent = make_agent(tmp_path)
    agent.llm_provider = NoPage()
    text, _ = agent.handle("ask what is zxqwv")
    assert "don't know" in text.lower()
    assert "No Wikipedia page" in text


def test_translate_command_without_to_shows_usage(tmp_path):
    text, _ = make_agent(tmp_path).handle("translate hola english")
    assert "translate <text> to <lang>" in text


def test_unknown_command_shows_help_hint(tmp_path):
    text, _ = make_agent(tmp_path).handle("blorp")
    assert "help" in text.lower()


def test_unknown_close_command_suggests(tmp_path):
    text, _ = make_agent(tmp_path).handle("phto")
    assert "photo" in text.lower()


def test_battery_and_time_commands(tmp_path):
    agent = make_agent(tmp_path)
    text, _ = agent.handle("battery")
    assert "%" in text
    text, _ = agent.handle("time")
    assert ":" in text  # HH:MM


def test_exit_command(tmp_path):
    _, should_exit = make_agent(tmp_path).handle("exit")
    assert should_exit is True


def test_wake_word_prefix_works(tmp_path):
    text, _ = make_agent(tmp_path).handle("hey Salvino, photo")
    assert "IMG_" in text
