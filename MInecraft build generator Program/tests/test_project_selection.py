"""Project actions must use the clicked entry, even with multiline prompts."""
from types import SimpleNamespace
from unittest.mock import Mock
import json

import pytest

import app.main_app as ui
from app.main_app import MinecraftStructureApp as App


@pytest.mark.parametrize("confirm", [False, True])
def test_delete_only_clicked_project_after_confirmation(tmp_path, monkeypatch, confirm):
    monkeypatch.setattr(ui, "PROJECTS_DIR", tmp_path)
    first, second = tmp_path / "A", tmp_path / "B"
    first.mkdir()
    second.mkdir()
    (first / "metadata.json").write_text(json.dumps({"prompt": "intro\n2. B"}))
    clicks = {}
    box = Mock()
    box.tag_bind.side_effect = lambda tag, event, handler: clicks.update({tag: handler})
    app = SimpleNamespace(project_listbox=box, status_var=Mock(), _refresh_projects=Mock(),
                          _tr=lambda key, **kwargs: key + str(kwargs))
    app._get_selected_project = lambda: App._get_selected_project(app)
    ask = Mock(return_value=confirm)
    monkeypatch.setattr("tkinter.messagebox.askyesno", ask)
    App._refresh_projects(app)
    App._delete_selected_project(app)
    ask.assert_not_called()
    assert first.is_dir() and second.is_dir()
    assert len(clicks) == 2
    list(clicks.values())[1](None)
    assert app._get_selected_project() == second
    App._delete_selected_project(app)
    ask.assert_called_once()
    assert str(second) in ask.call_args.args[1]
    assert first.is_dir() and second.is_dir() is not confirm
    assert app._refresh_projects.called is confirm
