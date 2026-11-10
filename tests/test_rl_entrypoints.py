"""Test portable launch preparation without importing Isaac Sim."""
import importlib.util
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/rl_games'))
from _isaaclab_launcher import resolve_isaaclab_root, prepare_official_script


def make_root(path):
    """Create the two required official entrypoints and return their root."""
    scripts = path / 'scripts/reinforcement_learning/rl_games'
    scripts.mkdir(parents=True)
    for role in ('train', 'play'):
        (scripts / f'{role}.py').write_text('# official')
    return path


def test_explicit_root_wins_and_invalid_is_rejected(tmp_path, monkeypatch):
    """An explicit root must be validated rather than silently falling back."""
    root = make_root(tmp_path / 'explicit')
    monkeypatch.setenv('ISAACLAB_ROOT', str(root))
    assert resolve_isaaclab_root() == root
    monkeypatch.setenv('ISAACLAB_ROOT', str(tmp_path / 'missing'))
    with pytest.raises(FileNotFoundError, match='ISAACLAB_ROOT'):
        resolve_isaaclab_root()


def test_installed_package_before_home(tmp_path, monkeypatch):
    """Discover editable Lab roots from the package origin before legacy home."""
    root = make_root(tmp_path / 'actual')
    monkeypatch.delenv('ISAACLAB_ROOT', raising=False)
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name: type('Spec', (), {'origin': str(root / 'source/isaaclab/isaaclab/__init__.py')})())
    assert resolve_isaaclab_root() == root


@pytest.mark.parametrize('role', ['train', 'play'])
def test_preparation_requires_unique_anchors(role):
    """Missing or duplicated injection anchors must fail before execution."""
    source = '# PLACEHOLDER: Extension template (do not remove this comment)\n    runner.load(agent_cfg)'
    if role == 'train':
        source += '\nparser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")'
    patched = prepare_official_script(source, role)
    assert 'import quadcopter_waypoint.tasks' in patched
    assert 'register_actor_preserving_runner(runner)' in patched
    for anchor in ('# PLACEHOLDER: Extension template (do not remove this comment)', 'runner.load(agent_cfg)'):
        with pytest.raises(ValueError, match='anchor'):
            prepare_official_script(source.replace(anchor, ''), role)
        with pytest.raises(ValueError, match='anchor'):
            prepare_official_script(source + '\n' + anchor, role)
