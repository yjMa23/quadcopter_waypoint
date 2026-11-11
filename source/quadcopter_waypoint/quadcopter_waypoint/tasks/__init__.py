"""Task registration; v2 launchers select their task explicitly to avoid legacy import chains."""
import os
if os.environ.get('QUADCOPTER_TASK_SET') == 'landing_v2':
    from .direct import ship_landing_v2
else:
    from isaaclab_tasks.utils import import_packages
    _BLACKLIST_PKGS = ['utils', '.mdp']
    import_packages(__name__, _BLACKLIST_PKGS)
