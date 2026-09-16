"""Package containing task implementations for the extension."""

from isaaclab_tasks.utils import import_packages

# The blacklist prevents importing non-task sub-packages
_BLACKLIST_PKGS = ["utils"]
# Auto-discover and import all task sub-packages
import_packages(__name__, _BLACKLIST_PKGS)
