"""my_lab_env — Custom Isaac Lab environment for CAD-guided assembly.
Registers all Gymnasium environments and exports robot/camera configs
on import via side-effect imports.
"""
from pathlib import Path
import toml

MY_LAB_EXT_DIR: Path = Path(__file__).resolve().parent.parent
MY_LAB_ASSETS_DIR: Path = MY_LAB_EXT_DIR / "my_lab_env" / "assets"
MY_LAB_METADATA: dict = toml.load(MY_LAB_EXT_DIR / "config" / "extension.toml")


# Register Gym environments (auto-discovered via import_packages)
from .tasks import *

# Register robot bundles
from .robots import *
