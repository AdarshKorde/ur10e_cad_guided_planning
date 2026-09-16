"""Installation script for the 'my_lab_env' package."""

from pathlib import Path

import toml
from setuptools import find_packages, setup

EXTENSION_PATH: Path = Path(__file__).resolve().parent
EXTENSION_TOML_DATA: dict = toml.load(EXTENSION_PATH / "config" / "extension.toml")

setup(
    name="my_lab_env",
    packages=find_packages(),
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    install_requires=["psutil"],
    python_requires=">=3.10",
    include_package_data=True,
    zip_safe=False,
)
