"""Resource locations for the supported editable checkout installation."""
from pathlib import Path

CHECKOUT_ROOT = Path(__file__).resolve().parents[2]


def reachy_urdf() -> Path:
    """Prefer the pinned checkout, with the same CAD files from its SDK wheel as a fallback."""
    from importlib.metadata import PackageNotFoundError, distribution

    relative = Path("reachy_mini/descriptions/reachy_mini/urdf")
    vendored = CHECKOUT_ROOT / "vendor/pollen-robotics/reachy_mini/src" / relative
    if not (vendored / "robot.urdf").is_file():
        try:
            sdk = distribution("reachy-mini")
        except PackageNotFoundError:
            return vendored
        if sdk.version == "1.11.0":
            return Path(sdk.locate_file(relative))
    return vendored
