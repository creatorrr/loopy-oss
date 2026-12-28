"""Loopy: supervised voice, perception, and motion for Reachy Mini."""

import os


def one_gstreamer(env):
    """The GStreamer wheels put their own paths before the inherited ones in every Python process, so a child of one has each twice.

    There is no file called "registry:registry" and no scanner of such a name. GStreamer then loads every plugin into the app itself, and
    its Python plugin crashes the Python that uv installs. Each path once, the nearest first, is what the wheels meant.
    """
    for name in [n for n in env if n.startswith("GST_") and os.pathsep in env[n]]:
        paths = list(dict.fromkeys(env[name].split(os.pathsep)))
        env[name] = paths[0] if name.startswith(("GST_REGISTRY", "GST_PLUGIN_SCANNER")) else os.pathsep.join(paths)


one_gstreamer(os.environ)
