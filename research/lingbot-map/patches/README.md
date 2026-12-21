# Tested upstream changes

`macos.patch` is the complete diff of the installed LingBot checkout against
`7ae07810ddac6f449f856ca0f6260ab3e1dcaa84`, plus its untracked presentation helper.
It includes MPS/device handling, CPU staging, presentation/viewer changes and
local loopback binding. Apply it **once to that clean revision**, not on top of
the already modified running installation.

Sources:

- [Robbyant/lingbot-map](https://github.com/Robbyant/lingbot-map), pinned revision
  `7ae07810ddac6f449f856ca0f6260ab3e1dcaa84`.
- The initial community Mac adaptation and presentation helper came from
  [donalleniii/lingbot-desktop-mac](https://github.com/donalleniii/lingbot-desktop-mac),
  revision `df5e5f02969b558cad7d7adfbc7dce55e7484713`.
- Further local changes were made during the documented experiment. This is
  the resulting tested diff, not a claim that all changes originated here.

The upstream Apache-2.0 license is preserved in `LICENSE.lingbot-map.txt`.
The upstream checkout and model checkpoint remain external. The larger-window
masked SDPA padding experiment is in `tools/run_diagnostic.py`, not this patch.

The patch contains only these source paths:

- `demo.py`
- `lingbot_map/layers/rope.py`
- `lingbot_map/vis/point_cloud_viewer.py`
- `lingbot_map/vis/presentation.py`
