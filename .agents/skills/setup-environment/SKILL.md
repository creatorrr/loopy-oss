---
name: setup-environment
description: Set up or repair a Reachy Mini development environment, locate reference applications, and record the robot configuration when setup is missing or explicitly requested.
---

# Setup Environment

Read and follow the [upstream skill](../../../vendor/pollen-robotics/reachy_mini/skills/setup-environment.md)
before applying this skill. This entrypoint supplies discovery metadata; the
complete instructions remain in the vendored document.

Apply the repository's [AGENTS.md](../../../AGENTS.md), current
[agents.local.md](../../../agents.local.md), and relevant research overlays.
Resolve relative links in the upstream document from its own directory.
Paths it describes as repository-root paths, such as `skills/`, `docs/`,
`examples/`, `ts/`, and `src/`, refer to
`vendor/pollen-robotics/reachy_mini/`, not this wrapper directory.
