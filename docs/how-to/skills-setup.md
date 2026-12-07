---
myst:
    html_meta:
        "description": "Install IntelliKit SKILL.md playbooks for AI coding assistants like Cursor, Claude Code, Codex, and GitHub Copilot to profile, inspect, and validate GPU kernels."
        "keywords": "IntelliKit, skills, SKILL.md, AI agent, Cursor, Claude, Codex, GitHub Copilot, GPU, ROCm"
---

# Set up skills in IntelliKit

IntelliKit ships `SKILL.md` playbooks for six tools: Metrix, Accordo, Nexus, Linex, Omniprobe, and Kerncap. These playbooks provide AI coding assistants with step-by-step instructions for profiling, inspecting, and validating GPU kernels.

## What are skills?

A skill is a markdown file (`SKILL.md`) that teaches an AI agent how to use a tool. When installed into a supported agent's skills directory, the agent can invoke the skill by name. Each skill includes:

- Conditions specifying when the skill should be triggered
- Step-by-step instructions on how to use the tool
- Expected inputs and outputs
- Error handling guidance

## Available skills

IntelliKit includes the following skills and their trigger conditions.

| Skill | Tool | Triggers on |
|-------|------|-------------|
| `metrix-profiling` | Metrix | Performance analysis, GPU metrics, bandwidth, cache hit rates |
| `kerncap-isolate` | Kerncap | Kernel extraction, standalone reproducers, replay and edit-validate loop |
| `linex-profiling` | Linex | Source-line profiling, stall analysis, cycle mapping |
| `omniprobe-memory-access` | Omniprobe | Which source line makes uncoalesced accesses or LDS bank conflicts; basic-block execution counts |
| `nexus-trace` | Nexus | GPU execution inspection, HSA packet tracing, assembly extraction |
| `accordo-validation` | Accordo | Kernel correctness checking, output comparison |

## Quick install

Run the following command to install all six skills into `.agents/skills/` in the current directory (the default target):

```bash
curl -sSL https://raw.githubusercontent.com/AMDResearch/intellikit/main/install/skills/install.sh | bash
```

## Choosing a target

Use the `--target` flag to specify where skills are installed. The table below outlines available targets and their respective paths:

| Target | Project-level path | Global path (`--global`) |
|--------|--------------------|--------------------------|
| `agents` (default) | `.agents/skills/` | `~/.agents/skills/` |
| `cursor` | `.cursor/skills/` | `~/.cursor/skills/` |
| `claude` | `.claude/skills/` | `~/.claude/skills/` |
| `codex` | `.codex/skills/` | `~/.codex/skills/` |
| `github` | `.github/agents/skills/` | `~/.github/agents/skills/` |

### Cursor

```bash
curl -sSL https://raw.githubusercontent.com/AMDResearch/intellikit/main/install/skills/install.sh \
  | bash -s -- --target cursor
```

Skills are installed in `.cursor/skills/{skill}/SKILL.md`. The Cursor agent automatically detects and uses installed skills.

### Claude Code

```bash
curl -sSL https://raw.githubusercontent.com/AMDResearch/intellikit/main/install/skills/install.sh \
  | bash -s -- --target claude
```

Skills are installed in `.claude/skills/{skill}/SKILL.md`.

### Codex

```bash
curl -sSL https://raw.githubusercontent.com/AMDResearch/intellikit/main/install/skills/install.sh \
  | bash -s -- --target codex
```

### GitHub Copilot

```bash
curl -sSL https://raw.githubusercontent.com/AMDResearch/intellikit/main/install/skills/install.sh \
  | bash -s -- --target github
```

Skills are installed in `.github/agents/skills/{skill}/SKILL.md`.

## Global vs project-level

By default, skills are installed into the current directory (project-level). To make skills available across all projects, use the `--global` flag to install them into your home directory:

```bash
curl -sSL .../install/skills/install.sh | bash -s -- --target cursor --global
# Installs to ~/.cursor/skills/
```

## Additional install options

The skills script also supports preview and custom source options.

```bash
# Preview what would be installed
curl -sSL .../install/skills/install.sh | bash -s -- --dry-run

# Use a different branch or fork
curl -sSL .../install/skills/install.sh | bash -s -- --base-url https://raw.githubusercontent.com/you/fork/my-branch
```

## Installed file structure

After installation, each skill gets its own folder, named after the skill:

```
.cursor/skills/          # or .claude/skills/, .agents/skills/, etc.
├── metrix-profiling/SKILL.md
├── kerncap-isolate/SKILL.md
├── linex-profiling/SKILL.md
├── nexus-trace/SKILL.md
├── omniprobe-memory-access/SKILL.md
└── accordo-validation/SKILL.md
```

Each file has a YAML frontmatter with `name` and `description`, followed by the full skill playbook. The `name` matches the folder name.

Earlier versions of the installer named the folders after the tool (`metrix/`, `kerncap/`, `linex/`, `nexus/`, `accordo/`). If you installed skills before this change, delete those folders after reinstalling so each skill is installed only once.
