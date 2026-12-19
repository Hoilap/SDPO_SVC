# Organized outputs implementation

This directory is a non-destructive index over the original `outputs` tree.

- 45 local experiment sources are grouped by method and configuration key.
- 80 local analysis directories are indexed under `comparisons/` and attached to matching runs when job IDs overlap.
- Each experiment has `manifest.json` and a `source_link` symlink.
- Original files remain in their original paths.
- Broken-link validation passed with zero broken symlinks.

Remote has an equivalent `outputs/organized` view with 48 experiment sources and 83 analysis directories.
