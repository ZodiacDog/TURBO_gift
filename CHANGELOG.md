# Changelog

## Unreleased (audit fixes, 2026-11)

- Collapsed the triplicated layout (root modules, nested `TURBO_gift/`,
  and `turbo_gift/`) into a single installable package. `from turbo_gift
  import TurboEngine` now works after `pip install -e .`.
- Quoted measured test figures from the 2026-11 audit machine (99.8%
  sparse savings, 75% random FP64→FP16 savings, 2.35× pool speedup)
  instead of an unqualified 2.8× / 30–70% table.
- Clone URL, email, and location updated (Pheba, MS;
  ml.innovations.research.lab@gmail.com). Added CI, AUTHORS, .gitignore.

Contributor: Korg (AI assistant, Grok Bot).
