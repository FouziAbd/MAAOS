---
paths:
  - "legacy/**/*"
  - "functional_layer/custom_env/box_push/env/box_push_centralized.py"
  - "functional_layer/custom_env/cooperative_search_transport/**/*"
---

# Legacy / Research Reference Rules

These paths contain pre-V1 research/reference implementations. Their status, the import ban
and the rule against moving or deleting the tree are in `legacy-packages.md`.

Useful algorithms, backend semantics, prompts, and experiments may be inspected
for evidence, but classify them before reuse as one of:

- authoritative backend behavior;
- historical experiment;
- legacy prompt/parser behavior;
- reusable utility;
- unsupported/deprecated runtime path.

Do not migrate legacy behavior into the current runtime merely because it
exists, and do not use it as architectural precedent.
