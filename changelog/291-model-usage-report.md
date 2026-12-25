### Added

- `scripts/report_model_usage.py`: measures which model weights any workflow, adapter or registry
  still references, so pruning proposals are based on evidence instead of guesses. Reference
  counting covers three roots (workflow JSON, backend source, `docs/` registries) and reports three
  buckets — referenced by a workflow, referenced only by code, referenced nowhere — with sizes.
- Symlinked weights are listed with their target and counted as **zero bytes**: several entries in
  this repo point at another mount, so following them would claim tens of gigabytes that deleting
  the link would never free.

### Fixed

- JSON-escaped filenames are decoded before the substring search: a workflow saved with
  `json.dumps()` stores `模型.safetensors` as `\u6a21\u578b.safetensors`, which the raw text search
  missed and put the weight on the unreferenced list.
- Workflow, Python-source and registry text is explicitly decoded as UTF-8 (`errors="ignore"`)
  instead of the interpreter default encoding, so literal unicode weight or pack names still
  resolve under a non-UTF-8 default locale.
- Symlinked workflow/registry directories are traversed with cycle protection (`os.walk` +
  resolved-path `seen` set) instead of `Path.rglob()`, which skipped a linked directory and lost
  references inside it.
- A `--models-root` that is itself a directory symlink is reported through the symlink bucket
  (zero bytes counted) instead of walking its target and claiming that space as reclaimable.
- Unreadable directories during the workflow/registry walk, the weight inventory or the
  symlink-target size walk are now reported on stderr via `os.walk(onerror=…)` instead of
  silently skipped: `os.walk()` would otherwise prune an unreadable subdirectory, making its
  weights look unreferenced and understating its size report.
- Root probes (`_warn_missing`, `_iter_weight_files`, `iter_texts`, `_linked_weight_aliases` and
  the `--registry` branch) now catch `PermissionError`/`OSError` from path predicates and warn
  instead of aborting with a traceback on an unsearchable parent.
- An unresolvable reference directory now warns before being pruned by the walk instead of
  silently dropping every reference inside it.
- `--registry DIR` now scans `*.json` catalogs in the directory as well as YAML/Markdown, matching
  the direct-file invocation; a JSON catalog passed as a directory was ignored and its weights
  reported as unreferenced.
- A dangling weight symlink supplied directly as `--models-root` is reported in the symlink
  bucket with size 0 instead of disappearing (both `is_file()` and `is_dir()` are false for it).
- One inventory snapshot now serves both the reference searches and the final classification:
  a weight added between the candidate walk and the classification walk was classified
  unreferenced although a workflow already named it.
- Inventory path deduplication guards `Path.resolve()` and falls back to the lexical path on
  `OSError`/`RuntimeError`, so a live-tree symlink loop cannot abort the report.
- A weight symlink that is part of a loop warns and is omitted instead of aborting the report:
  `Path.resolve()` raises `RuntimeError` on Python 3.12 and earlier (and ELOOP later); the
  resolution failure is reported on stderr like other walk errors.
- A linked directory whose `Path.resolve()` fails mid-walk (for example retargeted to a loop)
  warns and is omitted like a looped weight symlink instead of aborting the report; the
  linked-tree size walk guards its own `resolve()` call the same way.
- The informational "behind the links" size of a linked directory counts only regular files:
  a symlinked file inside the tree is no longer counted at its target's size, so a weight and a
  symlink to it no longer double the figure and links pointing at scanned weights are not
  counted twice.
- The "behind the links" total deduplicates real files across symlinked entries: two linked
  directories pointing at the same target, or a linked directory plus a file symlink into its
  target, count the shared bytes once; each entry's `size` is its not-yet-attributed share.
- Behind-link sizes exclude bytes already counted as regular inventory weights: a file symlink
  to a scanned weight or a directory symlink to a real directory inside a scanned root reports
  size 0 instead of double-counting; external shared targets still count once.
- Dangling directory symlink targets no longer trigger a false "cannot traverse" warning from
  the linked-tree size walk or the alias scan; they are skipped silently while real permission
  errors still warn.
- Hard-linked weight paths are tracked by filesystem identity (`st_dev`, `st_ino`, `st_nlink`):
  every basename keeps its own reference check and remains in the listing, while physical sizes
  are counted once per inode. An unreferenced entry carries `reclaimable`, which is zero when a
  referenced hard link or a link outside the scanned roots survives; `bytes["none"]` sums only
  what deleting the unreferenced set would actually free.
- A filesystem reporting `st_ino == 0` falls back to a per-entry identity instead of grouping
  every weight under `(dev, 0)`, which understated `total_bytes`/`bytes["none"]` and marked
  most entries reclaimable 0.
- A workflow or code reference to a file-symlink alias now propagates to the regular target it
  resolves to before classification: previously the alias sat in the symlink bucket while its
  target was reported unreferenced and reclaimable, and deleting the target broke the referenced
  alias.
- Linked directory trees are traversed for alias-to-target metadata only (with cycle
  protection and zero storage contribution); alias basenames join the reference search and a
  workflow/code reference to a linked alias now protects its resolved target.
- Linked-directory aliases carry the resolved target path and only propagate to regular
  inventory weights; an off-root alias target no longer protects an unrelated local weight that
  happens to share its basename.
- The linked-tree alias map is computed once in `main` and passed into `classify`, so
  classification reuses the same aliases the reference search used instead of traversing
  linked trees a second time.
- Python string constants are decoded with `ast.parse` before reference matching, like JSON
  escapes; `"model\u0020v1.safetensors"` finds `model v1.safetensors` while raw text stays the
  fallback.
- Model packs loaded by directory name (`FaceAnalysis(name="buffalo_l")`) expand to their
  constituent weight files instead of leaving them reclaimable.
  - Model-pack matching only considers directory components below a model root: unrelated
    `name="models"` / `name="home"` literals no longer mark every weight code-referenced. A
    `--models-root` that is itself a pack directory (`.../models/insightface/models/buffalo_l`)
    still matches its own basename for all descendant weights unless that basename is a generic
    container name (`models`, `checkpoints`, `loras`, `ComfyUI`, `home`). Generic container names
    never count as model-pack names at any depth, including nested `checkpoints/` directories.
  - A symlinked pack only protects weights under its resolved target when that target is inside
    a scanned model root, matched by resolved path; off-root targets and same-basename
    directories elsewhere are not protected.
- Reclaim totals use allocated disk bytes (`st_blocks * 512`, with a labelled logical-size
  fallback): a sparse checkpoint reports its logical `size` but zero `reclaimable`/allocated
  bytes; `bytes`/`total_bytes` are allocated, `logical_bytes`/`total_logical_bytes` are kept.
  - Generated `model_catalog.yaml`/`MODEL_CATALOG.md` are availability records, not usage
    evidence, and are excluded from registry reference scans.
  - Unreadable Python sources now warn during model-pack collection instead of silently dropping
    pack references; missing models roots warn about an empty weight report rather than
    under-counted references.
  - Alias targets of a referenced pack are trusted even when the target directory has a generic
    container name, and the generic container set now also covers standard ComfyUI subdirectories
    including `clip` and `insightface`.
  - Symlink reference propagation only adds target basenames that are actual regular inventory
    weights; an off-root target can no longer hide a local weight that happens to share its name.
