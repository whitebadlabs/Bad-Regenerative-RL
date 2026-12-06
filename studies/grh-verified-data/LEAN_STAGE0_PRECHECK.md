# Lean brief, Stage 0 pre-check (no build)

Checked 2026-12-06 by reading a shallow clone of `github.com/lsernau/grh-lean` at commit `72fead102f663d5c7a407964a13dc0cf9d977207` (single commit, dated 2026-11-25). Nothing was built: this workspace has 2 processor cores, 7 GB of memory and no Lean toolchain.

| Item | Brief said | Found |
| --- | --- | --- |
| Repository exists | `lsernau/grh-lean` | Yes |
| License | Apache 2.0 | Apache 2.0, "Copyright 2026 Anthropic, PBC" (README; `LICENSE`, `NOTICE`, `ATTRIBUTION.md` in each folder) |
| Lean version | pinned | `leanprover/lean4:v4.35.0` (`lean-toolchain`, both editions) |
| Mathlib commit | pinned | `56a005855ea17e0b0958f73ec801ae140b0a1679` (`lake-manifest.json`, both editions) |
| Readable edition size | about 300,000 code lines | 803 `.lean` files, 477,124 lines in all (README: about 300,000 lines of code) |
| Compact edition size | about 76,000 code lines | 794 `.lean` files, 112,827 lines in all (README: about 76,000 lines of code) |
| Lemma count | unknown; "819,000" is for the original archive | Readable: about 18,100 `theorem`/`lemma` declarations and about 5,700 definitions by text search. Compact: about 6,200 and 3,900. README: "more than 20,000 declarations" |
| `sorry` in `src` | none expected | No file in `src` contains the word |

## Build requirements stated by the repository (not measured here)

- One to two hours on 12 cores, 24 GB of memory. About 85 minutes more if the Mathlib cache is missing.
- The Comparator check needs 64 GB of memory and a few hours.
- Axiom listing: `lake env lean scripts/PrintAxioms.lean`.

## Consequences for the brief

- Stage 0 is cheap. A rented 16-core, 32 GB processor machine is enough for the build. The brief's stop limit (256 GB, 24 hours) is far above the need.
- The data set is smaller than the brief assumed. About 18,000 lemmas in the readable edition is the upper limit before duplicate removal, not hundreds of thousands. The test split (10%) would hold about 1,800 lemmas.
- The declaration counts come from a text search for lines that start with `theorem` or `lemma`. Stage 1 must replace them with counts from Lean itself.
- The repository states that it is not maintained and accepts no contributions.

## Not checked

The build, the axiom listing, and the independent kernel checks. These are the repository's own claims until Stage 0 runs.
