# Deployed production snapshot

The production source is the root vLLM tree plus `frozen/`, `native/`,
`splitk/`, and `launchers/`. `frozen/` is the 20261213-combo runtime,
not the newer live kernel-lab tree. Inactive candidate code may exist inside
an imported module; `../provenance/deployed-process.json` records enabled knobs.

The prior `contrib/deepseek-v41` package remains a historical publication.
Use this snapshot for the latest deployment, including attention replay,
cache trimming, h5g experts, m5 mHC, gf3 reduction, prefix alignment and batched
NVMe Engram. DSpark d3 remains the deployed speculator.

Published path substitutions use `/opt/deepseek-v41` placeholders. Algorithms
are preserved; original and published byte hashes are recorded separately.
See [reproduction](../REPRODUCIBILITY.md) before attempting a rebuild.
