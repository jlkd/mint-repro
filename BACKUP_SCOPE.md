# Curated source backup scope

Prepared 2026-09-08 from `/home/jykd/mint-repro` for a private project-source backup.
Original files were not changed. No commits, uploads, services, training or robot
commands were performed by this staging step.

## Included

The 14 Python package files and two smoke/training scripts are preserved. The original project had no top-level README or build manifest; this generated scope note is not a claim of a verified reproducible training setup.

## Deliberately excluded or external assets

- `/home/jykd/mint-repro/checkpoints/sdat_libero_spatial.pt`: local trained checkpoint omitted; regenerate through the preserved training script with appropriately obtained data.
- `/home/jykd/mint-repro.zip`: archive duplicate outside the source root omitted.
- `/home/jykd/Downloads/libero_spatial`: script-default external dataset location; data not copied. `/home/jykd/VLA-Mint` is another large local LIBERO demonstration download and is also excluded.

## Upstream / restoration references

The source implements a small MINT/SDAT reproduction rather than a vendored complete upstream checkout. No upstream commit is asserted for this non-Git source. LIBERO dataset and pretrained encoder downloads are external; consult the consuming script/configuration and the separately maintained MINT/LIBERO project documentation. No guessed model revision or invented dataset URL is supplied.

Base commits above are reference pins, not proof that every external working-tree
change has already been backed up. Keep this repository private until the final
staged-content secret review is complete. Original project source is preserved;
only this scope note and backup-ignore rules are newly added.

