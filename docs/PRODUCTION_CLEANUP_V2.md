# Production cleanup v2

Base: `6af7b79127a7310464435d80defb2e2fe559ddd4`. The source branch and main are preserved. This branch does not change the person detector, TensorRT engine, NvDCF profile, six-camera mapping, or native frame/PTS contract.

Removed from the active tree: recorder state, accidental pager output, unrelated AMC temporary patch, historical MV3DT reports, entrance ReID review files, and old calibration data. The original commit remains a rollback reference; deleting paths in a new branch does **not** purge public Git history. Review sensitive historical content separately.

Corrected viewer SHA reporting, descriptor cleanup on mmap failure, JSON error handling, URI/config overrides, health presentation, deployment ML default port (8001, matching existing service units), and the stale authorization test. No physical cameras or GPU were started. Host-specific runtime files remain required; offline checks do not prove live detection or tracking quality.

## Phase 2

- Daily launcher and soak share a release manifest; staged binary and engine SHA256 remain unchanged. The old acceptance report does not certify this candidate.
- Extracted native preflight, container command construction, output diagnostics, overlay geometry and presentation metrics into separate modules while retaining existing import surfaces.
- Minimal host requirements are separate from test requirements. Existing local GPU Python libraries are not uninstalled; a declared bridge remains optional for legacy setups.
- Native C pipeline, PeopleNet, NvDCF and exact frame identity contracts remain untouched.
- Historical Fix7C validation and host-specific evidence tests are not equivalent to current daily live validation.
