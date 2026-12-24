# Publishing and provenance (v0.9)

## Release artifacts (GitHub Releases)

Tag pushes matching `v*` run `.github/workflows/release.yml`: it verifies the
tag matches `silicon_sched.__version__`, builds the wheel and sdist with
`python -m build`, writes `SHA256SUMS.txt`, runs an isolated-venv install smoke
test (including receipt verification), and uploads the artifacts. Release
publishing is performed explicitly with `gh release create ... --verify-tag`.

## PyPI trusted publishing and build provenance

`.github/workflows/publish.yml` is a manual (`workflow_dispatch`) workflow:

1. Run it on a `v*` tag. It rebuilds the distributions, writes `SHA256SUMS.txt`,
   smoke-tests the wheel, and uploads them as the `publish-dist` artifact.
2. The `attest` job (default on every dispatch) creates GitHub artifact
   attestations for `dist/*` using `actions/attest-build-provenance`
   (SLSA-style build provenance; `id-token: write`, `attestations: write`).
3. The `publish` job runs only when `publish=true` is passed on dispatch. It is
   gated by the GitHub environment `pypi` and uses
   `pypa/gh-action-pypi-publish` with OIDC trusted publishing, so no PyPI API
   token is stored in the repository.

One-time setup before the first PyPI publish:

- Create the `silicon-sched` project on PyPI (or configure a pending trusted
  publisher) for repository `Hardonian/silicon-sched`, workflow `publish.yml`,
  environment `pypi`.
- Create the `pypi` environment in GitHub repository settings and add required
  reviewers if desired.
- Verify the job permissions remain `id-token: write` only for the publish job;
  all actions are pinned to full commit SHAs.

The workflow verifies all actions are commit-pinned in the test suite
(`tests/test_packaging.py`). Aggregated wheel/sdist digests from a release are
recorded in each release's `SHA256SUMS.txt`.

## Receipt and anchor provenance

- `silicon-sched keygen --out key.seed` creates a 0600 Ed25519 seed; keep it
  off-host. Share only the printed public key.
- Set `SILICON_SCHED_RECEIPT_ED25519_KEY_FILE=/path/to/key.seed` when appending
  receipts (or pass `--key-file` to `anchor create`) to sign with Ed25519.
- Verify with `silicon-sched verify-receipt LOG --public-key <64-hex>` (or
  `SILICON_SCHED_RECEIPT_PUBLIC_KEY`); Ed25519 receipts without a pinned key
  are reported as unauthenticated/invalid, never silently trusted.
- `silicon-sched anchor create --log receipts.jsonl [--key-file key.seed]`
  appends a signed anchor (receipt count + tail hash) to
  `receipts.jsonl.anchors.jsonl`. Store/copy the anchors file off-host.
  `silicon-sched anchor verify --log receipts.jsonl --public-key <hex>
  --require-signature` detects tail truncation and history rewrites.
