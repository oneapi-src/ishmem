# Contributing guidelines

We welcome community contributions to Intel® SHMEM. You can:

- Submit your changes directly with a [pull request](pulls).
- Log a bug or feedback with an [issue](issues).

Refer to our guidelines on [pull requests](#pull-requests) and [issues](#issues) before proceeding.

## Issues

Use [Github issues](issues) to:
- report an issue
- provide feedback
- make a feature request

**Note**: To report a vulnerability, please refer to the [Intel vulnerability reporting policy](https://www.intel.com/content/www/us/en/security-center/default.html).

## Pull requests

Before you submit a pull request, please ensure the following:
- Follow our [code contribution guidelines](#code-contribution-guidelines) and [coding style guidelines](#coding-style-guidelines)
- Extend the existing [unit tests](#unit-tests) when fixing an issue.
- [Signed-off](#sign-your-work) your work.

**Note:** This project follows the [Github flow](https://docs.github.com/en/get-started/quickstart/github-flow) process. To get started with a pull request, see [Github how-to](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests).

### Code contribution guidelines

Contributed code must be:
- *Tested*
- *Documented*
- *Portable*

### Coding style

Code style and consistency checks are maintained through `pre-commit` hooks (including `clang-format`, `ruff` for Python, `shfmt`, and standard file checks). Before submitting a contribution, run the same checks locally from the top-level directory of the repository:

```
pip install -r requirements-dev.txt
pre-commit run --all-files
```

Optionally, you can install the hooks so they run automatically on each commit:

```
pre-commit install
```

In many cases, pre-commit will fix issues automatically. If a commit is blocked by hook changes, review what was updated, stage it, and retry the commit:

```
git diff
git add -A
git commit
```

CI runs `pre-commit run --all-files` in the `PR Test` workflow, so running pre-commit locally helps catch issues before pushing.

### Unit tests

Be sure to extend the existing tests when fixing an issue.

### Sign your work

Use the sign-off line at the end of the patch. Your signature certifies that you wrote the patch or otherwise have the right to pass it on as an open-source patch. If you can certify the below (from [developercertificate.org](http://developercertificate.org/)):

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
660 York Street, Suite 102,
San Francisco, CA 94110 USA

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

Then add a line to every git commit message:

```
Signed-off-by: Kris Smith <kris.smith@email.com>
```

**Note**: Use your real name.

If you set your `user.name` and `user.email` git configurations, your commit can be signed automatically with `git commit -s` or `git commit -S`.

## Branches, tags, and releases

Intel® SHMEM is developed in an internal repository, and this repository is updated at each release. Each release is prepared on a `release/X.Y.Z` branch, merged into `main` through a pull request, and tagged `vX.Y.Z` on `main`. Release notes are in [RELEASE_NOTES.md](RELEASE_NOTES.md).

### Verifying a release

Starting with release 1.6.1, each GitHub release includes a source archive `ishmem-X.Y.Z.tar.gz`, its SHA-256 checksum, and a [Sigstore](https://www.sigstore.dev/) bundle `ishmem-X.Y.Z.tar.gz.sigstore.json`. The archive is signed by the release workflow of this repository, without a long-lived key. To verify it, install [cosign](https://docs.sigstore.dev/cosign/system_config/installation/) and run the following, replacing `X.Y.Z` with the release you downloaded:

```
cosign verify-blob --bundle ishmem-X.Y.Z.tar.gz.sigstore.json \
  --certificate-identity https://github.com/oneapi-src/ishmem/.github/workflows/sign-release.yml@refs/tags/vX.Y.Z \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  ishmem-X.Y.Z.tar.gz
```

The certificate identity names the release tag, so a signature made for any other release is rejected.

Use the signed archive rather than the "Source code" archives that GitHub generates automatically, which are not signed.
