.. _making_a_release:

Release Process for Neuroconv
=============================

A release is three steps on ``main``: the release commit, the GitHub release, and the post-release bump.
Nothing else may be merged into ``main`` between the first and the last. A commit merged while
``pyproject.toml`` reads a released number claims that release in the provenance record of every file written
from that checkout, which is what the ``.dev0`` suffix exists to prevent (see step 4).

1. **Check Before Releasing**:

   - Clear the deprecations that come due at this version. A deprecation names the version it is removed in
     (see :ref:`deprecations`), so search the source for the version being released and remove what names it.
     Removals happen at a minor version, never in a patch.
   - Ensure that no requirement files include pointers to `git`-based dependencies (including specific branches or
     commit hashes). All dependencies for a PyPI release should point to released package versions available on
     conda-forge or PyPI. Search ``pyproject.toml`` for ``@ git``.

2. **Make the Release Commit**:

   - The entries for the release are one file each under ``changelog_entries/`` (see :ref:`sec-contributing`).
     Assemble them into ``CHANGELOG.md``, which also deletes the entry files, with the release version and its date:

     .. code-block:: bash

         $ towncrier build --version 0.11.0 --date "December 16, 2026"

   - Read the assembled section to check the entries hold up as a list. Do not edit ``CHANGELOG.md`` by hand.
   - Drop the ``.dev0`` suffix in ``pyproject.toml``, so that ``0.11.0.dev0`` becomes ``0.11.0``. Nothing may be
     published to PyPI with that suffix.
   - Commit both as ``Release v0.11.0`` and push to ``main``.
   - Continuous integration runs on pull requests, so a commit pushed straight to ``main`` is not tested. If the
     release commit changes more than the changelog and the version, run the tests on it with
     ``gh workflow run deploy-tests.yml --ref main``.

3. **Publish the Release on GitHub**:

   - Publishing the release creates its tag, so there is no tag to push by hand. The title and the tag are the
     release version with a leading ``v``, for example ``v0.11.0``.
   - The body is the section of ``CHANGELOG.md`` for this version, copied as is, from its ``# v0.11.0`` header down
     to the next ``# v`` header.

     .. code-block:: bash

         $ gh release create v0.11.0 --title "v0.11.0" --notes-file <changelog section> --target <release commit>

   - Publishing the release, not creating a tag, triggers ``auto-publish.yml``, which builds the distributions and
     uploads them to PyPI. It only runs for tags that start with ``v``. The docker image build starts after it.
   - Follow the upload with ``gh run watch``, then check that the version is on PyPI.

4. **Post-Release: Bump the Version**:

   - Bump the version string, and nothing else, to the next release with a ``.dev0`` suffix, and commit it as
     ``Post-release bump to v0.11.1.dev0``. `Example <https://github.com/catalystneuro/neuroconv/commit/9c256d7f7a8865090995820a0596f7e58cfdb74e>`_
   - The number is the release that is planned next: the next patch by default, or the next minor once that is the
     plan. New deprecations compute their removal version from it (see :ref:`deprecations`), so it should name the
     release they will ship in. When the plan changes from a patch to a minor, update the version on ``main``.
   - The suffix stays on ``main`` for the whole cycle. Every NWB file records the NeuroConv version that wrote it in
     its provenance record (see :ref:`provenance`), so ``0.11.1.dev0`` says the file was written from a checkout and
     ``0.11.1`` says it was written by the release. Without the suffix the two are indistinguishable and every file
     written during development claims to have been written by a version that did not exist yet.
   - PyPI only ever sees the clean number, since the suffix is dropped at step 2, so pins such as
     ``neuroconv==0.11.1`` resolve exactly as before. A ``.dev`` version is a pre-release, so
     ``pip install neuroconv`` would never resolve it even if one were published by mistake.
