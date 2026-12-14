# Maintainer release procedure (v0.4.1)

This is an overlay of changed/new files, not a repository replacement. Apply it to a clean local checkout of current main, inspect `git diff` and retain any newer unrelated edits. It is based on the supplied v0.4.0 archive plus the validated RC and known multilingual updates. Existing figures and license are unchanged. Do not re-tag or republish v0.4.0.

1. Create a release branch and extract the overlay at the repository root. Review and commit.
2. Install and test locally: `python -m pip install -e '.[test,benchmark]'`; `python -m pytest -q tests`.
3. Push branch, open a PR, wait for hosted CPU CI (Python 3.10–3.13), merge after review.
4. On updated main, confirm `git status`, `git rev-parse HEAD`, then `git tag -a v0.4.1 -m "RDA-means v0.4.1"` and `git push origin v0.4.1`. Never overwrite an existing release tag.
5. Run **Publish RDA-means to PyPI** from main with `release_sha` equal to the full tagged commit SHA (`git rev-list -n 1 v0.4.1`), `publish=false`. Inspect artifacts and tests. Then rerun with `publish=true` only after approval. Existing Trusted Publishing environment `pypi` must be configured.
6. Verify `python -m pip install rda-means==0.4.1` in a clean environment and the three Colab Quickstarts. Create the GitHub Release for the same tag using `RELEASE_NOTES_v0.4.1.md` (optional translations).
7. Verify Zenodo has archived the new release, then add its actual version DOI to citation metadata/docs as a subsequent documentation update. Old DOI 10.5281/zenodo.25108293 is only for v0.4.0; concept DOI 10.5281/zenodo.25108292 can remain.

The workflow never uploads automatically on tag push; production upload needs explicit opt-in. Hosted CI and external publication are not performed by this archive.
