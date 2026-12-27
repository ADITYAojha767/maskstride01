# Maintaining Maskstride

The maintainers of Bloodstride Labs own the native package, bindings and release archives. Start with a clean checkout and the version of Blood in the CI workflow.

## Changes

1. Add a small case demonstrating the behavior. Check direct, packed and blockwise paths where applicable.
2. Run `python build.py` and `python -m unittest -v`. Do not mix the compiler stores of two separate checkouts.
3. Rebuild WebAssembly from the README after changing the kernel. Copy the resulting `site/maskstride.wasm` into `wasm/`. Keep wasm/vision.mjs and site/vision.mjs synchronized. Run `node verify_wasm.js` and `node wasm/test.mjs`.
4. For performance changes, rerun all workloads. Save new raw data separately. Explain the previous result, regression cases and any machine or version changes. Run python tools/render_scores.py to sync the overlap tables and chart, then refresh the summary prose and vision table using the same raw samples.
5. Preview `site/` with a local server. Check the mask slider, copy controls, benchmark selectors and mobile navigation. Keep the source and release links working.

## Packaging and releases

- Keep versions synchronized in the Blood manifest, Python adapter, package builder, npm metadata, site and documentation. Use a fresh tag for each changed release. Do not replace an existing public artifact.
- On Windows x64 and Linux x64, build the native library, install the wheel utility and run `python tools/package.py`. Build wheels on CPython 3.11+ with Python development headers. Verify the _msbuffers extension loads after installing in a clean folder. Both builds target x86-64-v3. The Windows tag does not express this CPU requirement. Label the download accordingly. Keep the original Linux wheel for GitHub downloads. Use only the auditwheel-repaired and tested manylinux wheel for PyPI.
- Run `npm pack ./wasm --pack-destination dist --ignore-scripts`. The only computation engine in that archive is the compiled Blood module. Check contents with `npm pack ./wasm --dry-run`.
- Install the wheel and the tarball into clean directories outside the repository. Recheck imports, the README example, malformed input and repeat calls. Record SHA-256 digests and attach tested assets and notices to GitHub Releases.
- After publishing, download via the public links and repeat installation. Check the release workflow and document known limitations. Changes to the static site need a separate browser upload in Vercel.

## PyPI publishing

The PyPI trusted publisher is bound to Bloodstride-Labs/maskstride, the pypi environment and publish-pypi.yml. Only the main branch can use that environment. For a new version, review the published release assets and update the two filenames, the tag, the version URLs and SHA-256 hashes in that workflow through a PR. Run the workflow manually from main. Verify the files on PyPI against those hashes and install the exact version in a clean environment before updating public installation links.

## Ongoing checks

The Check workflow covers pushes, pull requests and a weekly run with the pinned compiler. Review failures before accepting a dependency upgrade. Update the toolchain checksum alongside a version bump. Test on supported operating systems before declaring support. Report failures privately if they expose sensitive data. See [security guidance](SECURITY.md).

For a bad release, mark it as affected, direct users to the last passing version and publish a corrected tag with a regression test. Do not silently alter a previous measurement or reissue a version number.
