---
name: publish-pages
description: Publish the demo site to GitHub Pages. Use when asked to publish, deploy, ship or update the live demos or the Pages site for this repository.
---

# Publish the demo site to GitHub Pages

The site is deployed by `.github/workflows/pages.yml` on every push to `main`. Publishing therefore
means: verify locally, commit, push, then confirm the deploy. Nothing is uploaded by hand.

## Steps

1. **Verify before pushing.** Stop and report if either fails.
   ```sh
   pnpm typecheck
   pnpm --filter demo build
   ```
   If shaders, scenes or plugin code changed, also take a headless screenshot of each affected page
   and look at it (`errors=0` in the output is required):
   ```sh
   node scripts/shot.mjs showcase --out shots/check.png --wait 7000 --query "ui=0"
   ```
   Pages: `showcase canyon verdant strata lumina atmos horde lens patina`.

2. **Rebuild WASM only if a crate changed** (`packages/*/crate`): `pnpm build:wasm`, and commit the
   updated `packages/<name>/wasm/*.wasm`. The workflow has no Rust toolchain and uses the committed
   files.

3. **Keep the agent docs in step.** If `llms.txt` changed, copy it to the site root:
   `cp llms.txt apps/demo/public/llms.txt`.

4. **Commit and push to `main`.** Stage specific files (never `shots/`, never reference photos).
   Follow the commit attribution rules in force for the session.
   ```sh
   git add <files> && git commit -m "<message>" && git push origin main
   ```

5. **Confirm the deploy.**
   ```sh
   gh run watch "$(gh run list --workflow pages.yml --limit 1 --json databaseId -q '.[0].databaseId')" --exit-status
   ```
   On failure, read `gh run view <id> --log-failed`, fix, and push again.

6. **Check the live site** returns 200 for the pages that changed:
   ```sh
   base="$(gh api repos/{owner}/{repo}/pages -q .html_url)"
   for p in "" showcase.html llms.txt; do curl -s -o /dev/null -w "%{http_code} $p\n" "$base$p"; done
   ```
   Report the live URL and anything that was not verified.

## Notes

- Vite builds with `base: './'`, so the site works under the repository sub-path. Asset URLs in demo
  code must stay relative (`./showcase/car_hatch.glb`), never root-absolute.
- A new demo page needs an entry in `apps/demo/vite.config.ts` and a card in `apps/demo/index.html`.
- First-time setup for a fork: `gh api -X POST repos/{owner}/{repo}/pages -f build_type=workflow`.
- Pushing publishes publicly. Do it only when the user has asked to publish.
