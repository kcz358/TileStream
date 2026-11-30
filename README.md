# TileStream Project Website

Static project page adapted from the paper's supplementary material. All
videos, transcripts, data, figures, styles, and scripts are local to this
branch. No package installation or build step is required.

## GitHub Pages

Upload this `gh-pages` branch to `kcz358/TileStream`, then open the repository's
**Settings > Pages** and select:

- Source: **Deploy from a branch**
- Branch: **gh-pages**
- Folder: **/(root)**

The planned address is `https://kcz358.github.io/TileStream/`. GitHub and Hugging
Face resource links are placeholders under `kcz358` until the release.

## Local Preview

Open `index.html` directly in a browser. All asset paths are relative, so the
same files also work under GitHub Pages' `/TileStream/` project path.

## Content

- `index.html`: project overview, results, authors, protocol, and citation.
- `app.js`: codec charts, clip tabs, and synchronized transcript players.
- `data.js`: paper supplementary data and measured demo outputs.
- `images/`: raster figures rendered from the paper.
- `videos/`: codec comparisons, streaming demos, and training examples.
- `.nojekyll`: serve the branch as a plain static site.
