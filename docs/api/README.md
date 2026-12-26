# bmel API reference

bmel exposes a Python package `bmel` under `src/bmel/` and a CLI entry point
`bmel = bmel.cli:main`. The [index](index.md) lists modules and public
entry points; the Sphinx API source is [`../source/api.rst`](../source/api.rst).

## Quick example

```python
import bmel
tree = bmel.bme(dm)            # exact linear-space BME from a distance matrix
tree = bmel.nni(tree, dm)      # exact balanced NNI refinement
tree = bmel.spr(tree, dm)      # balanced SPR refinement
```

CLI: `bmel -i alignment.fasta -o tree.nwk --nni` (see `docs/source/cli.rst`).
