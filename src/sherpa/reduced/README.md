# sherpa.reduced caches

```
fasta  -> kmerus -> walls -+
                           +-> qmap   (+ construction yaml)
.mcool -> hicmap ----------+
```

A cache is a folder `<root>/<block>/<key>/` with one `.npy` per column and a `meta.json`
(`block`, `version`, `inputs`, `params`, `id`, `stats`, `sherpa` commit, `-dirty` if the
tree had changes).
`id` hashes block + version + inputs + params; a downstream cache stores the `id` of its inputs.
Columns are read with `mmap_mode="r"` through the classes in `<block>/store.py`.
A build is skipped if a cache with the same `id` exists (`--force` to redo). It is written in
`<key>.tmp.<host>.<pid>` then renamed, so concurrent builds of the same key never mix.
