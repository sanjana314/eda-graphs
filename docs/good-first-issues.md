# Starter issues to open on GitHub (label: `good first issue`)

1. **Parse DEF `ROWS`** into `Design.rows` (name, site, origin, orientation, count, step).
2. **Support `.def.gz`**: transparently open gzip files in `read_def` / `read_lef`.
3. **Add a `macro_pin_density` channel** to `maps.py`.
4. **Verilog: handle escaped identifiers with spaces** (`\bus[3] `).
5. **`Design.to_networkx_bipartite` docs**: a notebook on the OpenROAD `gcd` example.
6. **Add `--channels` option** to `eda-graphs maps`.
7. **Benchmark** parsing time on a 100k-cell DEF and add the results to the README.
