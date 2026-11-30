# Roadmap

## v0.2: Parsing coverage
- [ ] DEF `BLOCKAGES`, `REGIONS`, `ROWS`, `TRACKS`, `GCELLGRID`
- [ ] Verilog positional port connections and `assign` aliasing
- [ ] Liberty (`.lib`) reader for pin capacitance and cell delay features
- [ ] Gzip-compressed `.def.gz` and `.v.gz` input

## v0.3: Labels and datasets
- [ ] Parse OpenROAD global-route congestion reports into per-tile labels
- [ ] Parse OpenSTA reports into per-pin slack and arrival labels
- [ ] Loader for the CircuitNet dataset format
- [ ] `torch_geometric.data.Dataset` wrapper over a directory of designs

## v0.4: Performance
- [ ] Vectorised RUDY for designs with 1M+ nets
- [ ] Optional Rust/C++ DEF tokenizer

## Docs
- [ ] Tutorial notebook on the `gcd` / `aes` designs from OpenROAD-flow-scripts
