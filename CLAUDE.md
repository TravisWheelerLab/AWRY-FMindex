# AWRY-FMindex

## Benchmarking

This machine has two sockets and other people use it. Pin every timing run to one NUMA node with `numactl --cpunodebind=0 --membind=0`, check `uptime` before you start, and run each measurement at least twice.

The default x86-64 target has no POPCNT instruction. The query loops in `src/index.rs` are compiled a second time with POPCNT, and the code uses that copy when the CPU has the instruction. Queries from a default build run about as fast as from a native one. Everything else, including index construction and `examples/rank_layouts.rs`, still compiles `count_ones` to a software popcount, so build with `RUSTFLAGS="-C target-cpu=native"` when you time those.

The BWT blocks ask the kernel for huge pages. To see whether it granted them, read `AnonHugePages` in `/proc/<pid>/smaps_rollup` while the process runs.

Benchmark programs:

- `examples/rank_layouts.rs [log2_len]` times rank on a random BWT, for this crate's blocks and for a Rust copy of the AvxWindowFmIndex block layout.
- `examples/genome_bench.rs <fasta> [query_len] [num_queries]` builds an index from a FASTA file and times count and locate on queries cut from it. hg38 is at `/data/genomes/hg38.fa`.
- `../compare` holds the drivers and logs for the hg38 comparison against the C AvxWindowFmIndex and AWRY 0.3.1.
