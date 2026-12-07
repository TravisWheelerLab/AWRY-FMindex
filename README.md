# AWRY-FMindex

AWRY-FMindex is a Rust FM-index for nucleotide and protein sequence. It counts and locates exact matches of short queries in a large collection of sequences, such as a genome assembly or a protein database. It is a rewrite of [AvxWindowFmIndex](https://github.com/TravisWheelerLab/AvxWindowFmIndex) and uses [sufr](https://github.com/TravisWheelerLab/sufr) to build the suffix array.

The crate is new and not yet on crates.io. The API may change.

## Usage

Add the crate as a git dependency:

```toml
[dependencies]
awry-fmindex = { git = "https://github.com/TravisWheelerLab/AWRY-FMindex" }
```

Build an index, search it, and save it:

```rust
use awry_fmindex::{BuildOptions, FmIndex, Hit, Nucleotide};

# fn main() -> Result<(), awry_fmindex::Error> {
// From a FASTA file: FmIndex::<Nucleotide>::from_fasta("genome.fa", &options)
let records = [("chr1", "ACGTACGTTTGACGT"), ("chr2", "GGACGTAA")];
let index = FmIndex::<Nucleotide>::from_records(records, &BuildOptions::default())?;

assert_eq!(index.count(b"ACGT"), 4);

let mut hits = index.locate(b"ACGT");
hits.sort();
assert_eq!(hits[3], Hit { sequence: 1, offset: 2 });
assert_eq!(index.sequence_name(1), "chr2");

// Many queries at once, spread over the rayon thread pool.
let queries = [b"ACG".as_slice(), b"TTTG", b"CCCC"];
assert_eq!(index.count_many(&queries), [4, 1, 0]);
let located: Vec<Vec<Hit>> = index.locate_many(&queries);
assert_eq!(located[1], [Hit { sequence: 0, offset: 7 }]);

# let dir = tempfile::tempdir().unwrap();
# let path = dir.path().join("genome.awfmi");
index.save(&path)?;
let index = FmIndex::<Nucleotide>::load(&path)?;
assert_eq!(index.count(b"ACGT"), 4);
# Ok(())
# }
```

Use `FmIndex::<Protein>` for protein. `count_many`, `search_many` and `locate_many` work on 16 queries at a time in each thread (see [Design](#design)). On hg38, `count_many` on one thread took 579 ns per query and `count` in a loop took 3,302 ns. `search` and `extend_left` give the range of suffix array rows for a query, for callers that extend matches one letter at a time.

`BuildOptions` has three fields:

- `sa_sample_rate` (default 8): the index keeps one suffix array value in this many. Locate takes about this many steps per hit, and the samples take about 32/rate bits per symbol for a genome-sized text.
- `kmer_len` (default `None`): the length of the k-mers in the lookup table. `None` picks the longest k up to 12 (nucleotide) or 5 (protein) whose table has at most one entry per 8 symbols of text, which gives k = 12 for a human genome. `Some(0)` builds no table.
- `temp_dir` (default: the system temporary directory): where sufr writes the suffix array during the build. It needs 4 bytes per symbol, or 8 for texts of 2<sup>32</sup> symbols or more.

### Letters

Matching ignores case.

| Alphabet | Letters | Everything else |
|---|---|---|
| `Nucleotide` | `A C G T`, with `U` read as `T` | Any other letter is stored as `N`. |
| `Protein` | The 20 standard residues | Any other letter, and `*`, is stored as `X`. |

The ambiguity letter (`N` or `X`) is an ordinary letter in the index, so a query `N` matches any ambiguous base in the text, and a query `X` any ambiguous residue. The build rejects bytes that are not letters (or `*` for protein). A query containing such a byte matches nothing.

The index keeps sequences apart, so a match never spans two sequences.

## Design

The index follows AvxWindowFmIndex: the BWT is stored in blocks of bit-planes, a k-mer table replaces the first k steps of a search, and the suffix array is sampled by row and bit-packed. AWRY-FMindex differs from it in these ways:

- A nucleotide block holds 128 positions in one 64-byte cache line: three bit-planes of 128 bits and five 25-bit counters. Counters are relative to a superblock table that stays in cache. Counting a letter in a block takes a few ANDs and XORs and two 64-bit popcounts. A protein block holds 192 positions in three cache lines. AvxWindowFmIndex uses 160 bytes per 256 nucleotide positions (5 bits per base, two or three cache lines per rank) and 352 bytes per 256 protein positions (11 bits per residue). The query code does not use AVX2. Each bit-plane of a nucleotide block is two 64-bit words, and most of the time a rank takes is spent waiting for its block to arrive from memory.
- The separator between sequences is a BWT symbol with no counter, so no search can extend across it. A locate walk that reaches one looks up the sequence start in a small table.
- sufr sorts the suffixes and writes the suffix array to a file. The build then reads that file in parallel chunks to fill the BWT and the samples, so it never holds the whole suffix array in memory.
- In the batch calls, each thread advances 16 searches or locate walks in turn and prefetches each one's next block, so the memory reads for different queries overlap.
- On Linux the build asks for transparent huge pages for the BWT. A rank is one random read, and a 1.6 GB BWT spans about 400,000 pages of 4 KB, far more than the TLB holds, so with small pages most reads also miss the TLB. On a 4-billion-symbol test BWT, huge pages cut rank latency by about half.
- The query loops are compiled twice, with and without POPCNT, and the code picks one at run time. Queries from a default build run about as fast as from one built with `-C target-cpu=native`.

## Performance

On hg38 (3.2 billion bases, 455 sequences), with 1 million 50-mers taken from the genome (a quarter with one substitution), suffix array sample rate 8 and k = 12:

| | AWRY-FMindex | AvxWindowFmIndex | AWRY 0.3.1 |
|---|---|---|---|
| Build, wall time | 65 s | 11.5 min | 19 min |
| Build, peak memory | 17.7 GB | 33 GB | 44 GB |
| Index size | 3.3 GB | 3.9 GB | 3.9 GB |
| Count, 1 thread, per query | 579 ns | 2,691 ns | 6,706 ns |
| Count, 96 threads, per query | 13.6 ns | 46.1 ns | 77.0 ns |
| Locate, 1 thread, per hit | 222 ns | 827 ns | did not finish |
| Locate, 96 threads, per hit | 10.7 ns | 15.2 ns | did not finish |

How these were measured:

- All runs were pinned to one NUMA node of a shared two-socket Xeon Platinum 8568Y+.
- Query times use each library's batch API and are the best of three runs. Builds ran once each.
- Index size is the size in memory for AWRY-FMindex and the file size for the other two.
- The AvxWindowFmIndex build ran on one thread; the other two used 96.
- AWRY 0.3.1 replaces lowercase sequence with `N`, so it indexed an uppercased copy of hg38. Its locate did not finish within 600 s on this multi-sequence input.
- All three libraries reported the same 24,179,657 occurrences, and AWRY-FMindex and AvxWindowFmIndex reported the same hit positions.

## Building and testing

```sh
cargo test --release
```

The tests compare count and locate against a scan of the sequences for both alphabets, with and without the k-mer table, and check that a saved index loads back the same.

Two example programs time the index:

- `examples/genome_bench.rs <fasta> [query_len] [num_queries]` builds an index from a FASTA file and times count and locate.
- `examples/rank_layouts.rs [log2_len]` times rank on a random BWT for this crate's blocks and for a copy of the AvxWindowFmIndex block layout.

Index construction and `rank_layouts` do not have the run-time POPCNT check. Build with `RUSTFLAGS="-C target-cpu=native"` when you time them.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
