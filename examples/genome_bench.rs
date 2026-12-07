//! Build a nucleotide index from a FASTA file and time queries cut from it.
//!
//! usage: genome_bench <fasta> [query_len] [num_queries]

use awry_fmindex::{BuildOptions, FmIndex, Nucleotide};
use std::time::Instant;

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let query_len: usize = args.get(2).map_or(50, |a| a.parse().unwrap());
    let num_queries: usize = args.get(3).map_or(1_000_000, |a| a.parse().unwrap());

    let t = Instant::now();
    let index = FmIndex::<Nucleotide>::from_fasta(path, &BuildOptions::default()).unwrap();
    let [bwt, sa, kmers] = index.heap_bytes().map(|b| b as f64 / 1e9);
    println!(
        "built in {:.1}s: {} symbols, {} sequences, k={}; BWT {bwt:.2} GB, SA samples {sa:.2} GB, k-mer table {kmers:.2} GB",
        t.elapsed().as_secs_f64(),
        index.len(),
        index.num_sequences(),
        index.kmer_len(),
    );

    // Queries: substrings of the input with no N, every fourth with one
    // substitution so that some searches end early.
    let text: Vec<u8> = std::fs::read(path)
        .unwrap()
        .split(|&b| b == b'\n')
        .filter(|l| !l.starts_with(b">"))
        .flatten()
        .copied()
        .collect();
    let mut seed = 7u64;
    let mut queries: Vec<Vec<u8>> = Vec::with_capacity(num_queries);
    while queries.len() < num_queries {
        let at = splitmix(&mut seed) as usize % (text.len() - query_len);
        let mut q = text[at..at + query_len].to_ascii_uppercase();
        if q.iter().any(|b| !b"ACGT".contains(b)) {
            continue;
        }
        if queries.len() % 4 == 0 {
            let i = splitmix(&mut seed) as usize % query_len;
            q[i] = b"ACGT"[(b"ACGT".iter().position(|&b| b == q[i]).unwrap() + 1) % 4];
        }
        queries.push(q);
    }
    drop(text);

    let per = |t: Instant| t.elapsed().as_nanos() as f64 / num_queries as f64;
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();

    let t = Instant::now();
    let total: usize = queries.iter().map(|q| index.count(q)).sum();
    println!("count, one at a time, 1 thread:    {:>8.0} ns/query  ({total} occurrences)", per(t));

    let t = Instant::now();
    let counts = one.install(|| index.count_many(&queries));
    println!("count, interleaved, 1 thread:      {:>8.0} ns/query", per(t));
    assert_eq!(counts.iter().sum::<usize>(), total);

    let t = Instant::now();
    let counts = index.count_many(&queries);
    println!("count, interleaved, {} threads:   {:>8.0} ns/query", rayon::current_num_threads(), per(t));
    assert_eq!(counts.iter().sum::<usize>(), total);

    // Locate only queries with at most 1000 occurrences, so that a few
    // repeats do not decide the timing.
    let few: Vec<&Vec<u8>> = queries.iter().zip(&counts).filter(|(_, &c)| c <= 1000).map(|(q, _)| q).collect();
    let hits_of = |v: &[Vec<awry_fmindex::Hit>]| v.iter().map(|h| h.len()).sum::<usize>();

    let t = Instant::now();
    let hits: usize = few.iter().map(|q| index.locate(q).len()).sum();
    let ns = t.elapsed().as_nanos() as f64;
    println!("locate, one query at a time, 1 thread: {:>6.0} ns/query, {:.0} ns/hit  ({} queries, {hits} hits)", ns / few.len() as f64, ns / hits as f64, few.len());

    let t = Instant::now();
    let located = one.install(|| index.locate_many(&few));
    let ns = t.elapsed().as_nanos() as f64;
    println!("locate, batch, 1 thread:               {:>6.0} ns/query, {:.0} ns/hit", ns / few.len() as f64, ns / hits as f64);
    assert_eq!(hits_of(&located), hits);

    let t = Instant::now();
    let located = index.locate_many(&few);
    let ns = t.elapsed().as_nanos() as f64;
    println!("locate, batch, {} threads:            {:>6.0} ns/query, {:.0} ns/hit", rayon::current_num_threads(), ns / few.len() as f64, ns / hits as f64);
    assert_eq!(hits_of(&located), hits);
}
