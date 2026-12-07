//! Every query answer is checked against a scan of the sequences.

use awry_fmindex::{Alphabet, BuildOptions, FmIndex, Hit, Nucleotide, Protein};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn seq(&mut self, letters: &[u8], len: usize) -> Vec<u8> {
        (0..len).map(|_| letters[self.below(letters.len())]).collect()
    }
}

fn scan<A: Alphabet>(seqs: &[Vec<u8>], query: &[u8]) -> Vec<Hit> {
    let encode = |s: &[u8]| s.iter().map(|&b| A::encode(b)).collect::<Vec<u8>>();
    let q = encode(query);
    let mut hits = Vec::new();
    if q.is_empty() || q.contains(&255) {
        return hits;
    }
    for (sequence, seq) in seqs.iter().enumerate() {
        let s = encode(seq);
        for offset in 0..(s.len() + 1).saturating_sub(q.len()) {
            if s[offset..offset + q.len()] == q[..] {
                hits.push(Hit { sequence, offset });
            }
        }
    }
    hits
}

/// Build an index over random sequences drawn from `letters` and compare it
/// with a scan on queries cut from the sequences, mutated, and random.
fn check<A: Alphabet>(seed: u64, letters: &[u8], lens: &[usize], options: &BuildOptions) {
    let mut rng = Rng(seed);
    let seqs: Vec<Vec<u8>> = lens.iter().map(|&len| rng.seq(letters, len)).collect();
    let records = seqs.iter().enumerate().map(|(i, s)| (format!("seq{i}"), s));
    let index = FmIndex::<A>::from_records(records, options).unwrap();
    assert_eq!(index.num_sequences(), seqs.len());
    assert_eq!(index.len(), lens.iter().sum::<usize>() + lens.len());
    for (i, s) in seqs.iter().enumerate() {
        assert_eq!(index.sequence_len(i), s.len());
        assert_eq!(index.sequence_name(i), format!("seq{i}"));
    }

    let mut queries: Vec<Vec<u8>> = vec![Vec::new(), b"-".to_vec(), b"A1".to_vec()];
    for _ in 0..400 {
        let s = &seqs[rng.below(seqs.len())];
        let len = 1 + rng.below(s.len().min(40));
        let at = rng.below(s.len() - len + 1);
        let mut q = s[at..at + len].to_vec();
        match rng.below(4) {
            0 => q[rng.below(len)] = letters[rng.below(letters.len())],
            1 => q.make_ascii_lowercase(),
            2 => q = rng.seq(letters, len),
            _ => {}
        }
        queries.push(q);
    }
    // Whole sequences, and matches that would have to cross a boundary.
    queries.extend(seqs.iter().take(4).cloned());
    for pair in seqs.windows(2).take(4) {
        let mut q = pair[0][pair[0].len().saturating_sub(3)..].to_vec();
        q.extend(&pair[1][..pair[1].len().min(3)]);
        queries.push(q);
    }

    let located = index.locate_many(&queries);
    let counted = index.count_many(&queries);
    for (i, q) in queries.iter().enumerate() {
        let want = scan::<A>(&seqs, q);
        let text = String::from_utf8_lossy(q);
        assert_eq!(index.count(q), want.len(), "count of {text}");
        assert_eq!(counted[i], want.len(), "batch count of {text}");
        let mut got = index.locate(q);
        got.sort();
        assert_eq!(got, want, "locate of {text}");
        let mut got = located[i].clone();
        got.sort();
        assert_eq!(got, want, "batch locate of {text}");
        // The step-at-a-time API agrees with the whole-query search.
        let stepped = q.iter().rev().fold(index.full_range(), |r, &b| index.extend_left(r, b));
        if !q.is_empty() {
            assert_eq!(stepped.len(), want.len(), "stepped count of {text}");
        }
    }
}

fn options(rate: usize, kmer_len: Option<u32>) -> BuildOptions {
    BuildOptions { sa_sample_rate: rate, kmer_len, ..Default::default() }
}

#[test]
fn nucleotide() {
    let shapes: [&[usize]; 6] =
        [&[1], &[2, 1, 1], &[37], &[500, 1, 300, 128, 127], &[20_000], &[3000; 40]];
    for (i, lens) in shapes.iter().enumerate() {
        for (rate, k) in [(1, Some(0)), (8, None), (5, Some(3)), (32, Some(6))] {
            check::<Nucleotide>(i as u64, b"ACGT", lens, &options(rate, k));
            check::<Nucleotide>(100 + i as u64, b"ACGTACGTACGTNRUacgtn", lens, &options(rate, k));
            // Long runs and repeats: a two-letter text.
            check::<Nucleotide>(200 + i as u64, b"AAAC", lens, &options(rate, k));
        }
    }
}

#[test]
fn protein() {
    let shapes: [&[usize]; 5] = [&[1], &[3, 1], &[191, 192, 193], &[20_000], &[400; 60]];
    for (i, lens) in shapes.iter().enumerate() {
        for (rate, k) in [(1, Some(0)), (8, None), (7, Some(2))] {
            check::<Protein>(i as u64, b"ACDEFGHIKLMNPQRSTVWY", lens, &options(rate, k));
            check::<Protein>(100 + i as u64, b"ACDEFGHIKLMNPQRSTVWYXBZ*acdxy", lens, &options(rate, k));
            check::<Protein>(200 + i as u64, b"LLLA", lens, &options(rate, k));
        }
    }
}

#[test]
fn fasta_and_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("in.fa");
    std::fs::write(&path, ">one first\r\nACGT\r\nAC\n\n>two\nGGGACGT\n").unwrap();
    let index = FmIndex::<Nucleotide>::from_fasta(&path, &BuildOptions::default()).unwrap();
    assert_eq!(index.sequence_name(0), "one first");
    assert_eq!(index.sequence_len(0), 6);
    let mut hits = index.locate(b"ACGT");
    hits.sort();
    assert_eq!(hits, [Hit { sequence: 0, offset: 0 }, Hit { sequence: 1, offset: 3 }]);
    assert_eq!(index.count(b"ACG"), 2);
    assert_eq!(index.count(b"ACGGG"), 0, "no match across a boundary");

    let build = |records: Vec<(&str, &str)>| {
        FmIndex::<Nucleotide>::from_records(records, &BuildOptions::default()).map(|_| ())
    };
    assert!(build(vec![]).is_err());
    assert!(build(vec![("a", "")]).is_err());
    assert!(build(vec![("a", "AC-GT")]).is_err());
}

#[test]
fn save_and_load() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.awfmi");
    let mut rng = Rng(9);
    let seqs: Vec<Vec<u8>> = [5000, 1, 700].iter().map(|&len| rng.seq(b"ACGTN", len)).collect();
    let records = seqs.iter().enumerate().map(|(i, s)| (format!("name {i}"), s));
    for k in [Some(0), None] {
        let built = FmIndex::<Nucleotide>::from_records(records.clone(), &options(4, k)).unwrap();
        built.save(&path).unwrap();
        let loaded = FmIndex::<Nucleotide>::load(&path).unwrap();
        assert_eq!(loaded.len(), built.len());
        assert_eq!(loaded.kmer_len(), built.kmer_len());
        assert_eq!(loaded.sequence_name(2), "name 2");
        for _ in 0..300 {
            let len = 1 + rng.below(30);
            let at = rng.below(5000 - len);
            let q = &seqs[0][at..at + len];
            let (mut a, mut b) = (built.locate(q), loaded.locate(q));
            a.sort();
            b.sort();
            assert_eq!(a, scan::<Nucleotide>(&seqs, q));
            assert_eq!(a, b);
        }
    }
    assert!(FmIndex::<Protein>::load(&path).is_err(), "wrong alphabet");
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(FmIndex::<Nucleotide>::load(&path).is_err(), "truncated file");
    std::fs::write(&path, b"not an index").unwrap();
    assert!(FmIndex::<Nucleotide>::load(&path).is_err());
}
