//! The index and its queries.

use crate::alphabet::{Alphabet, INVALID};
use crate::block::Block;
use crate::bwt::Bwt;
use crate::packed::PackedInts;
use rayon::prelude::*;
use std::marker::PhantomData;
use std::ops::Range;

/// Searches or locate walks advanced together in one thread. Each one's next
/// block is prefetched while the others take their step.
const INTERLEAVE: usize = 16;
/// Queries per parallel task in the batch calls.
const BATCH: usize = 1024;

/// One occurrence of a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Hit {
    /// Index of the sequence, in input order.
    pub sequence: usize,
    /// 0-based offset of the match within the sequence.
    pub offset: usize,
}

pub struct FmIndex<A: Alphabet> {
    pub(crate) bwt: Bwt<A::Block>,
    /// `c[s]` is the number of suffixes that start with a symbol below `s`.
    pub(crate) c: Vec<u64>,
    /// Suffix array values of rows 0, rate, 2 * rate, ...
    pub(crate) samples: PackedInts,
    pub(crate) rate: usize,
    /// Rows whose BWT symbol is a boundary, ascending, each with its suffix
    /// array value, which is the start of a sequence. A locate walk ends at
    /// such a row, so no rank is ever taken of a boundary.
    pub(crate) boundary_rows: Vec<u64>,
    pub(crate) boundary_pos: Vec<u64>,
    pub(crate) seq_starts: Vec<usize>,
    pub(crate) seq_names: Vec<String>,
    pub(crate) kmers: Option<KmerTable>,
    pub(crate) _alphabet: PhantomData<A>,
}

/// Search ranges for every k-mer of unambiguous letters. A k-mer's index
/// reads its letters right to left, so the last letter is the most
/// significant digit.
pub(crate) struct KmerTable {
    pub(crate) k: usize,
    pub(crate) ranges: Ranges,
}

pub(crate) enum Ranges {
    Narrow(Vec<[u32; 2]>),
    Wide(Vec<[u64; 2]>),
}

impl KmerTable {
    #[inline(always)]
    fn get(&self, i: usize) -> (usize, usize) {
        match &self.ranges {
            Ranges::Narrow(v) => (v[i][0] as usize, v[i][1] as usize),
            Ranges::Wide(v) => (v[i][0] as usize, v[i][1] as usize),
        }
    }

    #[inline(always)]
    fn prefetch(&self, i: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = match &self.ranges {
                Ranges::Narrow(v) => v.as_ptr().wrapping_add(i) as *const i8,
                Ranges::Wide(v) => v.as_ptr().wrapping_add(i) as *const i8,
            };
            // SAFETY: prefetch has no architectural effect on any address.
            unsafe { _mm_prefetch(p, _MM_HINT_T0) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = i;
    }

    fn heap_bytes(&self) -> usize {
        match &self.ranges {
            Ranges::Narrow(v) => v.len() * 8,
            Ranges::Wide(v) => v.len() * 16,
        }
    }
}

/// Whether the CPU has a POPCNT instruction. The query loops are compiled
/// twice when the build target does not promise one: once with POPCNT and
/// once without, and this picks between them. The answer is cached by std.
#[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
#[inline(always)]
fn has_popcnt() -> bool {
    std::is_x86_feature_detected!("popcnt")
}

/// A backward search in progress.
struct Search<'q> {
    query: &'q [u8],
    id: usize,
    /// Letters of the query not yet matched.
    left: usize,
    lo: usize,
    hi: usize,
    /// K-mer table entry to read before the first step.
    seed: Option<usize>,
}

impl<A: Alphabet> FmIndex<A> {
    pub(crate) fn assemble(
        bwt: Bwt<A::Block>,
        samples: PackedInts,
        rate: usize,
        boundaries: Vec<(u64, u64)>,
        seq_starts: Vec<usize>,
        seq_names: Vec<String>,
        kmer_len: Option<u32>,
    ) -> Self {
        let n = bwt.len();
        let ranked = A::Block::RANKED;
        let mut c = vec![seq_names.len() as u64; ranked + 1];
        for s in 0..ranked {
            c[s + 1] = c[s] + bwt.rank(s as u8, n);
        }
        debug_assert_eq!(c[ranked], n as u64);
        let mut index = FmIndex {
            bwt,
            c,
            samples,
            rate,
            boundary_rows: boundaries.iter().map(|b| b.0).collect(),
            boundary_pos: boundaries.iter().map(|b| b.1).collect(),
            seq_starts,
            seq_names,
            kmers: None,
            _alphabet: PhantomData,
        };
        let sigma = ranked - 1;
        let k = kmer_len.unwrap_or_else(|| {
            // The longest k-mer whose table has at most one entry per eight
            // symbols of text.
            let mut k = 0;
            while k < A::DEFAULT_KMER_LEN && sigma.pow(k + 1) <= n / 8 {
                k += 1;
            }
            k
        });
        if k > 0 {
            index.kmers = Some(index.build_kmers(k as usize));
        }
        index
    }

    /// Symbols in the index: every sequence, plus one boundary after each.
    pub fn len(&self) -> usize {
        self.bwt.len()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn num_sequences(&self) -> usize {
        self.seq_names.len()
    }

    pub fn sequence_name(&self, sequence: usize) -> &str {
        &self.seq_names[sequence]
    }

    pub fn sequence_len(&self, sequence: usize) -> usize {
        let end = self.seq_starts.get(sequence + 1).copied().unwrap_or(self.len());
        end - 1 - self.seq_starts[sequence]
    }

    /// Length of the k-mer table's k-mers, or 0 without a table.
    pub fn kmer_len(&self) -> usize {
        self.kmers.as_ref().map_or(0, |t| t.k)
    }

    /// Bytes of heap held by the BWT, the suffix array samples, and the k-mer
    /// table, in that order.
    pub fn heap_bytes(&self) -> [usize; 3] {
        [
            self.bwt.heap_bytes(),
            self.samples.heap_bytes(),
            self.kmers.as_ref().map_or(0, |t| t.heap_bytes()),
        ]
    }

    /// The range of every row: the search range of the empty string.
    pub fn full_range(&self) -> Range<usize> {
        0..self.len()
    }

    #[inline(always)]
    fn step(&self, sym: u8, lo: usize, hi: usize) -> (usize, usize) {
        let (a, b) = self.bwt.rank2(sym, lo, hi);
        let c = self.c[sym as usize];
        ((c + a) as usize, (c + b) as usize)
    }

    /// The rows whose suffixes start with `byte` followed by a match of
    /// `range`. Empty if `byte` is not sequence.
    pub fn extend_left(&self, range: Range<usize>, byte: u8) -> Range<usize> {
        let sym = A::encode(byte);
        if sym == INVALID || range.start >= range.end {
            return 0..0;
        }
        let (lo, hi) = self.step(sym, range.start, range.end);
        lo..hi.max(lo)
    }

    /// K-mer table digit of a symbol, or `None` for the ambiguity symbol.
    #[inline(always)]
    fn digit(sym: u8) -> Option<usize> {
        match sym.cmp(&A::AMBIGUOUS) {
            std::cmp::Ordering::Less => Some(sym as usize),
            std::cmp::Ordering::Greater if (sym as usize) < A::Block::RANKED => Some(sym as usize - 1),
            _ => None,
        }
    }

    #[inline(always)]
    fn digit_sym(digit: usize) -> u8 {
        (digit + (digit >= A::AMBIGUOUS as usize) as usize) as u8
    }

    /// K-mer table index for the last k letters of `query`, if the table
    /// covers them.
    #[inline(always)]
    fn seed(&self, query: &[u8]) -> Option<usize> {
        let table = self.kmers.as_ref()?;
        if query.len() < table.k {
            return None;
        }
        let sigma = A::Block::RANKED - 1;
        let mut index = 0;
        for &byte in query[query.len() - table.k..].iter().rev() {
            index = index * sigma + Self::digit(A::encode(byte))?;
        }
        Some(index)
    }

    #[inline(always)]
    fn start<'q>(&self, query: &'q [u8], id: usize) -> Search<'q> {
        let seed = self.seed(query);
        match (seed, &self.kmers) {
            (Some(i), Some(table)) => {
                table.prefetch(i);
                Search { query, id, left: query.len() - table.k, lo: 0, hi: 0, seed }
            }
            _ => Search { query, id, left: query.len(), lo: 0, hi: self.len(), seed: None },
        }
    }

    /// Advance a search by one table read or one letter. Returns the finished
    /// range once there is nothing left to do.
    #[inline(always)]
    fn advance(&self, s: &mut Search) -> Option<Range<usize>> {
        if let Some(i) = s.seed.take() {
            (s.lo, s.hi) = self.kmers.as_ref().unwrap().get(i);
        } else if s.left == 0 || s.lo >= s.hi {
            return Some(if s.lo < s.hi && !s.query.is_empty() { s.lo..s.hi } else { 0..0 });
        } else {
            s.left -= 1;
            let sym = A::encode(s.query[s.left]);
            if sym == INVALID {
                (s.lo, s.hi) = (0, 0);
                return Some(0..0);
            }
            (s.lo, s.hi) = self.step(sym, s.lo, s.hi);
        }
        self.bwt.prefetch(s.lo);
        self.bwt.prefetch(s.hi);
        None
    }

    /// The rows whose suffixes start with `query`. Letters are matched as the
    /// index stores them: case is ignored, and an ambiguous letter matches
    /// any ambiguous letter. An empty query matches nothing.
    pub fn search(&self, query: &[u8]) -> Range<usize> {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
        if has_popcnt() {
            // SAFETY: the CPU has POPCNT.
            return unsafe { self.search_popcnt(query) };
        }
        self.search_impl(query)
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
    #[target_feature(enable = "popcnt")]
    fn search_popcnt(&self, query: &[u8]) -> Range<usize> {
        self.search_impl(query)
    }

    #[inline(always)]
    fn search_impl(&self, query: &[u8]) -> Range<usize> {
        let mut s = self.start(query, 0);
        loop {
            if let Some(range) = self.advance(&mut s) {
                return range;
            }
        }
    }

    /// Number of occurrences of `query`.
    pub fn count(&self, query: &[u8]) -> usize {
        self.search(query).len()
    }

    /// Every occurrence of `query`, in no particular order.
    pub fn locate(&self, query: &[u8]) -> Vec<Hit> {
        self.locate_range(self.search(query))
    }

    /// The occurrences behind a range of rows.
    pub fn locate_range(&self, rows: Range<usize>) -> Vec<Hit> {
        let mut positions = Vec::with_capacity(rows.len());
        self.resolve(rows, &mut positions);
        positions.into_iter().map(|p| self.hit(p)).collect()
    }

    /// Search ranges of many queries, in input order.
    pub fn search_many<Q: AsRef<[u8]> + Sync>(&self, queries: &[Q]) -> Vec<Range<usize>> {
        queries
            .par_chunks(BATCH)
            .flat_map_iter(|chunk| self.search_interleaved(chunk))
            .collect()
    }

    /// Occurrence counts of many queries, in input order.
    pub fn count_many<Q: AsRef<[u8]> + Sync>(&self, queries: &[Q]) -> Vec<usize> {
        queries
            .par_chunks(BATCH)
            .flat_map_iter(|chunk| self.search_interleaved(chunk).into_iter().map(|r| r.len()))
            .collect()
    }

    /// Occurrences of many queries, in input order.
    pub fn locate_many<Q: AsRef<[u8]> + Sync>(&self, queries: &[Q]) -> Vec<Vec<Hit>> {
        queries
            .par_chunks(BATCH)
            .flat_map_iter(|chunk| {
                let ranges = self.search_interleaved(chunk);
                let mut positions = Vec::with_capacity(ranges.iter().map(|r| r.len()).sum());
                self.resolve(ranges.iter().cloned().flatten(), &mut positions);
                let mut rest = positions.as_slice();
                ranges.into_iter().map(move |r| {
                    let (mine, tail) = rest.split_at(r.len());
                    rest = tail;
                    mine.iter().map(|&p| self.hit(p)).collect::<Vec<Hit>>()
                }).collect::<Vec<_>>()
            })
            .collect()
    }

    /// Search a chunk of queries in one thread, a step at a time in turn.
    fn search_interleaved<Q: AsRef<[u8]>>(&self, queries: &[Q]) -> Vec<Range<usize>> {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
        if has_popcnt() {
            // SAFETY: the CPU has POPCNT.
            return unsafe { self.search_interleaved_popcnt(queries) };
        }
        self.search_interleaved_impl(queries)
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
    #[target_feature(enable = "popcnt")]
    fn search_interleaved_popcnt<Q: AsRef<[u8]>>(&self, queries: &[Q]) -> Vec<Range<usize>> {
        self.search_interleaved_impl(queries)
    }

    #[inline(always)]
    fn search_interleaved_impl<Q: AsRef<[u8]>>(&self, queries: &[Q]) -> Vec<Range<usize>> {
        let mut out = vec![0..0; queries.len()];
        let mut next = 0;
        let mut active: Vec<Search> = Vec::with_capacity(INTERLEAVE);
        loop {
            while active.len() < INTERLEAVE && next < queries.len() {
                active.push(self.start(queries[next].as_ref(), next));
                next += 1;
            }
            if active.is_empty() {
                return out;
            }
            let mut i = 0;
            while i < active.len() {
                match self.advance(&mut active[i]) {
                    Some(range) => out[active.swap_remove(i).id] = range,
                    None => i += 1,
                }
            }
        }
    }

    #[inline(always)]
    fn sampled(&self, row: usize) -> bool {
        if self.rate.is_power_of_two() {
            row & (self.rate - 1) == 0
        } else {
            row % self.rate == 0
        }
    }

    /// Append the text position of each row's suffix, in row order. The walks
    /// back to a sampled row run `INTERLEAVE` at a time.
    fn resolve<I: IntoIterator<Item = usize>>(&self, rows: I, out: &mut Vec<u64>) {
        #[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
        if has_popcnt() {
            // SAFETY: the CPU has POPCNT.
            return unsafe { self.resolve_popcnt(rows, out) };
        }
        self.resolve_impl(rows, out)
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "popcnt")))]
    #[target_feature(enable = "popcnt")]
    fn resolve_popcnt<I: IntoIterator<Item = usize>>(&self, rows: I, out: &mut Vec<u64>) {
        self.resolve_impl(rows, out)
    }

    #[inline(always)]
    fn resolve_impl<I: IntoIterator<Item = usize>>(&self, rows: I, out: &mut Vec<u64>) {
        let boundary = A::Block::BOUNDARY;
        let mut rows = rows.into_iter();
        // (current row, steps taken, slot in `out`)
        let mut active: Vec<(usize, u64, usize)> = Vec::with_capacity(INTERLEAVE);
        loop {
            while active.len() < INTERLEAVE {
                let Some(row) = rows.next() else { break };
                self.bwt.prefetch(row);
                active.push((row, 0, out.len()));
                out.push(0);
            }
            if active.is_empty() {
                return;
            }
            let mut i = 0;
            while i < active.len() {
                let (row, steps, slot) = active[i];
                if self.sampled(row) {
                    out[slot] = self.samples.get(row / self.rate) + steps;
                    active.swap_remove(i);
                    continue;
                }
                let sym = self.bwt.get(row);
                if sym == boundary {
                    let at = self.boundary_rows.partition_point(|&r| r < row as u64);
                    debug_assert_eq!(self.boundary_rows[at], row as u64);
                    out[slot] = self.boundary_pos[at] + steps;
                    active.swap_remove(i);
                    continue;
                }
                let next = (self.c[sym as usize] + self.bwt.rank(sym, row)) as usize;
                self.bwt.prefetch(next);
                active[i] = (next, steps + 1, slot);
                i += 1;
            }
        }
    }

    fn hit(&self, position: u64) -> Hit {
        let position = position as usize;
        let sequence = self.seq_starts.partition_point(|&s| s <= position) - 1;
        Hit { sequence, offset: position - self.seq_starts[sequence] }
    }

    fn build_kmers(&self, k: usize) -> KmerTable {
        let sigma = A::Block::RANKED - 1;
        let size = sigma.pow(k as u32);
        // Each parallel task owns the k-mers that share their last `fixed`
        // letters, a contiguous run of the table.
        let fixed = k.min(3);
        let chunk = sigma.pow((k - fixed) as u32);
        let mut wide = vec![[0u64; 2]; size];
        wide.par_chunks_mut(chunk).enumerate().for_each(|(mut j, out)| {
            let (mut lo, mut hi) = (0, self.len());
            let mut digits = [0usize; 3];
            for t in (0..fixed).rev() {
                digits[t] = j % sigma;
                j /= sigma;
            }
            for &d in &digits[..fixed] {
                if lo < hi {
                    (lo, hi) = self.step(Self::digit_sym(d), lo, hi);
                }
            }
            if lo < hi {
                self.fill_kmers(out, 0, chunk, lo, hi);
            }
        });
        let ranges = if self.len() <= u32::MAX as usize {
            Ranges::Narrow(wide.par_iter().map(|r| [r[0] as u32, r[1] as u32]).collect())
        } else {
            Ranges::Wide(wide)
        };
        KmerTable { k, ranges }
    }

    /// Fill `out[offset..offset + span]`, the k-mers that end with the
    /// letters matched so far.
    fn fill_kmers(&self, out: &mut [[u64; 2]], offset: usize, span: usize, lo: usize, hi: usize) {
        if span == 1 {
            out[offset] = [lo as u64, hi as u64];
            return;
        }
        let sigma = A::Block::RANKED - 1;
        let stride = span / sigma;
        for d in 0..sigma {
            let (l, h) = self.step(Self::digit_sym(d), lo, hi);
            if l < h {
                self.fill_kmers(out, offset + d * stride, stride, l, h);
            }
        }
    }
}
