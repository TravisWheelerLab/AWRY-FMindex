//! The BWT as an array of rank blocks.

use crate::block::Block;
use rayon::prelude::*;

/// Blocks filled per parallel task while building.
const BUILD_CHUNK_BLOCKS: usize = 1 << 13;

/// Allocate `n` zeroed blocks on huge pages where the kernel allows it. Rank
/// on a large index is one random read per call, so on 4 KB pages most calls
/// also miss the TLB.
///
/// The pages are zeroed here, in parallel, and not by the allocator: for a
/// 64-byte-aligned layout `alloc_zeroed` writes the zeros itself, which
/// faults every page in at 4 KB before the huge-page request can be made.
pub(crate) fn zeroed_blocks<B: Block>(n: usize) -> Vec<B> {
    let layout = std::alloc::Layout::array::<B>(n).expect("block array too large");
    const ZERO_CHUNK: usize = 1 << 24;
    // SAFETY: `layout` has nonzero size because n >= 1. The parallel loop
    // writes disjoint byte ranges that together cover the whole allocation.
    // Every block type is plain integers, for which all-zero bytes are a
    // valid value equal to `B::ZERO`, so all `n` blocks are initialized when
    // the Vec is formed. The pointer comes from the global allocator with the
    // layout `Vec<B>` uses for capacity `n`.
    unsafe {
        let p = std::alloc::alloc(layout);
        if p.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        let (base, size) = (p as usize, layout.size());
        #[cfg(target_os = "linux")]
        {
            // madvise rejects a start address that is not page-aligned.
            let start = base.next_multiple_of(4096);
            if base + size > start {
                libc::madvise(start as *mut libc::c_void, base + size - start, libc::MADV_HUGEPAGE);
            }
        }
        (0..size.div_ceil(ZERO_CHUNK)).into_par_iter().for_each(|i| {
            let from = i * ZERO_CHUNK;
            let len = ZERO_CHUNK.min(size - from);
            std::ptr::write_bytes((base + from) as *mut u8, 0, len);
        });
        Vec::from_raw_parts(p as *mut B, n, n)
    }
}

pub struct Bwt<B: Block> {
    blocks: Vec<B>,
    /// `RANKED` absolute counts per superblock.
    supers: Vec<u64>,
    len: usize,
}

impl<B: Block> Bwt<B> {
    /// Build a BWT of `len` symbols. `fill(start, out)` writes the symbols of
    /// rows `start..start + out.len()` and is called from many threads.
    pub fn build(len: usize, fill: impl Fn(usize, &mut [u8]) + Sync) -> Self {
        // One block past the end so that rank(sym, len) has a block to read.
        let mut blocks = zeroed_blocks::<B>(len / B::POSITIONS + 1);

        blocks.par_chunks_mut(BUILD_CHUNK_BLOCKS).enumerate().for_each(|(i, chunk)| {
            let start = i * BUILD_CHUNK_BLOCKS * B::POSITIONS;
            let rows = (chunk.len() * B::POSITIONS).min(len.saturating_sub(start));
            let mut syms = vec![0u8; rows];
            fill(start, &mut syms);
            for (k, &sym) in syms.iter().enumerate() {
                debug_assert!((sym as usize) <= B::RANKED);
                chunk[k / B::POSITIONS].set(k % B::POSITIONS, sym);
            }
        });

        let per_super: Vec<Vec<u64>> = blocks
            .par_chunks_mut(1usize << B::BLOCKS_PER_SUPER_LOG2.min(40))
            .map(|chunk| {
                let mut run = vec![0u64; B::RANKED];
                for block in chunk {
                    let last = block.get(B::POSITIONS - 1);
                    for sym in 0..B::RANKED as u8 {
                        block.set_counter(sym, run[sym as usize]);
                        run[sym as usize] +=
                            block.count(sym, B::POSITIONS - 1) as u64 + (last == sym) as u64;
                    }
                }
                run
            })
            .collect();

        let mut supers = Vec::with_capacity(per_super.len() * B::RANKED);
        let mut run = vec![0u64; B::RANKED];
        for totals in &per_super {
            supers.extend_from_slice(&run);
            for (r, t) in run.iter_mut().zip(totals) {
                *r += t;
            }
        }
        Bwt { blocks, supers, len }
    }

    pub(crate) fn from_parts(blocks: Vec<B>, supers: Vec<u64>, len: usize) -> Option<Self> {
        let nblocks = len / B::POSITIONS + 1;
        let nsupers = nblocks.div_ceil(1usize << B::BLOCKS_PER_SUPER_LOG2.min(40));
        (blocks.len() == nblocks && supers.len() == nsupers * B::RANKED)
            .then_some(Bwt { blocks, supers, len })
    }

    pub(crate) fn parts(&self) -> (&[B], &[u64]) {
        (&self.blocks, &self.supers)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes held by the blocks and the superblock table.
    pub fn heap_bytes(&self) -> usize {
        self.blocks.len() * core::mem::size_of::<B>() + self.supers.len() * 8
    }

    /// Occurrences of `sym` in rows `0..i`, for `i <= len` and a ranked `sym`.
    #[inline(always)]
    pub fn rank(&self, sym: u8, i: usize) -> u64 {
        let b = i / B::POSITIONS;
        let block = &self.blocks[b];
        let sup = (b >> B::BLOCKS_PER_SUPER_LOG2.min(40)) * B::RANKED + sym as usize;
        self.supers[sup] + block.counter(sym) + block.count(sym, i % B::POSITIONS) as u64
    }

    /// `(rank(sym, lo), rank(sym, hi))`. When both rows fall in one block,
    /// which is the usual case once a search range has narrowed, the block is
    /// read once.
    #[inline(always)]
    pub fn rank2(&self, sym: u8, lo: usize, hi: usize) -> (u64, u64) {
        let (bl, bh) = (lo / B::POSITIONS, hi / B::POSITIONS);
        if bl != bh {
            return (self.rank(sym, lo), self.rank(sym, hi));
        }
        let block = &self.blocks[bl];
        let sup = (bl >> B::BLOCKS_PER_SUPER_LOG2.min(40)) * B::RANKED + sym as usize;
        let base = self.supers[sup] + block.counter(sym);
        (
            base + block.count(sym, lo % B::POSITIONS) as u64,
            base + block.count(sym, hi % B::POSITIONS) as u64,
        )
    }

    /// Symbol at row `i`.
    #[inline(always)]
    pub fn get(&self, i: usize) -> u8 {
        self.blocks[i / B::POSITIONS].get(i % B::POSITIONS)
    }

    /// The symbol at row `i` and its rank there: `(sym, rank(sym, i))`. This
    /// is one LF-step of a locate walk. The symbol must be a ranked one.
    #[inline(always)]
    pub fn step(&self, i: usize) -> (u8, u64) {
        // Which counter to read is known only once the symbol is decoded. In
        // a multi-line block that would start the counter line's miss after
        // the plane line's has finished, so request every line up front.
        if B::LINES > 1 {
            self.prefetch(i);
        }
        let sym = self.get(i);
        (sym, self.rank(sym, i))
    }

    /// Ask the CPU to load the block holding row `i`.
    #[inline(always)]
    pub fn prefetch(&self, i: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let p = self.blocks.as_ptr().wrapping_add(i / B::POSITIONS) as *const i8;
            for line in 0..B::LINES {
                // SAFETY: prefetch has no architectural effect on any address.
                unsafe { _mm_prefetch(p.wrapping_add(64 * line), _MM_HINT_T0) };
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = i;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{AaBlock, NtBlock};

    fn check<B: Block>(len: usize) {
        let sym_at = |i: usize| {
            let h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            (h % (B::RANKED as u64 + 1)) as u8
        };
        let bwt = Bwt::<B>::build(len, |start, out| {
            for (k, o) in out.iter_mut().enumerate() {
                *o = sym_at(start + k);
            }
        });
        let mut counts = vec![0u64; B::RANKED + 1];
        for i in 0..=len {
            if i % 7 == 0 || i + 300 > len {
                for sym in 0..B::RANKED {
                    assert_eq!(bwt.rank(sym as u8, i), counts[sym], "sym {sym} row {i}");
                }
            }
            if i < len {
                assert_eq!(bwt.get(i), sym_at(i));
                counts[sym_at(i) as usize] += 1;
            }
        }
    }

    #[test]
    fn nt_rank_matches_naive() {
        for len in [0, 1, 127, 128, 129, 5000, 128 * 300] {
            check::<NtBlock>(len);
        }
    }

    #[test]
    fn aa_rank_matches_naive() {
        for len in [0, 1, 191, 192, 193, 5000, 192 * 300] {
            check::<AaBlock>(len);
        }
    }
}
