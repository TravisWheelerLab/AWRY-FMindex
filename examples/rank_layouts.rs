//! Rank throughput of this crate's blocks against the AvxWindowFmIndex block
//! layout, on a random BWT large enough that every rank misses cache.
//!
//! The `Awfm*` blocks reproduce the C library's layout (256 positions, 32-byte
//! alignment, 8-byte counters, its letter codes). They are a Rust rendering of
//! that layout, not the C library itself.
//!
//! usage: rank_layouts [log2_len]   (default 31)

use awry_fmindex::block::Pod;
use awry_fmindex::{AaBlock, Block, Bwt, NtBlock};
use std::time::Instant;

fn word_mask(off: usize, word: usize) -> u64 {
    let lo = 64 * word;
    if off >= lo + 64 {
        !0
    } else if off <= lo {
        0
    } else {
        (1u64 << (off - lo)) - 1
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct AwfmNt {
    planes: [[u64; 4]; 3],
    counts: [u64; 8],
}

// AvxWindowFmIndex codes: A=110 C=101 G=011 T=001 N=010 $=100.
const AWFM_NT_CODE: [u64; 6] = [0b110, 0b101, 0b011, 0b001, 0b010, 0b100];
const AWFM_NT_SYM: [u8; 8] = [255, 3, 4, 2, 5, 1, 0, 255];

// SAFETY: arrays of u64 only; 96 + 64 bytes, no padding.
unsafe impl Pod for AwfmNt {}

impl Block for AwfmNt {
    const POSITIONS: usize = 256;
    const RANKED: usize = 5;
    const BLOCKS_PER_SUPER_LOG2: u32 = 40;
    const LINES: usize = 3;
    const ZERO: Self = AwfmNt { planes: [[0; 4]; 3], counts: [0; 8] };

    fn set(&mut self, off: usize, sym: u8) {
        let code = AWFM_NT_CODE[sym as usize];
        for j in 0..3 {
            self.planes[j][off >> 6] |= ((code >> j) & 1) << (off & 63);
        }
    }

    #[inline(always)]
    fn get(&self, off: usize) -> u8 {
        let (w, b) = (off >> 6, off & 63);
        let mut code = 0;
        for j in 0..3 {
            code |= ((self.planes[j][w] >> b) & 1) << j;
        }
        AWFM_NT_SYM[code as usize]
    }

    #[inline(always)]
    fn count(&self, sym: u8, off: usize) -> u32 {
        let [b0, b1, b2] = self.planes;
        let m: [u64; 4] = match sym {
            0 => core::array::from_fn(|w| b2[w] & b1[w]),
            1 => core::array::from_fn(|w| b2[w] & b0[w]),
            2 => core::array::from_fn(|w| b1[w] & b0[w]),
            3 => core::array::from_fn(|w| !b2[w] & !b1[w] & b0[w]),
            _ => core::array::from_fn(|w| !b2[w] & !b0[w] & b1[w]),
        };
        (0..4).map(|w| (m[w] & word_mask(off, w)).count_ones()).sum()
    }

    #[inline(always)]
    fn counter(&self, sym: u8) -> u64 {
        self.counts[sym as usize & 7]
    }

    fn set_counter(&mut self, sym: u8, value: u64) {
        self.counts[sym as usize] = value;
    }
}

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct AwfmAa {
    planes: [[u64; 4]; 5],
    counts: [u64; 24],
}

// AvxWindowFmIndex codes for ACDEFGHIKLMNPQRSTVWY, then Z (ambiguous).
const AWFM_AA_CODE: [u64; 21] = [
    0x0c, 0x17, 0x03, 0x06, 0x1e, 0x1a, 0x1b, 0x19, 0x15, 0x1c, 0x1d, 0x08, 0x09, 0x04, 0x13,
    0x0a, 0x05, 0x16, 0x01, 0x02, 0x1f,
];

// SAFETY: arrays of u64 only; 160 + 192 bytes, no padding.
unsafe impl Pod for AwfmAa {}

impl Block for AwfmAa {
    const POSITIONS: usize = 256;
    const RANKED: usize = 21;
    const BLOCKS_PER_SUPER_LOG2: u32 = 40;
    const LINES: usize = 6;
    const ZERO: Self = AwfmAa { planes: [[0; 4]; 5], counts: [0; 24] };

    fn set(&mut self, off: usize, sym: u8) {
        let code = AWFM_AA_CODE[sym as usize];
        for j in 0..5 {
            self.planes[j][off >> 6] |= ((code >> j) & 1) << (off & 63);
        }
    }

    #[inline(always)]
    fn get(&self, off: usize) -> u8 {
        let (w, b) = (off >> 6, off & 63);
        let mut code = 0;
        for j in 0..5 {
            code |= ((self.planes[j][w] >> b) & 1) << j;
        }
        AWFM_AA_CODE.iter().position(|&c| c == code).map_or(255, |s| s as u8)
    }

    // The C library tests 3 or 4 of the 5 planes per letter behind a switch.
    // This tests all 5 without a branch, which costs it nothing in cache
    // lines.
    #[inline(always)]
    fn count(&self, sym: u8, off: usize) -> u32 {
        let code = AWFM_AA_CODE[sym as usize % 21];
        let x: [u64; 5] = core::array::from_fn(|j| ((code >> j) & 1).wrapping_sub(1));
        let p = &self.planes;
        (0..4)
            .map(|w| {
                let m = (p[0][w] ^ x[0])
                    & (p[1][w] ^ x[1])
                    & (p[2][w] ^ x[2])
                    & (p[3][w] ^ x[3])
                    & (p[4][w] ^ x[4]);
                (m & word_mask(off, w)).count_ones()
            })
            .sum()
    }

    #[inline(always)]
    fn counter(&self, sym: u8) -> u64 {
        self.counts[sym as usize % 24]
    }

    fn set_counter(&mut self, sym: u8, value: u64) {
        self.counts[sym as usize] = value;
    }
}

fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn bench<B: Block>(name: &str, len: usize, sigma: u64) {
    let t = Instant::now();
    let bwt = Bwt::<B>::build(len, |start, out| {
        let mut s = start as u64 ^ 0x5eed;
        for o in out {
            *o = (splitmix(&mut s) % sigma) as u8;
        }
    });
    let build = t.elapsed().as_secs_f64();

    let mut c = vec![0u64; sigma as usize + 1];
    for sym in 0..sigma as usize {
        c[sym + 1] = c[sym] + bwt.rank(sym as u8, len);
    }
    assert_eq!(c[sigma as usize], len as u64);
    let lf = |sym: u8, r: usize| (c[sym as usize] + bwt.rank(sym, r)) as usize;

    const STEPS: usize = 4_000_000;
    let mut seed = 42u64;
    let mut sink = 0usize;

    // Locate's inner loop: one LF-walk, each step waiting on the last.
    let mut r = splitmix(&mut seed) as usize % len;
    let t = Instant::now();
    for _ in 0..STEPS {
        let (sym, rank) = bwt.step(r);
        r = (c[sym as usize] + rank) as usize;
    }
    let walk = t.elapsed().as_nanos() as f64 / STEPS as f64;
    sink ^= r;

    // A backward-search step on a wide range: two ranks in unrelated blocks
    // for a letter the branch predictor cannot guess.
    let (mut lo, mut hi) = (splitmix(&mut seed) as usize % len, splitmix(&mut seed) as usize % len);
    let t = Instant::now();
    for _ in 0..STEPS {
        let sym = (splitmix(&mut seed) % sigma) as u8;
        lo = lf(sym, lo);
        hi = lf(sym, hi);
    }
    let step = t.elapsed().as_nanos() as f64 / STEPS as f64;
    sink ^= lo ^ hi;

    // 16 LF-walks in round-robin, each prefetching its next block.
    let mut rows: [usize; 16] = core::array::from_fn(|_| splitmix(&mut seed) as usize % len);
    let t = Instant::now();
    for _ in 0..STEPS / 16 {
        for r in rows.iter_mut() {
            let (sym, rank) = bwt.step(*r);
            *r = (c[sym as usize] + rank) as usize;
            bwt.prefetch(*r);
        }
    }
    let batched = t.elapsed().as_nanos() as f64 / STEPS as f64;
    sink ^= rows.iter().fold(0, |a, b| a ^ b);

    println!(
        "{name:<22} {:>6.2} bits/sym {:>7.2} GB  build {build:>5.1}s | LF-walk {walk:>6.1} ns | \
         wide step {step:>6.1} ns | 16-way LF {batched:>6.1} ns/step   [{sink:x}]",
        bwt.heap_bytes() as f64 * 8.0 / len as f64,
        bwt.heap_bytes() as f64 / 1e9,
    );
}

fn main() {
    let log2: u32 = std::env::args().nth(1).map_or(31, |a| a.parse().expect("log2_len"));
    let len = 1usize << log2;
    println!("random BWT, 2^{log2} symbols, one thread per measurement");
    bench::<NtBlock>("nt  64B/128  (new)", len, 4);
    bench::<AwfmNt>("nt  160B/256 (AWFM)", len, 4);
    bench::<AaBlock>("aa  192B/192 (new)", len, 20);
    bench::<AwfmAa>("aa  352B/256 (AWFM)", len, 20);
}
