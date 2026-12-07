//! BWT blocks: strided bit-planes plus packed occurrence counters.
//!
//! Symbol `s` is stored as the code `s + 1`, bit `j` of the code in plane `j`.
//! Code 0 is padding and matches no symbol, so the unused tail of the last
//! block never counts. Symbols `0..RANKED` have counters. The one symbol after
//! them is the sequence boundary (delimiter or sentinel), which is stored but
//! never ranked.

/// Types that are plain integers all the way down: no padding, and every bit
/// pattern is a valid value. Such a slice can be read and written as bytes.
///
/// # Safety
/// The type must have no padding bytes and no invalid bit patterns.
pub unsafe trait Pod: Copy + Send + Sync + 'static {}

unsafe impl Pod for u64 {}
unsafe impl Pod for [u32; 2] {}
unsafe impl Pod for [u64; 2] {}
// 16 + 48 bytes and 64 + 120 + 8 bytes, each field a multiple of its
// alignment from the start: no padding.
unsafe impl Pod for NtBlock {}
unsafe impl Pod for AaBlock {}

pub(crate) fn as_bytes<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: `T` has no padding, so every byte is initialized.
    unsafe { core::slice::from_raw_parts(v.as_ptr() as *const u8, core::mem::size_of_val(v)) }
}

pub(crate) fn as_bytes_mut<T: Pod>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as above, and any bytes written are a valid `T`.
    unsafe { core::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, core::mem::size_of_val(v)) }
}

/// One block of the BWT.
pub trait Block: Pod {
    /// BWT positions per block.
    const POSITIONS: usize;
    /// Symbols `0..RANKED` have counters.
    const RANKED: usize;
    /// A superblock is `1 << BLOCKS_PER_SUPER_LOG2` blocks. Counters are
    /// relative to the start of the superblock.
    const BLOCKS_PER_SUPER_LOG2: u32;
    /// The boundary symbol: a sequence delimiter or the final sentinel.
    const BOUNDARY: u8 = Self::RANKED as u8;
    /// Cache lines to prefetch per block.
    const LINES: usize;
    /// The empty block. Its bytes must all be zero.
    const ZERO: Self;

    /// Store `sym` at `off`. The position must still hold padding.
    fn set(&mut self, off: usize, sym: u8);
    /// Symbol at `off`, or 255 for padding.
    fn get(&self, off: usize) -> u8;
    /// Occurrences of `sym` in positions `0..off`, for `off < POSITIONS`.
    fn count(&self, sym: u8, off: usize) -> u32;
    fn counter(&self, sym: u8) -> u64;
    /// Store a counter. The counter must still be zero.
    fn set_counter(&mut self, sym: u8, value: u64);
}

/// All-ones where bit `j` of `code` is clear, so `plane ^ flip(code, j)` has a
/// 1 wherever the plane agrees with the code.
#[inline(always)]
fn flip(code: u64, j: u32) -> u64 {
    ((code >> j) & 1).wrapping_sub(1)
}

/// Mask of the low `off - 64 * word` bits, clamped to a whole or empty word.
#[inline(always)]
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

/// Nucleotide block: 128 positions in one cache line, 4 bits per base.
///
/// Symbols: A=0 C=1 G=2 N=3 T=4, boundary=5. Five 25-bit counters share the
/// first 16 bytes; three 128-bit planes fill the rest.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct NtBlock {
    counters: [u64; 2],
    planes: [[u64; 2]; 3],
}

const NT_COUNTER_BITS: u32 = 25;

impl Block for NtBlock {
    const POSITIONS: usize = 128;
    const RANKED: usize = 5;
    const BLOCKS_PER_SUPER_LOG2: u32 = NT_COUNTER_BITS - 7;
    const LINES: usize = 1;
    const ZERO: Self = NtBlock { counters: [0; 2], planes: [[0; 2]; 3] };

    #[inline(always)]
    fn set(&mut self, off: usize, sym: u8) {
        let code = sym as u64 + 1;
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
        (code as u8).wrapping_sub(1)
    }

    #[inline(always)]
    fn count(&self, sym: u8, off: usize) -> u32 {
        let code = sym as u64 + 1;
        let (x0, x1, x2) = (flip(code, 0), flip(code, 1), flip(code, 2));
        let p = &self.planes;
        let w0 = (p[0][0] ^ x0) & (p[1][0] ^ x1) & (p[2][0] ^ x2);
        let w1 = (p[0][1] ^ x0) & (p[1][1] ^ x1) & (p[2][1] ^ x2);
        let mask = (1u128 << off) - 1;
        (w0 & mask as u64).count_ones() + (w1 & (mask >> 64) as u64).count_ones()
    }

    #[inline(always)]
    fn counter(&self, sym: u8) -> u64 {
        let all = self.counters[0] as u128 | (self.counters[1] as u128) << 64;
        (all >> (NT_COUNTER_BITS * sym as u32)) as u64 & ((1 << NT_COUNTER_BITS) - 1)
    }

    fn set_counter(&mut self, sym: u8, value: u64) {
        debug_assert!(value < 1 << NT_COUNTER_BITS);
        let v = (value as u128) << (NT_COUNTER_BITS * sym as u32);
        self.counters[0] |= v as u64;
        self.counters[1] |= (v >> 64) as u64;
    }
}

/// Amino-acid block: 192 positions in three cache lines, 8 bits per residue.
///
/// Symbols: the letters of `ACDEFGHIKLMNPQRSTVWXY` in that order are 0..=20
/// (X, the ambiguity letter, is 19), boundary=21. Twenty-one 24-bit counters fill the first line; five
/// 192-bit planes follow.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct AaBlock {
    counters: [u8; 64],
    planes: [[u64; 3]; 5],
    _pad: u64,
}

impl Block for AaBlock {
    const POSITIONS: usize = 192;
    const RANKED: usize = 21;
    const BLOCKS_PER_SUPER_LOG2: u32 = 16;
    const LINES: usize = 3;
    const ZERO: Self = AaBlock { counters: [0; 64], planes: [[0; 3]; 5], _pad: 0 };

    #[inline(always)]
    fn set(&mut self, off: usize, sym: u8) {
        let code = sym as u64 + 1;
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
        (code as u8).wrapping_sub(1)
    }

    #[inline(always)]
    fn count(&self, sym: u8, off: usize) -> u32 {
        let code = sym as u64 + 1;
        let x: [u64; 5] = core::array::from_fn(|j| flip(code, j as u32));
        let p = &self.planes;
        let mut n = 0;
        for w in 0..3 {
            let m = (p[0][w] ^ x[0])
                & (p[1][w] ^ x[1])
                & (p[2][w] ^ x[2])
                & (p[3][w] ^ x[3])
                & (p[4][w] ^ x[4]);
            n += (m & word_mask(off, w)).count_ones();
        }
        n
    }

    #[inline(always)]
    fn counter(&self, sym: u8) -> u64 {
        let o = 3 * (sym as usize & 31).min(20);
        let b: [u8; 4] = self.counters[o..o + 4].try_into().unwrap();
        (u32::from_le_bytes(b) & 0x00ff_ffff) as u64
    }

    fn set_counter(&mut self, sym: u8, value: u64) {
        debug_assert!(value < 1 << 24);
        let o = 3 * sym as usize;
        self.counters[o..o + 3].copy_from_slice(&(value as u32).to_le_bytes()[..3]);
    }
}

const _: () = assert!(core::mem::size_of::<NtBlock>() == 64);
const _: () = assert!(core::mem::size_of::<AaBlock>() == 192);
