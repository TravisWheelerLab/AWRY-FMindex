//! Mapping between sequence bytes and BWT symbols.

use crate::block::{AaBlock, Block, NtBlock};

/// Returned by [`Alphabet::encode`] for a byte that is not sequence.
pub const INVALID: u8 = 255;

pub trait Alphabet: Copy + Send + Sync + 'static {
    type Block: Block;
    /// Identifies the alphabet in an index file.
    const ID: u32;
    /// The letter of each ranked symbol, in ASCII order. Symbols are ordered
    /// the way the suffix array orders their letters.
    const LETTERS: &'static [u8];
    /// The symbol that stands for every ambiguous letter.
    const AMBIGUOUS: u8;
    /// K-mer table length for a text large enough to justify it.
    const DEFAULT_KMER_LEN: u32;
    const ENCODE: [u8; 256];

    /// The symbol for a sequence byte, in either case, or [`INVALID`].
    #[inline(always)]
    fn encode(byte: u8) -> u8 {
        Self::ENCODE[byte as usize]
    }
}

const fn table(letters: &[u8], ambiguous: u8, aliases: &[(u8, u8)], extra_ambiguous: &[u8]) -> [u8; 256] {
    let mut t = [INVALID; 256];
    let mut b = b'A';
    while b <= b'Z' {
        t[b as usize] = ambiguous;
        b += 1;
    }
    let mut i = 0;
    while i < letters.len() {
        t[letters[i] as usize] = i as u8;
        i += 1;
    }
    let mut i = 0;
    while i < aliases.len() {
        t[aliases[i].0 as usize] = t[aliases[i].1 as usize];
        i += 1;
    }
    let mut b = b'A';
    while b <= b'Z' {
        t[b.to_ascii_lowercase() as usize] = t[b as usize];
        b += 1;
    }
    let mut i = 0;
    while i < extra_ambiguous.len() {
        t[extra_ambiguous[i] as usize] = ambiguous;
        i += 1;
    }
    t
}

/// DNA or RNA. `U` reads as `T`; every other letter reads as `N`.
#[derive(Clone, Copy, Debug)]
pub struct Nucleotide;

impl Alphabet for Nucleotide {
    type Block = NtBlock;
    const ID: u32 = 1;
    const LETTERS: &'static [u8] = b"ACGNT";
    const AMBIGUOUS: u8 = 3;
    const DEFAULT_KMER_LEN: u32 = 12;
    const ENCODE: [u8; 256] = table(Self::LETTERS, Self::AMBIGUOUS, &[(b'U', b'T')], &[]);
}

/// Protein. Every letter outside the 20 standard residues, and `*`, reads as
/// `X`.
#[derive(Clone, Copy, Debug)]
pub struct Protein;

impl Alphabet for Protein {
    type Block = AaBlock;
    const ID: u32 = 2;
    const LETTERS: &'static [u8] = b"ACDEFGHIKLMNPQRSTVWXY";
    const AMBIGUOUS: u8 = 19;
    const DEFAULT_KMER_LEN: u32 = 5;
    const ENCODE: [u8; 256] = table(Self::LETTERS, Self::AMBIGUOUS, &[], b"*");
}

const _: () = assert!(Nucleotide::LETTERS.len() == NtBlock::RANKED);
const _: () = assert!(Protein::LETTERS.len() == AaBlock::RANKED);
