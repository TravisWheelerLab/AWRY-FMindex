//! FM-index for nucleotide and protein sequence.
//!
//! The BWT is stored in cache-line-sized blocks of strided bit-planes, the
//! suffix array is built with `libsufr`, and batches of queries are searched
//! in an interleaved loop that prefetches each query's next block.

pub mod alphabet;
pub mod block;
pub mod bwt;
mod build;
mod index;
mod io;
mod packed;

pub use alphabet::{Alphabet, Nucleotide, Protein};
pub use block::{AaBlock, Block, NtBlock};
pub use build::{BuildOptions, Error};
pub use bwt::Bwt;
pub use index::{FmIndex, Hit};
