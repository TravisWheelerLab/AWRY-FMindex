#![doc = include_str!("../README.md")]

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
