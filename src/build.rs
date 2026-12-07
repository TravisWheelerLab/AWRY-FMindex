//! Index construction: sanitize the sequences, sort suffixes with `libsufr`,
//! and stream the suffix array back from its file to fill the BWT.

use crate::alphabet::{Alphabet, INVALID};
use crate::block::Block;
use crate::bwt::Bwt;
use crate::index::FmIndex;
use crate::packed::PackedInts;
use libsufr::{SuffixArray, SuffixArrayBuilder};
use rayon::prelude::*;
use std::fmt;
use std::io::{self, BufRead};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The bytes `libsufr` sorts below every letter: `$` ends the text and `%`
/// separates sequences.
const SENTINEL: u8 = b'$';
const DELIMITER: u8 = b'%';

#[derive(Clone, Debug)]
pub struct BuildOptions {
    /// Keep the suffix array value of one BWT row in this many. Locate walks
    /// about this many steps per hit; the samples take about `32 / rate` to
    /// `64 / rate` bits per symbol.
    pub sa_sample_rate: usize,
    /// K-mer table length. `None` picks one from the text length; `Some(0)`
    /// builds no table.
    pub kmer_len: Option<u32>,
    /// Where the suffix array file is written while building. It takes 4
    /// bytes per symbol, or 8 for texts of 4 Gb and more. Defaults to the
    /// system temporary directory.
    pub temp_dir: Option<PathBuf>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions { sa_sample_rate: 8, kmer_len: None, temp_dir: None }
    }
}

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    /// The input holds no sequence.
    NoSequences,
    /// A record has a name and no sequence.
    EmptySequence { record: String },
    /// A byte that is neither a letter nor, for protein, `*`.
    InvalidByte { byte: u8, record: String },
    /// Sequence data before the first `>` line.
    MissingHeader,
    /// `libsufr` failed to build or read the suffix array.
    SuffixArray(String),
    /// The file is not an index of this alphabet and format version, or it
    /// is damaged.
    Format(&'static str),
    /// An option is out of range.
    Option(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::NoSequences => write!(f, "the input holds no sequence"),
            Error::EmptySequence { record } => write!(f, "record '{record}' has no sequence"),
            Error::InvalidByte { byte, record } => {
                write!(f, "byte 0x{byte:02x} in record '{record}' is not sequence")
            }
            Error::MissingHeader => write!(f, "sequence data before the first '>' line"),
            Error::SuffixArray(e) => write!(f, "suffix array: {e}"),
            Error::Format(e) => write!(f, "index file: {e}"),
            Error::Option(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

impl<A: Alphabet> FmIndex<A> {
    /// Index every record of an uncompressed FASTA file.
    pub fn from_fasta(path: impl AsRef<Path>, options: &BuildOptions) -> Result<Self, Error> {
        let reader = io::BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
        let mut records: Vec<(String, Vec<u8>)> = Vec::new();
        for line in reader.split(b'\n') {
            let line = line?;
            let line = line.trim_ascii();
            if let Some(header) = line.strip_prefix(b">") {
                records.push((String::from_utf8_lossy(header).trim().to_string(), Vec::new()));
            } else if !line.is_empty() {
                let (_, seq) = records.last_mut().ok_or(Error::MissingHeader)?;
                seq.extend(line.iter().filter(|b| !b.is_ascii_whitespace()));
            }
        }
        Self::from_records(records, options)
    }

    /// Index named sequences.
    pub fn from_records<N, S>(
        records: impl IntoIterator<Item = (N, S)>,
        options: &BuildOptions,
    ) -> Result<Self, Error>
    where
        N: Into<String>,
        S: AsRef<[u8]>,
    {
        let boundary = A::Block::BOUNDARY;
        let mut syms: Vec<u8> = Vec::new();
        let mut starts: Vec<usize> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        for (name, seq) in records {
            let (name, seq) = (name.into(), seq.as_ref());
            if seq.is_empty() {
                return Err(Error::EmptySequence { record: name });
            }
            if !syms.is_empty() {
                syms.push(boundary);
            }
            starts.push(syms.len());
            for &byte in seq {
                let sym = A::encode(byte);
                if sym == INVALID {
                    return Err(Error::InvalidByte { byte, record: name });
                }
                syms.push(sym);
            }
            names.push(name);
        }
        if names.is_empty() {
            return Err(Error::NoSequences);
        }
        syms.push(boundary);
        Self::from_symbols(syms, starts, names, options)
    }

    /// `syms` is the whole text: the sequences as symbols, a boundary symbol
    /// between each two, and one more at the end.
    fn from_symbols(
        syms: Vec<u8>,
        starts: Vec<usize>,
        names: Vec<String>,
        options: &BuildOptions,
    ) -> Result<Self, Error> {
        let rate = options.sa_sample_rate;
        if rate == 0 {
            return Err(Error::Option("sa_sample_rate must be at least 1"));
        }
        let n = syms.len();
        let boundary = A::Block::BOUNDARY;

        // The text as libsufr wants it. Every byte is already upper case and
        // in libsufr's default alphabet, so libsufr stores it unchanged and
        // sorts every suffix in full.
        let mut text: Vec<u8> = syms
            .par_iter()
            .map(|&s| if s == boundary { DELIMITER } else { A::LETTERS[s as usize] })
            .collect();
        text[n - 1] = SENTINEL;

        let temp_root = options.temp_dir.clone().unwrap_or_else(std::env::temp_dir);
        let temp = tempfile::Builder::new().prefix("awry-fmindex-").tempdir_in(temp_root)?;
        let sa_path = temp.path().join("text.sufr");
        let sequences = starts.iter().copied().zip(names.iter().cloned()).collect();
        SuffixArrayBuilder::from_data(text, sequences)
            .build_to_file(&sa_path)
            .map_err(|e| Error::SuffixArray(e.to_string()))?;
        let sa = SuffixArray::open(&sa_path).map_err(|e| Error::SuffixArray(e.to_string()))?;
        let header = sa.header();
        if header.text_len != n || header.num_suffixes != n {
            return Err(Error::SuffixArray(format!(
                "expected {n} suffixes of a {n}-byte text, found {} of {}",
                header.num_suffixes, header.text_len
            )));
        }

        // One pass over the suffix array, in parallel chunks of rows: BWT
        // symbols go to the blocks, every `rate`-th value to the samples, and
        // the rows that precede a sequence start to the boundary list.
        struct Gathered {
            samples: Vec<(usize, Vec<u64>)>,
            boundaries: Vec<(u64, u64)>,
            error: Option<String>,
        }
        let gathered =
            Mutex::new(Gathered { samples: Vec::new(), boundaries: Vec::new(), error: None });
        let bwt = Bwt::<A::Block>::build(n, |start, out| {
            let values = match sa.suffixes(start..start + out.len()) {
                Ok(values) => values,
                Err(e) => {
                    gathered.lock().unwrap().error.get_or_insert(e.to_string());
                    return;
                }
            };
            let mut samples = Vec::with_capacity(out.len() / rate + 1);
            let mut boundaries = Vec::new();
            for (k, &pos) in values.iter().enumerate() {
                let row = start + k;
                let sym = syms[if pos == 0 { n - 1 } else { pos - 1 }];
                out[k] = sym;
                if row % rate == 0 {
                    samples.push(pos as u64);
                }
                if sym == boundary {
                    boundaries.push((row as u64, pos as u64));
                }
            }
            let mut g = gathered.lock().unwrap();
            g.samples.push((start, samples));
            g.boundaries.extend(boundaries);
        });
        drop(sa);
        drop(temp);
        drop(syms);

        let mut gathered = gathered.into_inner().unwrap();
        if let Some(e) = gathered.error {
            return Err(Error::SuffixArray(e));
        }
        gathered.samples.sort_unstable_by_key(|&(start, _)| start);
        let samples = PackedInts::new(
            SampleIter { chunks: gathered.samples.into_iter(), current: Vec::new().into_iter(), left: n.div_ceil(rate) },
            n as u64 - 1,
        );
        gathered.boundaries.sort_unstable();
        debug_assert_eq!(gathered.boundaries.len(), names.len());

        Ok(FmIndex::assemble(bwt, samples, rate, gathered.boundaries, starts, names, options.kmer_len))
    }
}

/// The sampled values of all chunks, in row order.
struct SampleIter {
    chunks: std::vec::IntoIter<(usize, Vec<u64>)>,
    current: std::vec::IntoIter<u64>,
    left: usize,
}

impl Iterator for SampleIter {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        loop {
            if let Some(v) = self.current.next() {
                self.left -= 1;
                return Some(v);
            }
            self.current = self.chunks.next()?.1.into_iter();
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for SampleIter {}
