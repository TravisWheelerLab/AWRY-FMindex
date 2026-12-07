//! Index files.
//!
//! A file is a header of little-endian `u64` fields followed by the arrays,
//! each starting on a 64-byte boundary so that a later version can map the
//! file and use the arrays in place.

use crate::alphabet::Alphabet;
use crate::block::{as_bytes, as_bytes_mut, Block, Pod};
use crate::build::Error;
use crate::bwt::{zeroed_blocks, Bwt};
use crate::index::{FmIndex, KmerTable, Ranges};
use crate::packed::PackedInts;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::marker::PhantomData;
use std::path::Path;

#[cfg(target_endian = "big")]
compile_error!("index files are little-endian and are read without conversion");

const MAGIC: u64 = u64::from_le_bytes(*b"AWRYFMI\n");
const VERSION: u64 = 1;
const HEADER_FIELDS: usize = 16;

struct Writer<W: Write> {
    inner: W,
    at: usize,
}

impl<W: Write> Writer<W> {
    fn array<T: Pod>(&mut self, v: &[T]) -> std::io::Result<()> {
        let pad = self.at.next_multiple_of(64) - self.at;
        self.inner.write_all(&[0u8; 64][..pad])?;
        self.inner.write_all(as_bytes(v))?;
        self.at += pad + std::mem::size_of_val(v);
        Ok(())
    }
}

struct Reader<R: Read> {
    inner: R,
    at: usize,
    /// Bytes of the file not yet read; no array may claim more.
    left: u64,
}

impl<R: Read> Reader<R> {
    fn array_into<T: Pod>(&mut self, v: &mut [T]) -> Result<(), Error> {
        let pad = self.at.next_multiple_of(64) - self.at;
        self.inner.read_exact(&mut [0u8; 64][..pad])?;
        self.inner.read_exact(as_bytes_mut(v))?;
        self.at += pad + std::mem::size_of_val(v);
        Ok(())
    }

    fn claim<T>(&mut self, len: u64) -> Result<usize, Error> {
        let bytes = len.checked_mul(std::mem::size_of::<T>() as u64).filter(|&b| b <= self.left);
        self.left -= bytes.ok_or(Error::Format("an array is longer than the file"))?;
        Ok(len as usize)
    }

    fn array<T: Pod + Default>(&mut self, len: u64) -> Result<Vec<T>, Error> {
        let mut v = vec![T::default(); self.claim::<T>(len)?];
        self.array_into(&mut v)?;
        Ok(v)
    }
}

impl<A: Alphabet> FmIndex<A> {
    /// Write the index to a file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let (blocks, supers) = self.bwt.parts();
        let (width, samples, words) = self.samples.parts();
        let names: Vec<u8> = self.seq_names.join("\n").into_bytes();
        let (k, wide, entries) = match &self.kmers {
            None => (0, 0, 0),
            Some(KmerTable { k, ranges: Ranges::Narrow(v) }) => (*k, 0, v.len()),
            Some(KmerTable { k, ranges: Ranges::Wide(v) }) => (*k, 1, v.len()),
        };
        let header: [u64; HEADER_FIELDS] = [
            MAGIC,
            VERSION,
            A::ID as u64,
            std::mem::size_of::<A::Block>() as u64,
            self.len() as u64,
            blocks.len() as u64,
            supers.len() as u64,
            self.rate as u64,
            width as u64,
            samples as u64,
            words.len() as u64,
            self.seq_names.len() as u64,
            names.len() as u64,
            k as u64,
            wide,
            entries as u64,
        ];
        let mut w = Writer { inner: BufWriter::with_capacity(1 << 20, File::create(path)?), at: 0 };
        w.array(&header)?;
        w.array(blocks)?;
        w.array(supers)?;
        w.array(&self.c)?;
        w.array(words)?;
        w.array(&self.boundary_rows)?;
        w.array(&self.boundary_pos)?;
        let starts: Vec<u64> = self.seq_starts.iter().map(|&s| s as u64).collect();
        w.array(&starts)?;
        // Names are bytes; pad them out to whole words.
        let mut padded = names;
        padded.resize(padded.len().next_multiple_of(8), 0);
        let name_words: Vec<u64> =
            padded.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        w.array(&name_words)?;
        match &self.kmers {
            None => {}
            Some(KmerTable { ranges: Ranges::Narrow(v), .. }) => w.array(v)?,
            Some(KmerTable { ranges: Ranges::Wide(v), .. }) => w.array(v)?,
        }
        w.inner.flush()?;
        Ok(())
    }

    /// Read an index written by [`FmIndex::save`] into memory.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let file = File::open(path)?;
        let left = file.metadata()?.len();
        let mut r = Reader { inner: BufReader::with_capacity(1 << 20, file), at: 0, left };
        let h: Vec<u64> = r.array(HEADER_FIELDS as u64).map_err(|_| Error::Format("too short"))?;
        if h[0] != MAGIC {
            return Err(Error::Format("not an index file"));
        }
        if h[1] != VERSION {
            return Err(Error::Format("unsupported format version"));
        }
        if h[2] != A::ID as u64 || h[3] != std::mem::size_of::<A::Block>() as u64 {
            return Err(Error::Format("built for a different alphabet"));
        }
        let bad = Error::Format("inconsistent header");
        let ranked = A::Block::RANKED;
        let (n, nseq, k) = (h[4] as usize, h[11], h[13] as usize);
        if n == 0 || nseq == 0 || h[7] == 0 || k > 32 {
            return Err(bad);
        }

        let mut blocks = zeroed_blocks::<A::Block>(r.claim::<A::Block>(h[5])?.max(1));
        if blocks.len() as u64 != h[5] {
            return Err(bad);
        }
        r.array_into(&mut blocks)?;
        let supers: Vec<u64> = r.array(h[6])?;
        let bwt = Bwt::from_parts(blocks, supers, n).ok_or(Error::Format("inconsistent header"))?;
        let c: Vec<u64> = r.array(ranked as u64 + 1)?;
        let words: Vec<u64> = r.array(h[10])?;
        let rate = h[7] as usize;
        let samples = PackedInts::from_parts(h[8] as u32, h[9] as usize, words)
            .filter(|_| h[9] as usize == n.div_ceil(rate))
            .ok_or(Error::Format("inconsistent header"))?;
        let boundary_rows: Vec<u64> = r.array(nseq)?;
        let boundary_pos: Vec<u64> = r.array(nseq)?;
        let starts: Vec<u64> = r.array(nseq)?;
        let name_words: Vec<u64> = r.array(h[12].div_ceil(8))?;
        let mut names: Vec<u8> = name_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        names.truncate(h[12] as usize);
        let seq_names: Vec<String> =
            String::from_utf8(names).map_err(|_| Error::Format("names are not UTF-8"))?.split('\n').map(String::from).collect();

        let sigma = (ranked - 1) as u64;
        let kmers = if k == 0 {
            None
        } else {
            if sigma.checked_pow(k as u32) != Some(h[15]) {
                return Err(bad);
            }
            let ranges = if h[14] == 0 { Ranges::Narrow(r.array(h[15])?) } else { Ranges::Wide(r.array(h[15])?) };
            Some(KmerTable { k, ranges })
        };

        // Values that queries use as positions must stay inside the arrays
        // they index, whatever the file holds.
        let in_text = |v: &[u64]| v.iter().all(|&x| x < n as u64);
        let ok = seq_names.len() as u64 == nseq
            && c.windows(2).all(|w| w[0] <= w[1])
            && c[ranked] == n as u64
            && in_text(&boundary_pos)
            && in_text(&starts)
            && starts[0] == 0
            && starts.windows(2).all(|w| w[0] < w[1])
            && boundary_rows.windows(2).all(|w| w[0] < w[1]);
        if !ok {
            return Err(bad);
        }
        Ok(FmIndex {
            bwt,
            c,
            samples,
            rate,
            boundary_rows,
            boundary_pos,
            seq_starts: starts.into_iter().map(|s| s as usize).collect(),
            seq_names,
            kmers,
            _alphabet: PhantomData,
        })
    }
}
