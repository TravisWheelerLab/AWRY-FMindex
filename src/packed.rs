//! Fixed-width integers packed end to end.

pub struct PackedInts {
    width: u32,
    len: usize,
    /// One spare word at the end, so a read may always touch two.
    words: Vec<u64>,
}

impl PackedInts {
    /// Pack `values`, each of which must be at most `max`.
    pub fn new(values: impl ExactSizeIterator<Item = u64>, max: u64) -> Self {
        let width = (64 - max.leading_zeros()).max(1);
        let len = values.len();
        let mut words = vec![0u64; (len * width as usize).div_ceil(64) + 1];
        for (i, v) in values.enumerate() {
            debug_assert!(v <= max);
            let bit = i * width as usize;
            let (w, s) = (bit / 64, bit % 64);
            words[w] |= v << s;
            if s + width as usize > 64 {
                words[w + 1] |= v >> (64 - s);
            }
        }
        PackedInts { width, len, words }
    }

    pub(crate) fn parts(&self) -> (u32, usize, &[u64]) {
        (self.width, self.len, &self.words)
    }

    pub(crate) fn from_parts(width: u32, len: usize, words: Vec<u64>) -> Option<Self> {
        let need = len.checked_mul(width as usize)?.div_ceil(64) + 1;
        ((1..=64).contains(&width) && words.len() == need).then_some(PackedInts { width, len, words })
    }

    pub fn heap_bytes(&self) -> usize {
        self.words.len() * 8
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> u64 {
        assert!(i < self.len);
        let bit = i * self.width as usize;
        let (w, s) = (bit / 64, bit % 64);
        let pair = self.words[w] as u128 | (self.words[w + 1] as u128) << 64;
        (pair >> s) as u64 & (!0u64 >> (64 - self.width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        for max in [1u64, 2, 1000, u32::MAX as u64, 1 << 40, u64::MAX] {
            let values: Vec<u64> = (0..500u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) % max.max(1)).chain([max]).collect();
            let packed = PackedInts::new(values.iter().copied(), max);
            for (i, &v) in values.iter().enumerate() {
                assert_eq!(packed.get(i), v);
            }
        }
    }
}
