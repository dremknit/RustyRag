/*
 * compact u64 word level bitset supporting O(popcount) scanning via
 * trailing_zeros and brian kernighan, plus zero overhead and filtering
 * against js provided Uint32Array metadata masks
 */

#[derive(Clone, Default)]
pub struct Bitset {
    words: Vec<u64>,
    len: usize,
    ones: usize,
}

impl Bitset {
    pub fn new() -> Self {
        Self {
            words: Vec::new(),
            len: 0,
            ones: 0,
        }
    }

    pub fn from_parts(mut words: Vec<u64>, len: usize) -> Self {
        let needed = (len + 63) / 64;
        words.resize(needed, 0);
        let rem = len & 63;
        if rem != 0 && !words.is_empty() {
            let last = words.len() - 1;
            words[last] &= (1u64 << rem) - 1;
        }
        let ones: usize = words.iter().map(|w| w.count_ones() as usize).sum();
        Self { words, len, ones }
    }

    pub fn reserve(&mut self, additional: usize) {
        let total = self.len + additional;
        let needed = (total + 63) / 64;
        if needed > self.words.len() {
            self.words.reserve(needed - self.words.len());
        }
    }

    #[inline]
    pub fn push(&mut self, val: bool) -> usize {
        let idx = self.len;
        let w = idx >> 6;
        if w >= self.words.len() {
            self.words.push(0);
        }
        if val {
            self.words[w] |= 1u64 << (idx & 63);
            self.ones += 1;
        }
        self.len += 1;
        idx
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub fn set(&mut self, idx: usize, val: bool) -> bool {
        if idx >= self.len {
            return false;
        }
        let mask = 1u64 << (idx & 63);
        let word = &mut self.words[idx >> 6];
        let was = (*word & mask) != 0;
        if was == val {
            return false;
        }
        if val {
            *word |= mask;
            self.ones += 1;
        } else {
            *word &= !mask;
            self.ones -= 1;
        }
        true
    }

    pub fn reset_all_ones(&mut self, count: usize) {
        self.len = count;
        self.ones = count;
        let num_words = (count + 63) / 64;
        self.words.clear();
        self.words.resize(num_words, u64::MAX);
        let rem = count & 63;
        if rem != 0 && num_words > 0 {
            self.words[num_words - 1] = (1u64 << rem) - 1;
        }
        self.words.shrink_to_fit();
    }

    #[allow(dead_code)]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn count_ones(&self) -> usize {
        self.ones
    }

    #[inline]
    pub fn num_words(&self) -> usize {
        self.words.len()
    }

    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.words.len() * 8
    }

    /// returns the 64 bit active mask for word_idx, intersected with an optional js Uint32Array filter mask
    #[inline]
    pub fn active_word(&self, word_idx: usize, filter_u32: Option<&[u32]>) -> u64 {
        let base = self.words[word_idx];
        match filter_u32 {
            None => base,
            Some(f) => {
                let lo = f.get(word_idx * 2).copied().unwrap_or(0) as u64;
                let hi = f.get(word_idx * 2 + 1).copied().unwrap_or(0) as u64;
                base & (lo | (hi << 32))
            }
        }
    }

    #[inline]
    pub fn is_active(&self, slot: usize, filter_u32: Option<&[u32]>) -> bool {
        if !self.get(slot) {
            return false;
        }
        match filter_u32 {
            None => true,
            Some(f) => (f.get(slot >> 5).copied().unwrap_or(0) & (1u32 << (slot & 31))) != 0,
        }
    }
}

/// iterates every set bit in a 64 bit word using trailing_zeros() and brian kernighan
#[inline]
pub fn for_each_bit(mut mask: u64, base_slot: usize, mut f: impl FnMut(usize)) {
    while mask != 0 {
        let tz = mask.trailing_zeros() as usize;
        f(base_slot + tz);
        mask &= mask - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitset_scanning_and_filter_intersection() {
        let mut bs = Bitset::new();
        for i in 0..130 {
            bs.push(i % 2 == 0);
        }
        assert_eq!(bs.count_ones(), 65);
        assert!(bs.set(4, false));
        assert_eq!(bs.count_ones(), 64);

        // allow only slots 0..32 via filter word 0 = 0xFFFF_FFFF, rest 0
        let filter = [0x0000_00FFu32];
        let mut hits = Vec::new();
        for w in 0..bs.num_words() {
            let m = bs.active_word(w, Some(&filter));
            for_each_bit(m, w << 6, |slot| hits.push(slot));
        }
        assert_eq!(hits, vec![0, 2, 6]);
    }
}
