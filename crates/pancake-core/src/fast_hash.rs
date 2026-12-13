//! Hash maps keyed by mesh indices. The keys come from our own index arithmetic, so the
//! collision resistance of the standard SipHash buys nothing here and costs a large share of
//! segmentation time. A fixed multiplicative hash also keeps iteration order the same on every
//! run and target.

use std::hash::{BuildHasherDefault, Hasher};

const MIX: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Default, Clone, Copy)]
pub struct IndexHasher {
    state: u64,
}

impl IndexHasher {
    fn mix(&mut self, word: u64) {
        self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(MIX);
    }
}

impl Hasher for IndexHasher {
    fn finish(&self) -> u64 {
        // The multiply leaves the low bits of the state empty for keys that share trailing
        // zeros (group labels like `id << 16`), and the table picks its bucket from the low
        // bits. Rotating brings the well-mixed high bits down.
        self.state.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.mix(u64::from(byte));
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.mix(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.mix(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.mix(value as u64);
    }
}

pub type IndexBuildHasher = BuildHasherDefault<IndexHasher>;
pub type HashMap<Key, Value> = std::collections::HashMap<Key, Value, IndexBuildHasher>;
pub type HashSet<Key> = std::collections::HashSet<Key, IndexBuildHasher>;
