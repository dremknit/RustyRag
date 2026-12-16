use std::collections::BinaryHeap;
use std::f32::consts::PI;

use crate::bitset::{for_each_bit, Bitset};
use crate::distance::{dot_i8, hamming_distance, pq4_fastscan_block16};
use crate::fwht::OrthogonalRotator;
use crate::ivf::IvfCsrIndex;
use crate::pq4::{Pq4BlockArena, Pq4Codebook, Pq4QueryLut, PQ4_K};
use crate::quantise::{
    bq_stride, dequantise_sq8_into, normalize_into, quantise_bq_into, quantise_sq8_into,
    reconstruct_bq_into, sq8_stride,
};

const MAGIC: &[u8; 4] = b"RRAG";
const VERSION: u32 = 2;
const HEADER_SIZE: usize = 32;

const DEFAULT_FWHT_SEED: u64 = 0x517C_C1B7_2722_0A95;
const DEFAULT_PQ4_SUBDIM: usize = 4;
const PQ4_TRAIN_SAMPLES: usize = 2048;
const PQ4_TRAIN_ITERS: usize = 10;
/// upper bound on vector dimensionality; guards allocations sized from untrusted
/// input (snapshot headers, js constructor args) against capacity overflow aborts
const MAX_DIMS: usize = 65_536;

const FLAG_MEAN: u32 = 1 << 2;
const FLAG_FWHT: u32 = 1 << 3;
const FLAG_PQ4_TRAINED: u32 = 1 << 4;
const FLAG_IVF: u32 = 1 << 5;

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum QuantMode {
    Bq = 0,
    Pq4 = 1,
    BqSq8 = 2,
    Pq4Sq8 = 3,
}

impl QuantMode {
    pub fn from_u8(v: u8) -> Result<Self, &'static str> {
        match v {
            0 => Ok(Self::Bq),
            1 => Ok(Self::Pq4),
            2 => Ok(Self::BqSq8),
            3 => Ok(Self::Pq4Sq8),
            _ => Err("invalid quant mode (expected 0=BQ, 1=PQ4, 2=BQ+SQ8, 3=PQ4+SQ8)"),
        }
    }

    #[inline]
    pub fn uses_bq(self) -> bool {
        matches!(self, Self::Bq | Self::BqSq8)
    }

    #[inline]
    pub fn uses_pq4(self) -> bool {
        matches!(self, Self::Pq4 | Self::Pq4Sq8)
    }

    #[inline]
    pub fn uses_sq8(self) -> bool {
        matches!(self, Self::BqSq8 | Self::Pq4Sq8)
    }
}

pub struct IndexCore {
    dims: usize,
    mode: QuantMode,
    bq_len: usize,
    sq8_len: usize,
    pq4_subdim: usize,
    rotator: Option<OrthogonalRotator>,
    mean: Option<Vec<f32>>,
    ids: Vec<u32>,
    alive: Bitset,
    bq_data: Vec<u8>,
    pq4_codebook: Option<Pq4Codebook>,
    pq4_arena: Pq4BlockArena, // active when ivf is None
    pq4_tail: Pq4BlockArena,  // unindexed slots appended after build_ivf()
    sq8_scales: Vec<f32>,
    sq8_data: Vec<i8>,
    ivf: Option<IvfCsrIndex>,
}

impl IndexCore {
    pub fn new(
        dims: usize,
        mode: QuantMode,
        use_fwht: bool,
        pq4_subdim: usize,
    ) -> Result<Self, &'static str> {
        if dims == 0 || dims > MAX_DIMS {
            return Err("dims must be in 1..=65536");
        }
        let sd = if pq4_subdim == 0 {
            DEFAULT_PQ4_SUBDIM
        } else {
            pq4_subdim
        };
        let rotator = if use_fwht {
            Some(OrthogonalRotator::new(dims, DEFAULT_FWHT_SEED))
        } else {
            None
        };

        Ok(Self {
            dims,
            mode,
            bq_len: bq_stride(dims),
            sq8_len: sq8_stride(dims),
            pq4_subdim: sd,
            rotator,
            mean: None,
            ids: Vec::new(),
            alive: Bitset::new(),
            bq_data: Vec::new(),
            pq4_codebook: None,
            pq4_arena: Pq4BlockArena::default(),
            pq4_tail: Pq4BlockArena::default(),
            sq8_scales: Vec::new(),
            sq8_data: Vec::new(),
            ivf: None,
        })
    }

    /// fast allocation free preprocess using two caller scratch buffers
    #[inline]
    fn preprocess_fast(
        &self,
        raw: &[f32],
        norm_buf: &mut [f32],
        scratch: &mut [f32],
        out: &mut [f32],
    ) {
        if let Some(ref rot) = self.rotator {
            normalize_into(raw, norm_buf);
            rot.rotate_into(norm_buf, scratch, out);
        } else {
            normalize_into(raw, out);
        }
    }

    pub fn set_mean(&mut self, mean: &[f32]) -> Result<(), &'static str> {
        if !self.ids.is_empty() {
            return Err("set_mean must be called on an empty index");
        }
        if mean.len() != self.dims {
            return Err("mean length does not match index dims");
        }
        self.mean = Some(mean.to_vec());
        Ok(())
    }

    /// fits the per dimension mean in normalized (and fwht rotated, if enabled) space
    pub fn fit_mean(&mut self, vectors: &[f32]) -> Result<(), &'static str> {
        if !self.ids.is_empty() {
            return Err("fit_mean must be called on an empty index");
        }
        if vectors.is_empty() || vectors.len() % self.dims != 0 {
            return Err("vectors length must be a positive multiple of dims");
        }
        let count = vectors.len() / self.dims;
        let mut sum = vec![0.0f64; self.dims];
        let mut norm_buf = vec![0.0f32; self.dims];
        let mut scratch = vec![0.0f32; self.dims];
        let mut proc_buf = vec![0.0f32; self.dims];

        for i in 0..count {
            let v = &vectors[i * self.dims..(i + 1) * self.dims];
            self.preprocess_fast(v, &mut norm_buf, &mut scratch, &mut proc_buf);
            for d in 0..self.dims {
                sum[d] += proc_buf[d] as f64;
            }
        }
        let inv = 1.0 / (count as f64);
        self.mean = Some(sum.into_iter().map(|s| (s * inv) as f32).collect());
        Ok(())
    }

    /**
     * trains the pq4 k=16 codebooks on a sample of raw vectors
     * required before inserting vectors in pq4/pq4+sq8 modes, otherwise it is auto called
     * on the first add_batch
     */
    pub fn train_pq4(&mut self, sample_vectors: &[f32], subdim: usize) -> Result<(), &'static str> {
        if !self.mode.uses_pq4() {
            return Err("train_pq4 is only valid for PQ4 or PQ4+SQ8 modes");
        }
        if !self.ids.is_empty() {
            return Err("train_pq4 must be called on an empty index");
        }
        if sample_vectors.is_empty() || sample_vectors.len() % self.dims != 0 {
            return Err("sample_vectors length must be a positive multiple of dims");
        }
        let sd = if subdim == 0 { self.pq4_subdim } else { subdim };
        self.pq4_subdim = sd;

        // preprocess only the rows training will sample (<= 2048), not the whole batch;
        // peak memory is O(2048 * dims) instead of O(batch * dims), same codebook
        let count = sample_vectors.len() / self.dims;
        let rows = Pq4Codebook::sample_indices(count, PQ4_TRAIN_SAMPLES);
        let mut rotated = vec![0.0f32; rows.len() * self.dims];
        let mut norm_buf = vec![0.0f32; self.dims];
        let mut scratch = vec![0.0f32; self.dims];

        for (dst_row, &i) in rows.iter().enumerate() {
            let src = &sample_vectors[i * self.dims..(i + 1) * self.dims];
            let dst = &mut rotated[dst_row * self.dims..(dst_row + 1) * self.dims];
            self.preprocess_fast(src, &mut norm_buf, &mut scratch, dst);
        }

        let cb = Pq4Codebook::train(
            &rotated,
            self.dims,
            sd,
            PQ4_TRAIN_SAMPLES,
            PQ4_TRAIN_ITERS,
            DEFAULT_FWHT_SEED,
        )?;
        self.pq4_arena = Pq4BlockArena::new(cb.pair_count);
        self.pq4_tail = Pq4BlockArena::new(cb.pair_count);
        self.pq4_codebook = Some(cb);
        Ok(())
    }

    pub fn reserve(&mut self, additional: usize) {
        self.ids.reserve(additional);
        self.alive.reserve(additional);
        if self.mode.uses_bq() {
            self.bq_data.reserve(additional * self.bq_len);
        }
        if self.mode.uses_pq4() && self.pq4_codebook.is_some() {
            if self.ivf.is_some() {
                self.pq4_tail.reserve(additional);
            } else {
                self.pq4_arena.reserve(additional);
            }
        }
        if self.mode.uses_sq8() {
            self.sq8_scales.reserve(additional);
            self.sq8_data.reserve(additional * self.sq8_len);
        }
    }

    pub fn len(&self) -> usize {
        self.alive.count_ones()
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    pub fn mode(&self) -> u8 {
        self.mode as u8
    }

    pub fn has_fwht(&self) -> bool {
        self.rotator.is_some()
    }

    pub fn has_mean(&self) -> bool {
        self.mean.is_some()
    }

    pub fn has_ivf(&self) -> bool {
        self.ivf.is_some()
    }

    pub fn ivf_clusters(&self) -> usize {
        self.ivf.as_ref().map_or(0, |ivf| ivf.num_clusters)
    }

    pub fn memory_bytes(&self) -> usize {
        self.mean.as_ref().map_or(0, |m| m.len() * 4)
            + self.ids.len() * 4
            + self.alive.memory_bytes()
            + self.bq_data.len()
            + self.pq4_codebook.as_ref().map_or(0, |cb| cb.memory_bytes())
            + self.pq4_arena.memory_bytes()
            + self.pq4_tail.memory_bytes()
            + self.sq8_scales.len() * 4
            + self.sq8_data.len()
            + self.ivf.as_ref().map_or(0, |ivf| ivf.memory_bytes())
    }

    pub fn add(&mut self, id: u32, vector: &[f32]) -> Result<(), &'static str> {
        if vector.len() != self.dims {
            return Err("vector length does not match index dims");
        }
        if self.mode.uses_pq4() && self.pq4_codebook.is_none() {
            return Err("PQ4 codebook not trained: call train_pq4() or add_batch() first");
        }

        let mut proc_buf = vec![0.0f32; self.dims];
        if self.rotator.is_some() {
            let mut norm_buf = vec![0.0f32; self.dims];
            let mut scratch = vec![0.0f32; self.dims];
            self.preprocess_fast(vector, &mut norm_buf, &mut scratch, &mut proc_buf);
        } else {
            normalize_into(vector, &mut proc_buf);
        }

        let mut pq_tmp = vec![0u8; self.pq4_codebook.as_ref().map_or(0, |c| c.pair_count)];
        self.push_preprocessed(id, &proc_buf, &mut pq_tmp);
        Ok(())
    }

    /// bulk insert from flat contiguous arrays; in pq4 modes, automatically trains
    /// codebooks on the first batch if train_pq4() was not called beforehand
    pub fn add_batch(&mut self, ids: &[u32], vectors: &[f32]) -> Result<(), &'static str> {
        if ids.len().checked_mul(self.dims) != Some(vectors.len()) {
            return Err("vectors length must equal ids.len() * dims");
        }
        if ids.is_empty() {
            return Ok(());
        }

        if self.mode.uses_pq4() && self.pq4_codebook.is_none() {
            self.train_pq4(vectors, self.pq4_subdim)?;
        }

        self.reserve(ids.len());
        let mut norm_buf = vec![0.0f32; self.dims];
        let mut scratch = vec![0.0f32; self.dims];
        let mut proc_buf = vec![0.0f32; self.dims];
        let mut pq_tmp = vec![0u8; self.pq4_codebook.as_ref().map_or(0, |c| c.pair_count)];

        for (i, &id) in ids.iter().enumerate() {
            let v = &vectors[i * self.dims..(i + 1) * self.dims];
            self.preprocess_fast(v, &mut norm_buf, &mut scratch, &mut proc_buf);
            self.push_preprocessed(id, &proc_buf, &mut pq_tmp);
        }
        Ok(())
    }

    fn push_preprocessed(&mut self, id: u32, proc_vec: &[f32], pq_tmp: &mut [u8]) {
        self.ids.push(id);
        self.alive.push(true);

        if self.mode.uses_bq() {
            let start = self.bq_data.len();
            self.bq_data.resize(start + self.bq_len, 0);
            quantise_bq_into(
                proc_vec,
                self.mean.as_deref(),
                &mut self.bq_data[start..start + self.bq_len],
            );
        }

        if self.mode.uses_pq4() {
            if let Some(ref cb) = self.pq4_codebook {
                cb.encode_into(proc_vec, pq_tmp);
                if self.ivf.is_some() {
                    self.pq4_tail.push_codes(pq_tmp);
                } else {
                    self.pq4_arena.push_codes(pq_tmp);
                }
            }
        }

        if self.mode.uses_sq8() {
            let start = self.sq8_data.len();
            self.sq8_data.resize(start + self.sq8_len, 0);
            let scale =
                quantise_sq8_into(proc_vec, &mut self.sq8_data[start..start + self.sq8_len]);
            self.sq8_scales.push(scale);
        }
    }

    /// tombstone deletes all slots matching id in O(n) bit clears
    pub fn remove(&mut self, id: u32) -> bool {
        let mut removed = false;
        for slot in 0..self.ids.len() {
            if self.ids[slot] == id && self.alive.get(slot) {
                self.alive.set(slot, false);
                removed = true;
            }
        }
        removed
    }

    /// builds sqrt(n) ivf csr partitioning directly from compressed representations
    /// (no raw f32 storage required); num_clusters = 0 means auto sqrt(n)
    pub fn build_ivf(&mut self, num_clusters: usize) -> Result<usize, &'static str> {
        let live_n = self.alive.count_ones();
        if live_n == 0 {
            return Err("cannot build IVF on empty index");
        }

        let total_slots = self.ids.len();
        let mut live_slots = Vec::with_capacity(live_n);

        let pair_count = self.pq4_codebook.as_ref().map_or(0, |c| c.pair_count);
        let mut flat_pq4 = if self.mode.uses_pq4() {
            vec![0u8; live_n * pair_count]
        } else {
            Vec::new()
        };

        // if pq4 + existing ivf, build a quick slot -> (cluster, local_i) lookup to read codes
        let existing_pq4_loc: Vec<(u32, u32)> = if self.mode.uses_pq4() {
            if let Some(ref old_ivf) = self.ivf {
                let mut loc = vec![(u32::MAX, 0u32); old_ivf.indexed_slots];
                for c in 0..old_ivf.num_clusters {
                    let s = old_ivf.offsets[c] as usize;
                    let e = old_ivf.offsets[c + 1] as usize;
                    for (local_i, pos) in (s..e).enumerate() {
                        let slot = old_ivf.slots[pos] as usize;
                        loc[slot] = (c as u32, local_i as u32);
                    }
                }
                loc
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // pass 1: collect live slots and their pq4 codes (pair_count bytes each; no f32)
        let mut out_idx = 0usize;
        let mut code_tmp = vec![0u8; pair_count];
        for w in 0..self.alive.num_words() {
            let mask = self.alive.active_word(w, None);
            for_each_bit(mask, w << 6, |slot| {
                live_slots.push(slot as u32);
                if self.mode.uses_pq4() {
                    if let Some(ref old_ivf) = self.ivf {
                        if slot < old_ivf.indexed_slots {
                            let (c, li) = existing_pq4_loc[slot];
                            old_ivf.extract_pq4_code(c as usize, li as usize, &mut code_tmp);
                        } else {
                            self.pq4_tail
                                .extract_codes(slot - old_ivf.indexed_slots, &mut code_tmp);
                        }
                    } else {
                        self.pq4_arena.extract_codes(slot, &mut code_tmp);
                    }
                    flat_pq4[out_idx * pair_count..(out_idx + 1) * pair_count]
                        .copy_from_slice(&code_tmp);
                }
                out_idx += 1;
            });
        }

        // on demand reconstruction of live vector i from the highest precision stored
        // representation; ivf build streams through it instead of holding n * dims f32
        let mut norm_tmp = vec![0.0f32; self.dims];
        let reconstruct = |i: usize, dst: &mut [f32]| {
            let slot = live_slots[i] as usize;
            if self.mode.uses_sq8() {
                let s_off = slot * self.sq8_len;
                dequantise_sq8_into(
                    &self.sq8_data[s_off..s_off + self.sq8_len],
                    self.sq8_scales[slot],
                    self.dims,
                    &mut norm_tmp,
                );
                normalize_into(&norm_tmp, dst);
            } else if self.mode.uses_pq4() {
                match self.pq4_codebook {
                    Some(ref cb) => {
                        cb.reconstruct_into(
                            &flat_pq4[i * pair_count..(i + 1) * pair_count],
                            &mut norm_tmp,
                        );
                        normalize_into(&norm_tmp, dst);
                    }
                    None => dst.fill(0.0),
                }
            } else {
                let b_off = slot * self.bq_len;
                reconstruct_bq_into(&self.bq_data[b_off..b_off + self.bq_len], self.dims, dst);
            }
        };

        let pq4_arg = if self.mode.uses_pq4() {
            Some((flat_pq4.as_slice(), pair_count))
        } else {
            None
        };

        let ivf = IvfCsrIndex::build(
            self.dims,
            num_clusters,
            &live_slots,
            reconstruct,
            total_slots,
            pq4_arg,
            DEFAULT_FWHT_SEED,
        )?;
        let built_k = ivf.num_clusters;

        // free flat pq4 arena now that cluster aligned fastscan blocks own 0..total_slots
        if self.mode.uses_pq4() {
            self.pq4_arena.clear();
            self.pq4_tail = Pq4BlockArena::new(pair_count);
        }

        self.ivf = Some(ivf);
        Ok(built_k)
    }

    /// compacts all internal arenas in place, reclaiming tombstoned slots and
    /// remapping ivf csr lists without rerunning kmeans
    pub fn compact(&mut self) {
        let total = self.ids.len();
        if self.alive.count_ones() == total {
            return;
        }

        let old_indexed = self.ivf.as_ref().map_or(0, |ivf| ivf.indexed_slots);
        let mut old_to_new = vec![u32::MAX; total];
        let mut write = 0usize;
        let mut new_indexed = 0usize;

        let pair_count = self.pq4_codebook.as_ref().map_or(0, |c| c.pair_count);
        let mut new_pq4_arena = if self.mode.uses_pq4() && self.ivf.is_none() {
            let mut a = Pq4BlockArena::new(pair_count);
            a.reserve(self.alive.count_ones());
            Some(a)
        } else {
            None
        };
        let mut new_pq4_tail = if self.mode.uses_pq4() && self.ivf.is_some() {
            Some(Pq4BlockArena::new(pair_count))
        } else {
            None
        };
        let mut code_tmp = vec![0u8; pair_count];

        for read in 0..total {
            if !self.alive.get(read) {
                continue;
            }
            old_to_new[read] = write as u32;
            if read < old_indexed {
                new_indexed += 1;
            }

            if write != read {
                self.ids[write] = self.ids[read];
                if self.mode.uses_bq() {
                    self.bq_data.copy_within(
                        read * self.bq_len..(read + 1) * self.bq_len,
                        write * self.bq_len,
                    );
                }
                if self.mode.uses_sq8() {
                    self.sq8_scales[write] = self.sq8_scales[read];
                    self.sq8_data.copy_within(
                        read * self.sq8_len..(read + 1) * self.sq8_len,
                        write * self.sq8_len,
                    );
                }
            }

            if let Some(ref mut a) = new_pq4_arena {
                self.pq4_arena.extract_codes(read, &mut code_tmp);
                a.push_codes(&code_tmp);
            } else if let Some(ref mut t) = new_pq4_tail {
                if read >= old_indexed {
                    self.pq4_tail
                        .extract_codes(read - old_indexed, &mut code_tmp);
                    t.push_codes(&code_tmp);
                }
            }

            write += 1;
        }

        self.ids.truncate(write);
        self.ids.shrink_to_fit();
        self.alive.reset_all_ones(write);

        if self.mode.uses_bq() {
            self.bq_data.truncate(write * self.bq_len);
            self.bq_data.shrink_to_fit();
        }
        if self.mode.uses_sq8() {
            self.sq8_scales.truncate(write);
            self.sq8_scales.shrink_to_fit();
            self.sq8_data.truncate(write * self.sq8_len);
            self.sq8_data.shrink_to_fit();
        }
        if let Some(a) = new_pq4_arena {
            self.pq4_arena = a;
        }
        if let Some(t) = new_pq4_tail {
            self.pq4_tail = t;
        }
        if let Some(ref mut ivf) = self.ivf {
            ivf.remap_after_compact(&old_to_new, new_indexed);
        }
    }

    /// unified search supporting bq / pq4 fastscan / sq8 rescore, ivf csr probing,
    /// and optional Uint32Array bitset prefiltering
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        oversample: usize,
        nprobe: usize,
        filter_u32: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Vec<f32>), &'static str> {
        if query.len() != self.dims {
            return Err("query length does not match index dims");
        }
        if k == 0 || self.alive.count_ones() == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut rot_q = vec![0.0f32; self.dims];
        if self.rotator.is_some() {
            let mut norm_buf = vec![0.0f32; self.dims];
            let mut scratch = vec![0.0f32; self.dims];
            self.preprocess_fast(query, &mut norm_buf, &mut scratch, &mut rot_q);
        } else {
            normalize_into(query, &mut rot_q);
        }

        Ok(self.search_preprocessed(&rot_q, k, oversample, nprobe, filter_u32))
    }

    /**
     * mo style cache aware batch search;
     * when ivf is built, sorts queries by their primary cluster id so consecutive
     * queries probe hot csr clusters in l1/l2 cache, then scatters results back
     * into original query order
     */
    pub fn search_batch(
        &self,
        queries: &[f32],
        k: usize,
        oversample: usize,
        nprobe: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, Vec<u32>), &'static str> {
        if queries.is_empty() || queries.len() % self.dims != 0 {
            return Err("queries length must be a positive multiple of dims");
        }
        let q_count = queries.len() / self.dims;
        let mut rot_queries = vec![0.0f32; q_count * self.dims];
        let mut norm_buf = vec![0.0f32; self.dims];
        let mut scratch = vec![0.0f32; self.dims];

        for qi in 0..q_count {
            let src = &queries[qi * self.dims..(qi + 1) * self.dims];
            let dst = &mut rot_queries[qi * self.dims..(qi + 1) * self.dims];
            self.preprocess_fast(src, &mut norm_buf, &mut scratch, dst);
        }

        // order queries by primary ivf cluster (mo's cache locality ordering)
        let mut order: Vec<(u32, u32)> = Vec::with_capacity(q_count);
        if let Some(ref ivf) = self.ivf {
            for qi in 0..q_count {
                let rq = &rot_queries[qi * self.dims..(qi + 1) * self.dims];
                order.push((ivf.primary_cluster(rq) as u32, qi as u32));
            }
            // order.sort_unstable();
            order = BinaryHeap::from(order).into_sorted_vec();
        } else {
            for qi in 0..q_count {
                order.push((0, qi as u32));
            }
        }

        let mut per_query: Vec<(Vec<u32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); q_count];
        for &(_, qi_u32) in &order {
            let qi = qi_u32 as usize;
            let rq = &rot_queries[qi * self.dims..(qi + 1) * self.dims];
            per_query[qi] = self.search_preprocessed(rq, k, oversample, nprobe, None);
        }

        let total_res: usize = per_query.iter().map(|(ids, _)| ids.len()).sum();
        let mut flat_ids = Vec::with_capacity(total_res);
        let mut flat_scores = Vec::with_capacity(total_res);
        let mut counts = Vec::with_capacity(q_count);

        for (ids, scores) in per_query {
            counts.push(ids.len() as u32);
            flat_ids.extend_from_slice(&ids);
            flat_scores.extend_from_slice(&scores);
        }

        Ok((flat_ids, flat_scores, counts))
    }

    fn search_preprocessed(
        &self,
        rot_q: &[f32],
        k: usize,
        oversample: usize,
        nprobe: usize,
        filter_u32: Option<&[u32]>,
    ) -> (Vec<u32>, Vec<f32>) {
        let k_clamped = k.min(self.alive.count_ones());
        let cand_k = if self.mode.uses_sq8() {
            k_clamped
                .saturating_mul(oversample.max(1))
                .min(self.alive.count_ones())
        } else {
            k_clamped
        };

        let probed_clusters: Vec<(f32, usize)> = if let Some(ref ivf) = self.ivf {
            let mut p = Vec::new();
            let eff_probe = if nprobe == 0 {
                ivf.num_clusters.div_ceil(8).max(4).min(ivf.num_clusters)
            } else {
                nprobe
            };
            ivf.probe_clusters(rot_q, eff_probe, &mut p);
            p
        } else {
            Vec::new()
        };

        if self.mode.uses_pq4() {
            self.search_pq4_path(rot_q, k_clamped, cand_k, &probed_clusters, filter_u32)
        } else {
            self.search_bq_path(rot_q, k_clamped, cand_k, &probed_clusters, filter_u32)
        }
    }

    fn search_bq_path(
        &self,
        rot_q: &[f32],
        k_clamped: usize,
        cand_k: usize,
        probed: &[(f32, usize)],
        filter_u32: Option<&[u32]>,
    ) -> (Vec<u32>, Vec<f32>) {
        let mut q_bq = vec![0u8; self.bq_len];
        quantise_bq_into(rot_q, self.mean.as_deref(), &mut q_bq);

        let mut heap: BinaryHeap<(u32, u32)> = BinaryHeap::with_capacity(cand_k + 1);

        let push_slot = |slot: usize, heap: &mut BinaryHeap<(u32, u32)>| {
            let off = slot * self.bq_len;
            let dist = hamming_distance(&q_bq, &self.bq_data[off..off + self.bq_len]);
            if heap.len() < cand_k {
                heap.push((dist, slot as u32));
            } else if let Some(&(worst, _)) = heap.peek() {
                if dist < worst {
                    heap.pop();
                    heap.push((dist, slot as u32));
                }
            }
        };

        if let Some(ref ivf) = self.ivf {
            for &(_, c) in probed {
                let s = ivf.offsets[c] as usize;
                let e = ivf.offsets[c + 1] as usize;
                for &slot_u32 in &ivf.slots[s..e] {
                    let slot = slot_u32 as usize;
                    if self.alive.is_active(slot, filter_u32) {
                        push_slot(slot, &mut heap);
                    }
                }
            }
            // scan unindexed tail slots appended after build_ivf()
            for slot in ivf.indexed_slots..self.ids.len() {
                if self.alive.is_active(slot, filter_u32) {
                    push_slot(slot, &mut heap);
                }
            }
        } else {
            // bitset word level scanning, skips 64 dead/filtered slots per instruction
            for w in 0..self.alive.num_words() {
                let mask = self.alive.active_word(w, filter_u32);
                for_each_bit(mask, w << 6, |slot| push_slot(slot, &mut heap));
            }
        }

        if !self.mode.uses_sq8() {
            let items = heap.into_sorted_vec();
            let inv_dims = PI / (self.dims as f32);
            let mut out_ids = Vec::with_capacity(items.len());
            let mut out_scores = Vec::with_capacity(items.len());
            for (dist, slot) in items {
                out_ids.push(self.ids[slot as usize]);
                out_scores.push(cos_unit_pi((dist as f32) * inv_dims));
            }
            return (out_ids, out_scores);
        }

        let cands: Vec<u32> = heap.into_vec().into_iter().map(|(_, s)| s).collect();
        self.rescore_sq8(rot_q, &cands, k_clamped)
    }

    fn search_pq4_path(
        &self,
        rot_q: &[f32],
        k_clamped: usize,
        cand_k: usize,
        probed: &[(f32, usize)],
        filter_u32: Option<&[u32]>,
    ) -> (Vec<u32>, Vec<f32>) {
        let cb = match self.pq4_codebook {
            Some(ref c) => c,
            None => return (Vec::new(), Vec::new()),
        };
        let lut: Pq4QueryLut = cb.build_query_lut(rot_q);
        let pair_count = cb.pair_count;
        let block_stride = pair_count * 16;

        // store (!score, slot) in a max heap so peek() is the worst (lowest) fastscan score,
        // reusing the same BinaryHeap<(u32, u32)> monomorphization as bq
        let mut heap: BinaryHeap<(u32, u32)> = BinaryHeap::with_capacity(cand_k + 1);
        let mut scores16 = [0u32; 16];

        let push_candidate = |score: u32, slot: usize, heap: &mut BinaryHeap<(u32, u32)>| {
            let inv = !score;
            if heap.len() < cand_k {
                heap.push((inv, slot as u32));
            } else if let Some(&(worst_inv, _)) = heap.peek() {
                if inv < worst_inv {
                    heap.pop();
                    heap.push((inv, slot as u32));
                }
            }
        };

        if let Some(ref ivf) = self.ivf {
            for &(_, c) in probed {
                let s = ivf.offsets[c] as usize;
                let e = ivf.offsets[c + 1] as usize;
                let cluster_len = e - s;
                if cluster_len == 0 {
                    continue;
                }
                let base_blk = ivf.cluster_block_offsets[c] as usize;
                let num_blks = cluster_len.div_ceil(16);

                for b in 0..num_blks {
                    let lane_start = b * 16;
                    let lanes = (cluster_len - lane_start).min(16);

                    // build 16 bit active mask for this fastscan block; skip entire block if 0
                    let mut bmask = 0u32;
                    for lane in 0..lanes {
                        let slot = ivf.slots[s + lane_start + lane] as usize;
                        if self.alive.is_active(slot, filter_u32) {
                            bmask |= 1u32 << lane;
                        }
                    }
                    if bmask == 0 {
                        continue;
                    }

                    let blk_slice = &ivf.pq4_blocks
                        [(base_blk + b) * block_stride..(base_blk + b + 1) * block_stride];
                    pq4_fastscan_block16(blk_slice, &lut.lut_u8, pair_count, &mut scores16);

                    while bmask != 0 {
                        let lane = bmask.trailing_zeros() as usize;
                        let slot = ivf.slots[s + lane_start + lane] as usize;
                        push_candidate(scores16[lane], slot, &mut heap);
                        bmask &= bmask - 1;
                    }
                }
            }

            // scan unindexed tail blocks appended after build_ivf()
            let tail_blks = self.pq4_tail.num_blocks();
            for b in 0..tail_blks {
                let base_slot = ivf.indexed_slots + b * 16;
                let lanes = (self.pq4_tail.count - b * 16).min(16);
                let mut bmask = 0u32;
                for lane in 0..lanes {
                    if self.alive.is_active(base_slot + lane, filter_u32) {
                        bmask |= 1u32 << lane;
                    }
                }
                if bmask == 0 {
                    continue;
                }
                pq4_fastscan_block16(
                    self.pq4_tail.block_slice(b),
                    &lut.lut_u8,
                    pair_count,
                    &mut scores16,
                );
                while bmask != 0 {
                    let lane = bmask.trailing_zeros() as usize;
                    push_candidate(scores16[lane], base_slot + lane, &mut heap);
                    bmask &= bmask - 1;
                }
            }
        } else {
            // flat fastscan + 64 bit word bitset scanning (4 x 16 vec blocks per u64 word)
            for w in 0..self.alive.num_words() {
                let word_mask = self.alive.active_word(w, filter_u32);
                if word_mask == 0 {
                    continue;
                }
                for sub in 0..4usize {
                    let mut bmask = ((word_mask >> (sub * 16)) & 0xFFFF) as u32;
                    if bmask == 0 {
                        continue;
                    }
                    let blk_idx = (w << 2) | sub;
                    let base_slot = blk_idx << 4;
                    pq4_fastscan_block16(
                        self.pq4_arena.block_slice(blk_idx),
                        &lut.lut_u8,
                        pair_count,
                        &mut scores16,
                    );
                    while bmask != 0 {
                        let lane = bmask.trailing_zeros() as usize;
                        push_candidate(scores16[lane], base_slot + lane, &mut heap);
                        bmask &= bmask - 1;
                    }
                }
            }
        }

        if !self.mode.uses_sq8() {
            let items = heap.into_sorted_vec();
            let mut out_ids = Vec::with_capacity(items.len());
            let mut out_scores = Vec::with_capacity(items.len());
            for (inv_score, slot) in items {
                out_ids.push(self.ids[slot as usize]);
                out_scores.push(lut.decode_score(!inv_score));
            }
            return (out_ids, out_scores);
        }

        let cands: Vec<u32> = heap.into_vec().into_iter().map(|(_, s)| s).collect();
        self.rescore_sq8(rot_q, &cands, k_clamped)
    }

    fn rescore_sq8(
        &self,
        rot_q: &[f32],
        candidates: &[u32],
        k_clamped: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        if k_clamped == 0 || candidates.is_empty() {
            return (Vec::new(), Vec::new());
        }

        let mut q_sq8 = vec![0i8; self.sq8_len];
        let q_scale = quantise_sq8_into(rot_q, &mut q_sq8);

        let mut heap: BinaryHeap<(u32, u32)> = BinaryHeap::with_capacity(k_clamped + 1);
        for &slot_u32 in candidates {
            let slot = slot_u32 as usize;
            let off = slot * self.sq8_len;
            let dot = dot_i8(&q_sq8, &self.sq8_data[off..off + self.sq8_len]);
            let score = (dot as f32) * q_scale * self.sq8_scales[slot];
            let key = f32_to_desc_key(score);
            if heap.len() < k_clamped {
                heap.push((key, self.ids[slot]));
            } else if let Some(&(worst_key, _)) = heap.peek() {
                if key < worst_key {
                    heap.pop();
                    heap.push((key, self.ids[slot]));
                }
            }
        }

        let items = heap.into_sorted_vec();
        let mut out_ids = Vec::with_capacity(items.len());
        let mut out_scores = Vec::with_capacity(items.len());
        for (key, id) in items {
            out_ids.push(id);
            out_scores.push(desc_key_to_f32(key));
        }
        (out_ids, out_scores)
    }

    /// zero parse flat binary snapshot (RRAG v2)
    pub fn to_bytes(&self) -> Vec<u8> {
        let count = self.ids.len();
        let mut flags = (self.mode as u32) & 0x3;
        if self.mean.is_some() {
            flags |= FLAG_MEAN;
        }
        if self.rotator.is_some() {
            flags |= FLAG_FWHT;
        }
        if self.pq4_codebook.is_some() {
            flags |= FLAG_PQ4_TRAINED;
        }
        if self.ivf.is_some() {
            flags |= FLAG_IVF;
        }

        let fwht_seed = self.rotator.as_ref().map_or(0u64, |r| r.seed());
        let mut out = Vec::with_capacity(HEADER_SIZE + self.memory_bytes() + 64);

        // header (32 bytes)
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.dims as u32).to_le_bytes());
        out.extend_from_slice(&(count as u32).to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&(self.alive.count_ones() as u32).to_le_bytes());
        out.extend_from_slice(&fwht_seed.to_le_bytes());

        if let Some(ref m) = self.mean {
            for &v in m {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        for &id in &self.ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        for &w in self.alive.words() {
            out.extend_from_slice(&w.to_le_bytes());
        }

        if self.mode.uses_bq() {
            out.extend_from_slice(&self.bq_data);
        }

        if let Some(ref cb) = self.pq4_codebook {
            out.extend_from_slice(&(cb.subdim as u32).to_le_bytes());
            out.extend_from_slice(&(cb.num_subspaces as u32).to_le_bytes());
            for &c in &cb.centroids {
                out.extend_from_slice(&c.to_le_bytes());
            }
            out.extend_from_slice(&(self.pq4_arena.count as u32).to_le_bytes());
            out.extend_from_slice(&self.pq4_arena.blocks);
            out.extend_from_slice(&(self.pq4_tail.count as u32).to_le_bytes());
            out.extend_from_slice(&self.pq4_tail.blocks);
        }

        if self.mode.uses_sq8() {
            for &s in &self.sq8_scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
            let sq_bytes = unsafe {
                core::slice::from_raw_parts(
                    self.sq8_data.as_ptr() as *const u8,
                    self.sq8_data.len(),
                )
            };
            out.extend_from_slice(sq_bytes);
        }

        if let Some(ref ivf) = self.ivf {
            out.extend_from_slice(&(ivf.num_clusters as u32).to_le_bytes());
            out.extend_from_slice(&(ivf.indexed_slots as u32).to_le_bytes());
            out.extend_from_slice(&(ivf.slots.len() as u32).to_le_bytes());
            out.extend_from_slice(&(ivf.pq4_blocks.len() as u32).to_le_bytes());
            for &c in &ivf.centroids {
                out.extend_from_slice(&c.to_le_bytes());
            }
            for &o in &ivf.offsets {
                out.extend_from_slice(&o.to_le_bytes());
            }
            for &s in &ivf.slots {
                out.extend_from_slice(&s.to_le_bytes());
            }
            if !ivf.pq4_blocks.is_empty() {
                for &bo in &ivf.cluster_block_offsets {
                    out.extend_from_slice(&bo.to_le_bytes());
                }
                out.extend_from_slice(&ivf.pq4_blocks);
            }
        }

        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut r = ByteReader::new(bytes);
        let magic = r.read_bytes(4)?;
        if magic != MAGIC {
            return Err("invalid RustyRag snapshot magic");
        }
        let version = r.read_u32()?;
        if version != VERSION {
            return Err("unsupported snapshot version");
        }
        let dims = r.read_u32()? as usize;
        let count = r.read_u32()? as usize;
        let flags = r.read_u32()?;
        let live_count = r.read_u32()? as usize;
        let fwht_seed = r.read_u64()?;

        if dims == 0 || dims > MAX_DIMS || live_count > count {
            return Err("corrupted snapshot header");
        }

        let mode = QuantMode::from_u8((flags & 0x3) as u8)?;
        let has_mean = (flags & FLAG_MEAN) != 0;
        let has_fwht = (flags & FLAG_FWHT) != 0;
        let has_pq4 = (flags & FLAG_PQ4_TRAINED) != 0;
        let has_ivf = (flags & FLAG_IVF) != 0;

        let mean = if has_mean {
            Some(r.read_f32_vec(dims)?)
        } else {
            None
        };

        let ids = r.read_u32_vec(count)?;
        let alive_words = r.read_u64_vec(count.div_ceil(64))?;
        let alive = Bitset::from_parts(alive_words, count);

        let bq_len = bq_stride(dims);
        let sq8_len = sq8_stride(dims);

        let bq_data = if mode.uses_bq() {
            let bq_bytes = count
                .checked_mul(bq_len)
                .ok_or("corrupted snapshot header")?;
            r.read_bytes(bq_bytes)?.to_vec()
        } else {
            Vec::new()
        };

        let mut pq4_subdim = DEFAULT_PQ4_SUBDIM;
        let (pq4_codebook, pq4_arena, pq4_tail) = if has_pq4 {
            let sd = r.read_u32()? as usize;
            let num_sub = r.read_u32()? as usize;
            // matches the layout training produces (ceil(dims/sd), rounded up to even),
            // which may zero pad the last subspace, so sd * num_sub can exceed dims
            if sd == 0 || Pq4Codebook::compute_layout(dims, sd) != (sd, num_sub) {
                return Err("corrupted PQ4 metadata");
            }
            pq4_subdim = sd;
            let pair_count = num_sub / 2;
            let centroid_len = num_sub
                .checked_mul(PQ4_K)
                .and_then(|v| v.checked_mul(sd))
                .ok_or("corrupted PQ4 metadata")?;
            let centroids = r.read_f32_vec(centroid_len)?;
            let cb = Pq4Codebook {
                dims,
                subdim: sd,
                num_subspaces: num_sub,
                pair_count,
                centroids,
            };

            let arena_cnt = r.read_u32()? as usize;
            let arena_bytes = arena_cnt
                .div_ceil(16)
                .checked_mul(pair_count)
                .and_then(|v| v.checked_mul(16))
                .ok_or("corrupted PQ4 metadata")?;
            let arena_blocks = r.read_bytes(arena_bytes)?.to_vec();
            let arena = Pq4BlockArena {
                pair_count,
                count: arena_cnt,
                blocks: arena_blocks,
            };

            let tail_cnt = r.read_u32()? as usize;
            let tail_bytes = tail_cnt
                .div_ceil(16)
                .checked_mul(pair_count)
                .and_then(|v| v.checked_mul(16))
                .ok_or("corrupted PQ4 metadata")?;
            let tail_blocks = r.read_bytes(tail_bytes)?.to_vec();
            let tail = Pq4BlockArena {
                pair_count,
                count: tail_cnt,
                blocks: tail_blocks,
            };
            (Some(cb), arena, tail)
        } else {
            (None, Pq4BlockArena::default(), Pq4BlockArena::default())
        };

        let (sq8_scales, sq8_data) = if mode.uses_sq8() {
            let scales = r.read_f32_vec(count)?;
            let sq_bytes = count
                .checked_mul(sq8_len)
                .ok_or("corrupted snapshot header")?;
            let raw = r.read_bytes(sq_bytes)?;
            let sq = unsafe { core::slice::from_raw_parts(raw.as_ptr() as *const i8, raw.len()) }
                .to_vec();
            (scales, sq)
        } else {
            (Vec::new(), Vec::new())
        };

        let ivf = if has_ivf {
            let num_clusters = r.read_u32()? as usize;
            let indexed_slots = r.read_u32()? as usize;
            let slots_len = r.read_u32()? as usize;
            let pq4_blocks_len = r.read_u32()? as usize;

            if num_clusters == 0 || indexed_slots > count {
                return Err("corrupted IVF metadata");
            }
            if mode.uses_pq4() && slots_len > 0 && pq4_blocks_len == 0 {
                return Err("corrupted IVF: missing PQ4 blocks");
            }

            let centroid_len = num_clusters
                .checked_mul(dims)
                .ok_or("corrupted IVF metadata")?;
            let offsets_len = num_clusters
                .checked_add(1)
                .ok_or("corrupted IVF metadata")?;
            let centroids = r.read_f32_vec(centroid_len)?;
            let offsets = r.read_u32_vec(offsets_len)?;
            let slots = r.read_u32_vec(slots_len)?;

            if offsets.first().copied() != Some(0)
                || offsets.last().copied() != Some(slots_len as u32)
                || offsets.windows(2).any(|w| w[0] > w[1])
            {
                return Err("corrupted IVF offsets");
            }
            if slots.iter().any(|&s| (s as usize) >= count) {
                return Err("corrupted IVF slot index");
            }

            let (pq4_pair_count, cluster_block_offsets, pq4_blocks) = if pq4_blocks_len > 0 {
                let pc = pq4_codebook
                    .as_ref()
                    .ok_or("IVF has PQ4 blocks without codebook")?
                    .pair_count;
                let block_stride = pc.checked_mul(16).ok_or("corrupted IVF metadata")?;
                let bo = r.read_u32_vec(offsets_len)?;
                let blks = r.read_bytes(pq4_blocks_len)?.to_vec();

                for c in 0..num_clusters {
                    let cluster_len = (offsets[c + 1] - offsets[c]) as usize;
                    let num_blks = cluster_len.div_ceil(16);
                    let end_bytes = (bo[c] as usize)
                        .checked_add(num_blks)
                        .and_then(|b| b.checked_mul(block_stride));
                    if end_bytes.map_or(true, |eb| eb > pq4_blocks_len) {
                        return Err("corrupted IVF PQ4 block offsets");
                    }
                }
                (pc, bo, blks)
            } else {
                (0, Vec::new(), Vec::new())
            };

            Some(IvfCsrIndex {
                num_clusters,
                dims,
                indexed_slots,
                centroids,
                offsets,
                slots,
                pq4_pair_count,
                cluster_block_offsets,
                pq4_blocks,
            })
        } else {
            None
        };

        if has_pq4 {
            if let Some(ref ivf_idx) = ivf {
                if pq4_tail.count != count - ivf_idx.indexed_slots {
                    return Err("corrupted PQ4 tail count");
                }
            } else if pq4_arena.count != count {
                return Err("corrupted PQ4 arena count");
            }
        }

        if r.remaining() != 0 {
            return Err("unexpected trailing bytes in snapshot");
        }

        // built last, only after every section has been validated against the buffer
        let rotator = if has_fwht {
            Some(OrthogonalRotator::new(dims, fwht_seed))
        } else {
            None
        };

        Ok(Self {
            dims,
            mode,
            bq_len,
            sq8_len,
            pq4_subdim,
            rotator,
            mean,
            ids,
            alive,
            bq_data,
            pq4_codebook,
            pq4_arena,
            pq4_tail,
            sq8_scales,
            sq8_data,
            ivf,
        })
    }
}

/// fast f32 accurate cos(x) for x in [0, pi] (avoids libm's rem_pio2_large + trig tables)
#[inline]
fn cos_unit_pi(x: f32) -> f32 {
    let t = core::f32::consts::FRAC_PI_2 - x;
    let t2 = t * t;
    let v = t
        * (1.0
            + t2 * (-1.666_666_7e-1
                + t2 * (8.333_333e-3
                    + t2 * (-1.984_127e-4 + t2 * (2.755_732e-6 - t2 * 2.505_210_8e-8)))));
    v.clamp(-1.0, 1.0)
}

/// maps f32 to a u32 whose ascending order equals descending f32::total_cmp
#[inline]
fn f32_to_desc_key(x: f32) -> u32 {
    let bits = x.to_bits();
    let mask = ((bits as i32) >> 31) as u32 | 0x8000_0000;
    !(bits ^ mask)
}

/// lossless inverse of f32_to_desc_key
#[inline]
fn desc_key_to_f32(key: u32) -> f32 {
    let ordered = !key;
    let mask = if (ordered & 0x8000_0000) != 0 {
        0x8000_0000
    } else {
        u32::MAX
    };
    f32::from_bits(ordered ^ mask)
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], &'static str> {
        if self.remaining() < len {
            return Err("truncated snapshot buffer");
        }
        let s = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(s)
    }

    fn read_u32(&mut self) -> Result<u32, &'static str> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, &'static str> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_u32_vec(&mut self, n: usize) -> Result<Vec<u32>, &'static str> {
        let bytes = n.checked_mul(4).ok_or("snapshot size overflow")?;
        let b = self.read_bytes(bytes)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(4) {
            out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }

    fn read_u64_vec(&mut self, n: usize) -> Result<Vec<u64>, &'static str> {
        let bytes = n.checked_mul(8).ok_or("snapshot size overflow")?;
        let b = self.read_bytes(bytes)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(8) {
            out.push(u64::from_le_bytes([
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
            ]));
        }
        Ok(out)
    }

    fn read_f32_vec(&mut self, n: usize) -> Result<Vec<f32>, &'static str> {
        let bytes = n.checked_mul(4).ok_or("snapshot size overflow")?;
        let b = self.read_bytes(bytes)?;
        let mut out = Vec::with_capacity(n);
        for c in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dataset(n: usize, dims: usize) -> (Vec<u32>, Vec<f32>) {
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x as f32) / (u64::MAX as f32)) * 2.0 - 1.0
        };
        let clusters = 16;
        let mut centroids = vec![0.0f32; clusters * dims];
        for c in 0..clusters {
            for d in 0..dims {
                centroids[c * dims + d] = next_f() + 0.35;
            }
            centroids[c * dims] += 6.0; // outlier coordinate to exercise fwht
        }
        let ids: Vec<u32> = (0..n as u32).collect();
        let mut flat = vec![0.0f32; n * dims];
        for i in 0..n {
            let c = i % clusters;
            for d in 0..dims {
                flat[i * dims + d] = centroids[c * dims + d] + next_f() * 0.25;
            }
        }
        (ids, flat)
    }

    #[test]
    fn pq4_sq8_fwht_ivf_filter_compact_batch_and_snapshot() {
        let dims = 128;
        let n = 400;
        let (ids, flat) = make_dataset(n, dims);

        let mut idx = IndexCore::new(dims, QuantMode::Pq4Sq8, true, 4).unwrap();
        idx.add_batch(&ids, &flat).unwrap();

        // build sqrt(n) ivf csr
        let clusters = idx.build_ivf(0).unwrap();
        assert!(clusters >= 4);

        // append an unindexed tail vector after build_ivf
        let tail_vec = &flat[10 * dims..11 * dims];
        idx.add(9999, tail_vec).unwrap();

        let target = &flat[42 * dims..43 * dims];
        let (res_ids, scores) = idx.search(target, 5, 8, 8, None).unwrap();
        assert_eq!(res_ids[0], 42);
        assert!(scores[0] > 0.98);

        // bitset prefiltering, only allow slots 32..64
        let filter = [0u32, 0xFFFF_FFFFu32];
        let (f_ids, _) = idx.search(target, 5, 8, clusters, Some(&filter)).unwrap();
        assert!(!f_ids.is_empty());
        assert!(f_ids.iter().all(|&id| id >= 32 && id < 64));
        assert_eq!(f_ids[0], 42);

        // mo style batch search
        let mut batch_q = Vec::with_capacity(3 * dims);
        batch_q.extend_from_slice(&flat[5 * dims..6 * dims]);
        batch_q.extend_from_slice(&flat[42 * dims..43 * dims]);
        batch_q.extend_from_slice(&flat[199 * dims..200 * dims]);
        let (b_ids, _, b_counts) = idx.search_batch(&batch_q, 3, 8, clusters).unwrap();
        assert_eq!(b_counts, vec![3, 3, 3]);
        assert_eq!(b_ids[0], 5);
        assert_eq!(b_ids[3], 42);
        assert_eq!(b_ids[6], 199);

        // tombstone delete + compact + binary snapshot roundtrip
        for i in 0..80u32 {
            if i != 42 {
                assert!(idx.remove(i));
            }
        }
        let before_compact = idx.memory_bytes();
        idx.compact();
        assert!(idx.memory_bytes() < before_compact);

        let snap = idx.to_bytes();
        let restored = IndexCore::from_bytes(&snap).unwrap();
        assert_eq!(restored.len(), idx.len());
        assert!(restored.has_fwht());
        assert!(restored.has_ivf());

        let (r_ids, _) = restored.search(target, 5, 8, clusters, None).unwrap();
        assert_eq!(r_ids[0], 42);
    }

    const ALL_MODES: [QuantMode; 4] = [
        QuantMode::Bq,
        QuantMode::Pq4,
        QuantMode::BqSq8,
        QuantMode::Pq4Sq8,
    ];

    /// snapshot round trips for dims that are not a multiple of 2 * subdim
    /// (the last pq4 subspace is zero padded), in every mode, with and without ivf
    #[test]
    fn snapshot_roundtrip_unusual_dims_all_modes() {
        for &(dims, sd) in &[
            (100usize, 4usize),
            (100, 8),
            (1000, 8),
            (6, 4),
            (130, 4),
            (768, 8),
        ] {
            let n = 48;
            let (ids, flat) = make_dataset(n, dims);
            for &mode in &ALL_MODES {
                for &use_ivf in &[false, true] {
                    let mut idx = IndexCore::new(dims, mode, true, sd).unwrap();
                    idx.add_batch(&ids, &flat).unwrap();
                    if use_ivf {
                        idx.build_ivf(4).unwrap();
                        idx.add(9999, &flat[0..dims]).unwrap(); // tail slot
                    }
                    let snap = idx.to_bytes();
                    let restored = IndexCore::from_bytes(&snap).unwrap_or_else(|e| {
                        panic!("dims={dims} sd={sd} mode={mode:?} ivf={use_ivf}: {e}")
                    });
                    assert_eq!(restored.to_bytes(), snap, "dims={dims} mode={mode:?}");
                    let q = &flat[3 * dims..4 * dims];
                    assert_eq!(
                        idx.search(q, 5, 8, 4, None).unwrap(),
                        restored.search(q, 5, 8, 4, None).unwrap()
                    );
                }
            }
        }
    }

    /// every truncated prefix of a valid snapshot returns Err (never panics)
    #[test]
    fn truncated_snapshots_return_err() {
        let dims = 40;
        let (ids, flat) = make_dataset(36, dims);
        for &mode in &ALL_MODES {
            let mut idx = IndexCore::new(dims, mode, true, 4).unwrap();
            idx.fit_mean(&flat).unwrap();
            idx.add_batch(&ids, &flat).unwrap();
            idx.build_ivf(4).unwrap();
            idx.add(777, &flat[0..dims]).unwrap();
            let snap = idx.to_bytes();
            for cut in 0..snap.len() {
                assert!(
                    IndexCore::from_bytes(&snap[..cut]).is_err(),
                    "mode={mode:?} cut={cut} of {}",
                    snap.len()
                );
            }
            let mut extra = snap.clone();
            extra.push(0);
            assert!(IndexCore::from_bytes(&extra).is_err());
        }
    }

    /// a 32 byte header claiming huge dims with fwht enabled is rejected
    /// before anything is allocated from it
    #[test]
    fn hostile_header_dims_rejected() {
        for &dims in &[u32::MAX, 70_000u32, (MAX_DIMS as u32) + 1] {
            let mut h = Vec::new();
            h.extend_from_slice(MAGIC);
            h.extend_from_slice(&VERSION.to_le_bytes());
            h.extend_from_slice(&dims.to_le_bytes());
            h.extend_from_slice(&0u32.to_le_bytes()); // count
            h.extend_from_slice(&FLAG_FWHT.to_le_bytes()); // mode bq + fwht
            h.extend_from_slice(&0u32.to_le_bytes()); // live_count
            h.extend_from_slice(&1u64.to_le_bytes()); // seed
            assert_eq!(
                IndexCore::from_bytes(&h).err(),
                Some("corrupted snapshot header")
            );
        }
        assert!(IndexCore::new(MAX_DIMS + 1, QuantMode::Bq, true, 0).is_err());
    }

    /// random single byte corruption never panics the loader
    #[test]
    fn corrupted_snapshots_never_panic() {
        let dims = 40;
        let (ids, flat) = make_dataset(36, dims);
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for &mode in &ALL_MODES {
            let mut idx = IndexCore::new(dims, mode, true, 4).unwrap();
            idx.add_batch(&ids, &flat).unwrap();
            idx.build_ivf(4).unwrap();
            let snap = idx.to_bytes();
            for _ in 0..2000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let mut bad = snap.clone();
                let pos = (x as usize) % bad.len();
                bad[pos] ^= ((x >> 32) as u8) | 1;
                let _ = IndexCore::from_bytes(&bad);
            }
        }
    }

    #[test]
    fn bq_mean_fwht_ivf_roundtrip() {
        let dims = 192;
        let n = 256;
        let (ids, flat) = make_dataset(n, dims);

        let mut idx = IndexCore::new(dims, QuantMode::Bq, true, 0).unwrap();
        idx.fit_mean(&flat).unwrap();
        idx.add_batch(&ids, &flat).unwrap();
        idx.build_ivf(16).unwrap();

        let target = &flat[77 * dims..78 * dims];
        let (res_ids, _) = idx.search(target, 5, 1, 16, None).unwrap();
        assert_eq!(res_ids[0], 77);

        let snap = idx.to_bytes();
        let restored = IndexCore::from_bytes(&snap).unwrap();
        let (res_ids2, _) = restored.search(target, 5, 1, 16, None).unwrap();
        assert_eq!(res_ids, res_ids2);
    }
}
