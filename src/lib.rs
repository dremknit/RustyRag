mod bitset;
#[doc(hidden)]
pub mod distance; // pub only so tests/web.rs can check simd kernels against scalar ones
mod engine;
mod fwht;
mod ivf;
mod pq4;
mod quantise;

use engine::{IndexCore, QuantMode};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct SearchResult {
    ids: Vec<u32>,
    scores: Vec<f32>,
}

#[wasm_bindgen]
impl SearchResult {
    #[wasm_bindgen(getter)]
    pub fn ids(&self) -> Vec<u32> {
        self.ids.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn scores(&self) -> Vec<f32> {
        self.scores.clone()
    }
}

#[wasm_bindgen]
pub struct BatchSearchResult {
    ids: Vec<u32>,
    scores: Vec<f32>,
    counts: Vec<u32>,
}

#[wasm_bindgen]
impl BatchSearchResult {
    #[wasm_bindgen(getter)]
    pub fn ids(&self) -> Vec<u32> {
        self.ids.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn scores(&self) -> Vec<f32> {
        self.scores.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn counts(&self) -> Vec<u32> {
        self.counts.clone()
    }
}

#[wasm_bindgen]
pub struct CompactIndex {
    inner: IndexCore,
}

#[wasm_bindgen]
impl CompactIndex {
    /**
     * creates a new index
     * mode: 0 = bq, 1 = pq4 fastscan, 2 = bq + sq8, 3 = pq4 fastscan + sq8
     * use_fwht: enables randomized dyadic fwht orthogonal rotation
     * pq4_subdim: subspace dimension for pq4 (0 uses default = 4, 8 gives ~64x compression)
     */
    #[wasm_bindgen(constructor)]
    pub fn new(
        dims: usize,
        mode: u8,
        use_fwht: bool,
        pq4_subdim: usize,
    ) -> Result<CompactIndex, JsValue> {
        let qm = QuantMode::from_u8(mode).map_err(JsValue::from_str)?;
        IndexCore::new(dims, qm, use_fwht, pq4_subdim)
            .map(|inner| CompactIndex { inner })
            .map_err(JsValue::from_str)
    }

    pub fn set_mean(&mut self, mean: &[f32]) -> Result<(), JsValue> {
        self.inner.set_mean(mean).map_err(JsValue::from_str)
    }

    pub fn fit_mean(&mut self, vectors: &[f32]) -> Result<(), JsValue> {
        self.inner.fit_mean(vectors).map_err(JsValue::from_str)
    }

    pub fn train_pq4(&mut self, sample_vectors: &[f32], subdim: usize) -> Result<(), JsValue> {
        self.inner
            .train_pq4(sample_vectors, subdim)
            .map_err(JsValue::from_str)
    }

    pub fn reserve(&mut self, additional: usize) {
        self.inner.reserve(additional);
    }

    pub fn add(&mut self, id: u32, vector: &[f32]) -> Result<(), JsValue> {
        self.inner.add(id, vector).map_err(JsValue::from_str)
    }

    pub fn add_batch(&mut self, ids: &[u32], vectors: &[f32]) -> Result<(), JsValue> {
        self.inner
            .add_batch(ids, vectors)
            .map_err(JsValue::from_str)
    }

    pub fn remove(&mut self, id: u32) -> bool {
        self.inner.remove(id)
    }

    pub fn build_ivf(&mut self, num_clusters: usize) -> Result<usize, JsValue> {
        self.inner
            .build_ivf(num_clusters)
            .map_err(JsValue::from_str)
    }

    pub fn compact(&mut self) {
        self.inner.compact();
    }

    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        oversample: usize,
        nprobe: usize,
    ) -> Result<SearchResult, JsValue> {
        self.inner
            .search(query, k, oversample, nprobe, None)
            .map(|(ids, scores)| SearchResult { ids, scores })
            .map_err(JsValue::from_str)
    }

    /// prefiltered search using a js Uint32Array slot bitmask (1 bit per slot)
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        oversample: usize,
        nprobe: usize,
        filter_bitset: &[u32],
    ) -> Result<SearchResult, JsValue> {
        self.inner
            .search(query, k, oversample, nprobe, Some(filter_bitset))
            .map(|(ids, scores)| SearchResult { ids, scores })
            .map_err(JsValue::from_str)
    }

    /// mo style cluster ordered batch search for cache local multi query throughput
    pub fn search_batch(
        &self,
        queries: &[f32],
        k: usize,
        oversample: usize,
        nprobe: usize,
    ) -> Result<BatchSearchResult, JsValue> {
        self.inner
            .search_batch(queries, k, oversample, nprobe)
            .map(|(ids, scores, counts)| BatchSearchResult {
                ids,
                scores,
                counts,
            })
            .map_err(JsValue::from_str)
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn dims(&self) -> usize {
        self.inner.dims()
    }

    pub fn mode(&self) -> u8 {
        self.inner.mode()
    }

    pub fn has_fwht(&self) -> bool {
        self.inner.has_fwht()
    }

    pub fn has_mean(&self) -> bool {
        self.inner.has_mean()
    }

    pub fn has_ivf(&self) -> bool {
        self.inner.has_ivf()
    }

    pub fn ivf_clusters(&self) -> usize {
        self.inner.ivf_clusters()
    }

    pub fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<CompactIndex, JsValue> {
        IndexCore::from_bytes(bytes)
            .map(|inner| CompactIndex { inner })
            .map_err(JsValue::from_str)
    }
}
