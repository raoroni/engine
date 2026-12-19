/*
 * Copyright (c) 2025 Hanzo AI, Inc.
 * Licensed under MIT or Apache-2.0.
 */

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum tokens allowed in a single batch (compute budget)
    pub max_batch_tokens: usize,
    /// Maximum size of a prefill chunk to prevent decode starvation
    pub chunked_prefill_size: usize,
    /// Target inter-token latency in milliseconds
    pub latency_target_ms: f32,
    /// Maximum KV cache capacity in tokens
    pub max_kv_tokens: usize,
    /// Priority weight for decodes vs prefills (0.0 to 1.0)
    pub decode_priority: f32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch_tokens: 2048,
            chunked_prefill_size: 512,
            latency_target_ms: 50.0,
            max_kv_tokens: 16384,
            decode_priority: 0.8,
        }
    }
}
