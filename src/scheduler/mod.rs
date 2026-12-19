/*
 * Copyright (c) 2025 Hanzo AI, Inc.
 * Licensed under MIT or Apache-2.0.
 */

pub mod config;
pub mod sequence;
pub mod cache;

use crate::scheduler::config::SchedulerConfig;
use crate::scheduler::sequence::{Sequence, SequenceState};
use std::collections::VecDeque;

pub struct TokenBudgetScheduler {
    config: SchedulerConfig,
    waiting_queue: VecDeque<Sequence>,
    active_sequences: Vec<Sequence>,
    kv_tokens_used: usize,
}

impl TokenBudgetScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            waiting_queue: VecDeque::new(),
            active_sequences: Vec::new(),
            kv_tokens_used: 0,
        }
    }

    pub fn add_request(&mut self, seq: Sequence) {
        self.waiting_queue.push_back(seq);
    }

    /// Core scheduling logic: Decides which tokens to process in the next step
    pub fn schedule_step(&mut self) -> (Vec<(u64, usize, usize)>, Vec<u64>) {
        let mut scheduled_tasks = Vec::new(); // (seq_id, start_offset, length)
        let mut tokens_in_batch = 0;
        
        // 1. Prioritize Decodes (Bandwidth-heavy, critical for ITL)
        for seq in self.active_sequences.iter_mut().filter(|s| s.state == SequenceState::Decoding) {
            if tokens_in_batch < self.config.max_batch_tokens {
                scheduled_tasks.push((seq.id, 0, 1)); // Decode 1 token
                tokens_in_batch += 1;
            }
        }

        // 2. Admission Control & Chunked Prefill (Compute-heavy)
        // Try to fill the remaining compute budget with prefill chunks
        while tokens_in_batch < self.config.max_batch_tokens {
            if let Some(mut seq) = self.waiting_queue.pop_front() {
                // Check KV Cache Capacity
                if self.kv_tokens_used + seq.max_total_tokens <= self.config.max_kv_tokens {
                    seq.state = SequenceState::Prefilling;
                    self.kv_tokens_used += seq.max_total_tokens;
                    self.active_sequences.push(seq);
                } else {
                    self.waiting_queue.push_front(seq); // Put back, cache full
                    break;
                }
            }

            // Process Prefill Chunks for active sequences
            let mut chunk_added = false;
            for seq in self.active_sequences.iter_mut().filter(|s| s.state == SequenceState::Prefilling) {
                let remaining_prefill = seq.prompt_tokens.len() - seq.prefill_offset;
                if remaining_prefill > 0 && tokens_in_batch < self.config.max_batch_tokens {
                    let chunk_size = std::cmp::min(
                        remaining_prefill,
                        std::cmp::min(self.config.chunked_prefill_size, self.config.max_batch_tokens - tokens_in_batch)
                    );
                    
                    scheduled_tasks.push((seq.id, seq.prefill_offset, chunk_size));
                    seq.prefill_offset += chunk_size;
                    tokens_in_batch += chunk_size;
                    
                    if seq.prefill_offset == seq.prompt_tokens.len() {
                        seq.state = SequenceState::Decoding;
                    }
                    chunk_added = true;
                    break; // Simple fairness: one chunk per sequence per step
                }
            }
            
            if !chunk_added { break; }
        }

        let finished_ids = self.cleanup_finished();
        (scheduled_tasks, finished_ids)
    }

    fn cleanup_finished(&mut self) -> Vec<u64> {
        let mut finished = Vec::new();
        self.active_sequences.retain(|s| {
            if s.is_finished() {
                finished.push(s.id);
                self.kv_tokens_used -= s.max_total_tokens;
                false
            } else {
                true
            }
        });
        finished
    }
}
