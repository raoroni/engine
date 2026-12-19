/*
 * Copyright (c) 2025 Hanzo AI, Inc.
 * Licensed under MIT or Apache-2.0.
 */

use std::time::Instant;

#[derive(Debug, Clone, PartialEq)]
pub enum SequenceState {
    Waiting,
    Prefilling,
    Decoding,
    Finished,
}

pub struct Sequence {
    pub id: u64,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub state: SequenceState,
    pub prefill_offset: usize,
    pub max_total_tokens: usize,
    pub arrival_time: Instant,
    pub first_token_time: Option<Instant>,
    pub last_token_time: Option<Instant>,
}

impl Sequence {
    pub fn new(id: u64, prompt: Vec<u32>, max_new_tokens: usize) -> Self {
        let total_limit = prompt.len() + max_new_tokens;
        Self {
            id,
            prompt_tokens: prompt,
            generated_tokens: Vec::new(),
            state: SequenceState::Waiting,
            prefill_offset: 0,
            max_total_tokens: total_limit,
            arrival_time: Instant::now(),
            first_token_time: None,
            last_token_time: None,
        }
    }

    pub fn is_finished(&self) -> bool {
        self.prompt_tokens.len() + self.generated_tokens.len() >= self.max_total_tokens
    }

    pub fn ttft(&self) -> Option<f32> {
        self.first_token_time.map(|t| t.duration_since(self.arrival_time).as_secs_f32() * 1000.0)
    }
}
