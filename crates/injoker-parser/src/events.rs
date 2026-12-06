use injoker_core::Team;

/// Structured progress events emitted by the parser library.
///
/// The library itself never logs; binary crates implement [`ParseObserver`] to
/// record metrics or emit tracing logs.
#[derive(Debug, Clone)]
pub enum ParseEvent {
    ReplayParseStarted {
        match_id: u64,
    },
    MidLaneConfirmed {
        match_id: u64,
        team: Team,
        in_mid_ratio: f32,
    },
    MidLaneRejected {
        match_id: u64,
        in_mid_ratio: f32,
    },
    ReplayParseCompleted {
        match_id: u64,
        ticks_sampled: usize,
        orders_captured: usize,
        duration_secs: f32,
    },
    ReplayParseFailed {
        match_id: u64,
        error: String,
    },
}

/// Callback trait allowing binaries to observe replay parsing progress.
pub trait ParseObserver: Send + Sync {
    fn on_event(&self, event: ParseEvent);
}

/// Default observer that discards all parser events.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopParseObserver;

impl ParseObserver for NoopParseObserver {
    fn on_event(&self, _event: ParseEvent) {}
}

/// Closure-backed observer adapter.
pub struct FnParseObserver<F>(pub F);

impl<F> ParseObserver for FnParseObserver<F>
where
    F: Fn(ParseEvent) + Send + Sync,
{
    fn on_event(&self, event: ParseEvent) {
        (self.0)(event);
    }
}
