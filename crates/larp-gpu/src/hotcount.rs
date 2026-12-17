//! bandaid (`LARP_HOT_COUNTERS=split`, off by default): counters the
//! translating threads add to at every view they make, each kept in lanes on
//! lines of their own, a thread adding to the lane it was given, so the
//! threads do not pass one line between their cores. A report sums the
//! lanes. Off, every thread adds to lane 0: one line, as before.

#[cfg(feature = "diagnostics")]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicUsize;

/// Lanes of a counter: threads past this many share them.
const LANES: usize = 16;

/// One lane, on lines of its own (two, against the processor fetching
/// lines in pairs).
#[repr(align(128))]
struct Lane(AtomicU64);

/// A counter added to by many threads at once ([`Counter::add`]) and read
/// at a report ([`Counter::take`], [`Counter::get`]).
pub(crate) struct Counter([Lane; LANES]);

impl Counter {
    pub(crate) const fn new() -> Self {
        Self([const { Lane(AtomicU64::new(0)) }; LANES])
    }

    /// Nothing without diagnostics: the counts are only read by its reports, and every
    /// translating thread adding at every view it makes is a cost for nothing.
    #[inline]
    pub(crate) fn add(&self, by: u64) {
        #[cfg(feature = "diagnostics")]
        self.0[lane()].0.fetch_add(by, Relaxed);
        #[cfg(not(feature = "diagnostics"))]
        let _ = by;
    }

    /// The count since the last take, and from 0 again.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) fn take(&self) -> u64 {
        self.0.iter().map(|l| l.0.swap(0, Relaxed)).sum()
    }

    /// The count.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) fn get(&self) -> u64 {
        self.0.iter().map(|l| l.0.load(Relaxed)).sum()
    }
}

/// `LARP_HOT_COUNTERS=split`, read once.
#[cfg(feature = "diagnostics")]
fn split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_HOT_COUNTERS").is_ok_and(|v| v.trim() == "split");
        if on {
            tracing::info!("counters added to at every view: a lane each thread (LARP_HOT_COUNTERS=split)");
        }
        on
    })
}

/// The calling thread's lane: given at its first add, in turn.
#[cfg(feature = "diagnostics")]
#[inline]
fn lane() -> usize {
    if !split() {
        return 0;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static LANE: usize = NEXT.fetch_add(1, Relaxed) % LANES;
    }
    LANE.with(|l| *l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "diagnostics")]
    #[test]
    fn lanes_sum() {
        static C: Counter = Counter::new();
        std::thread::scope(|s| {
            for _ in 0..20 {
                s.spawn(|| {
                    for _ in 0..1000 {
                        C.add(1);
                    }
                });
            }
        });
        assert_eq!(C.get(), 20_000);
        assert_eq!(C.take(), 20_000);
        assert_eq!(C.get(), 0);
    }
}
