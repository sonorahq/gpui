pub use web_time::{Instant, SystemTime};

pub trait Clock {
    fn utc_now(&self) -> SystemTime;
    fn now(&self) -> Instant;
}
