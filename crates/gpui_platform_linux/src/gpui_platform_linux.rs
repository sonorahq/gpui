#![cfg(any(target_os = "linux", target_os = "freebsd"))]
#![doc = include_str!("../README.md")]

mod linux;

pub use linux::{current_platform, linux_platform};
