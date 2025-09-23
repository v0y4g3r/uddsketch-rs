use thiserror::Error;

/// Errors returned by UDDSketch operations.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum Error {
    #[error("invalid UDDSketch configuration: {0}")]
    InvalidConfig(&'static str),

    #[error("invalid UDDSketch input: {0}")]
    InvalidInput(&'static str),

    #[error("incompatible UDDSketch: {0}")]
    IncompatibleSketch(&'static str),

    #[error("UDDSketch count overflow")]
    CountOverflow,

    #[error("UDDSketch cannot be compacted further")]
    TooManyCompactions,

    #[error("quantile must be finite and between 0 and 1")]
    InvalidQuantile,

    #[error(transparent)]
    Decode(#[from] DecodeError),
}

/// Errors encountered while parsing the stable binary representation.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum DecodeError {
    #[error("input is truncated")]
    Truncated,

    #[error("invalid encoded UDDSketch: {0}")]
    Invalid(&'static str),

    #[error("unsupported UDDSketch encoding version {0}")]
    UnsupportedVersion(u8),

    #[error("encoded UDDSketch exceeds configured limits")]
    LimitExceeded,
}

pub type Result<T> = std::result::Result<T, Error>;
