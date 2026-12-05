//! `gufo serve music` (`MusicServeConfig`); the provider declares the
//! model-specific options.

use super::{
    Command, GufoCliString, GufoCliUnsigned, ServedNames, add_served_model_names, parse_modality,
    string, texts, unsigned,
};
use crate::abi::GufoCliBytes;
use crate::parser::{Kind, Parser};
use crate::provider::Declared;

#[repr(C)]
pub struct GufoCliServeMusic {
    pub model: GufoCliBytes,
    pub root: GufoCliString,
    pub ttl_seconds: GufoCliUnsigned,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Config {
    pub model: Vec<u8>,
    pub root: Option<Vec<u8>>,
    pub ttl_seconds: Option<u64>,
    pub served_model_names: Vec<Vec<u8>>,
}

/// The arrays a `GufoCliServeMusic` points into.
pub(crate) struct Ffi {
    _names: Vec<GufoCliBytes>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeMusic, Ffi) {
        let names = texts(&self.served_model_names);
        let config = GufoCliServeMusic {
            model: GufoCliBytes::new(&self.model),
            root: string(&self.root),
            ttl_seconds: unsigned(self.ttl_seconds),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
        };
        (config, Ffi { _names: names })
    }
}

pub(crate) struct Options {
    parser: Parser,
    model: usize,
    root: usize,
    ttl: usize,
    names: usize,
}

impl Command for Options {
    fn new(_: &[u8]) -> Self {
        let mut parser = Parser::new(
            b"gufo serve music",
            b"Serve music generation jobs (/v1/audio/music).",
        );
        let model = parser.add(
            b"-m",
            b"--model",
            b"DIR",
            b"Music model directory (YuE2 or ACE-Step)",
            b"Model",
            Kind::Bytes,
        );
        let root = parser.add(
            b"",
            b"--root",
            b"DIR",
            b"Storage root for persistent music jobs (default: music-jobs)",
            b"Storage",
            Kind::Bytes,
        );
        let ttl = parser.add(
            b"",
            b"--ttl",
            b"SEC",
            b"Completed-artifact TTL in seconds (default: 3600)",
            b"Storage",
            Kind::Unsigned,
        );
        let names = add_served_model_names(&mut parser);
        Self { parser, model, root, ttl, names }
    }
    fn parser(&mut self) -> &mut Parser {
        &mut self.parser
    }
}

/// `None` when help was requested.
pub(crate) fn parse(
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> super::Outcome<Config> {
    let mut options = Options::new(b"music");
    let mut names = ServedNames::default();
    let names_index = options.names;
    let parsed =
        parse_modality(&mut options.parser, false, declared, args, float, &mut |index, _, value| {
            if index == names_index { names.add(value) } else { Ok(()) }
        })?;
    Ok(parsed.map(|(server, tokens, parsed)| {
        let config = Config {
            model: parsed.bytes(options.model).unwrap_or_default(),
            root: parsed.bytes(options.root),
            ttl_seconds: parsed.unsigned(options.ttl),
            served_model_names: names.0,
        };
        (server, tokens, config)
    }))
}
