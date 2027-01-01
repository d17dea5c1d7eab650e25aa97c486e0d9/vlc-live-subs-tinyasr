//! External SRT subtitle files: parse cues, and format translated cues back to SRT.
//!
//! Used by `--srt <path>`: instead of recognising speech, the cues from the file are
//! fed through the same translator + track-injection pipeline as live sentences, so
//! VLC shows the original SRT text on the `orig` track and live translations on the
//! other configured tracks. With `--srt-out <path>` the translation is written to a
//! new SRT file instead of starting the streaming server.

use std::path::Path;

use anyhow::{Context, Result};

/// One SRT cue: absolute timestamps on the media timeline plus its text
/// (multi-line cues are joined with `\n`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SrtCue {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

/// Parse SRT content. Tolerates a UTF-8 BOM, CRLF line endings, missing sequence
/// numbers, `.` instead of `,` before the milliseconds, and simple HTML-ish tags
/// (`<i>`, `<font ...>`, `{\\an8}`) which are stripped. Blocks without a timing
/// line are skipped.
pub fn parse_srt(content: &str) -> Vec<SrtCue> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut cues = Vec::new();
    for block in content.split("\n\n") {
        let block = block.replace('\r', "");
        let mut lines = block.lines();
        // Find the timing line; anything before it is a sequence number.
        let mut timing: Option<(u64, u64)> = None;
        let mut text_lines: Vec<&str> = Vec::new();
        for line in lines.by_ref() {
            if timing.is_none() {
                if let Some(pair) = parse_timing_line(line) {
                    timing = Some(pair);
                }
                continue;
            }
            text_lines.push(line);
        }
        let Some((start_ms, end_ms)) = timing else {
            continue;
        };
        let text = strip_tags(&text_lines.join("\n")).trim().to_string();
        if text.is_empty() || end_ms <= start_ms {
            continue;
        }
        cues.push(SrtCue {
            start_ms,
            end_ms,
            text,
        });
    }
    cues.sort_by_key(|c| c.start_ms);
    cues
}

/// Read and parse an SRT file. Non-UTF-8 bytes are replaced rather than failing,
/// so legacy-encoded files still produce usable (if imperfect) cues.
pub fn load_srt(path: &Path) -> Result<Vec<SrtCue>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed to read SRT file {}", path.display()))?;
    let content = String::from_utf8_lossy(&bytes);
    let cues = parse_srt(&content);
    if cues.is_empty() {
        anyhow::bail!("no subtitle cues found in {}", path.display());
    }
    Ok(cues)
}

/// Format cues (with possibly replaced text) as an SRT document.
pub fn format_srt(cues: &[SrtCue]) -> String {
    let mut out = String::new();
    for (i, cue) in cues.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            format_timestamp(cue.start_ms),
            format_timestamp(cue.end_ms),
            cue.text.trim()
        ));
    }
    out
}

fn format_timestamp(ms: u64) -> String {
    let (h, m, s, milli) = (
        ms / 3_600_000,
        (ms / 60_000) % 60,
        (ms / 1_000) % 60,
        ms % 1_000,
    );
    format!("{h:02}:{m:02}:{s:02},{milli:03}")
}

fn parse_timing_line(line: &str) -> Option<(u64, u64)> {
    let (start, rest) = line.split_once("-->")?;
    let start_ms = parse_timestamp(start.trim())?;
    // The end timestamp may be followed by positioning coordinates; take the first token.
    let end_token = rest.trim().split_whitespace().next()?;
    let end_ms = parse_timestamp(end_token)?;
    Some((start_ms, end_ms))
}

/// `HH:MM:SS,mmm` (hours optional, `.` accepted instead of `,`).
fn parse_timestamp(raw: &str) -> Option<u64> {
    let raw = raw.trim().replace('.', ",");
    let (hms, milli) = raw.split_once(',')?;
    let milli: u64 = milli.parse().ok()?;
    let parts: Vec<&str> = hms.split(':').collect();
    let (h, m, s) = match parts.as_slice() {
        [h, m, s] => (
            h.parse::<u64>().ok()?,
            m.parse::<u64>().ok()?,
            s.parse::<u64>().ok()?,
        ),
        [m, s] => (0, m.parse::<u64>().ok()?, s.parse::<u64>().ok()?),
        _ => return None,
    };
    Some(((h * 60 + m) * 60 + s) * 1_000 + milli)
}

/// Drop `<...>` tags and `{\...}` override blocks, keep the text.
fn strip_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '<' => {
                for c in chars.by_ref() {
                    if c == '>' {
                        break;
                    }
                }
            }
            '{' => {
                // Only treat as an override block when it starts with a backslash.
                let rest: String = chars.by_ref().take_while(|&c| c != '}').collect();
                if !rest.starts_with('\\') {
                    out.push('{');
                    out.push_str(&rest);
                    out.push('}');
                }
            }
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_basic_srt() {
        let cues = parse_srt(
            "1\n00:00:01,000 --> 00:00:03,500\nHello world.\n\n\
             2\n00:00:04.000 --> 00:00:06,000\n<i>Second</i> line\ncontinues here.\n",
        );
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].start_ms, 1_000);
        assert_eq!(cues[0].end_ms, 3_500);
        assert_eq!(cues[0].text, "Hello world.");
        assert_eq!(cues[1].text, "Second line\ncontinues here.");
    }

    #[test]
    fn round_trips() {
        let cues = vec![SrtCue {
            start_ms: 3_661_007,
            end_ms: 3_664_000,
            text: "你好，世界。".to_string(),
        }];
        let parsed = parse_srt(&format_srt(&cues));
        assert_eq!(parsed, cues);
    }
}
