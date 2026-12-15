//! List prices, for estimating what a refresh will cost before it runs.
//!
//! Estimates only: per-million-token list prices for the models semcast is
//! commonly pointed at, as published when this table was written. Batch
//! discounts, prompt caching and partner pricing (Bedrock, Vertex) are not
//! modelled, and a model not listed has no price — an estimate says
//! "unknown" rather than guess. OpenAI-compatible models (`openai/<host>/…`)
//! are free on a loopback host (a server on this machine) and unknown
//! elsewhere: the same id prefix covers OpenAI, Azure and every gateway, at
//! different prices.

use super::ModelId;

/// When the prices below were taken from Anthropic's published price list.
pub const PRICES_AS_OF: &str = "2026-11";

/// USD per million input and output tokens for `model`, if known. An
/// Ollama model costs nothing, on any host, and so does a `/v1/systemone`
/// decision model (only self-hosted engines serve it: Ollama, llama.cpp);
/// an OpenAI-compatible server is free on a loopback host only. A fallback
/// chain is priced by its primary, which answers everything it can.
pub fn price_per_mtok(model: &ModelId) -> Option<(f64, f64)> {
    let primary = model.0.split('+').next().unwrap_or_default();
    if primary.starts_with("ollama/") || primary.starts_with("systemone/") {
        return Some((0.0, 0.0));
    }
    if let Some(rest) = primary.strip_prefix("openai/") {
        let host = rest.split('/').next().unwrap_or_default();
        return is_loopback(host).then_some((0.0, 0.0));
    }
    let name = primary.strip_prefix("anthropic/")?;
    let price = match name {
        "claude-fable-5-2" | "claude-mythos-5-2" => (8.0, 40.0),
        "claude-fable-5-1" | "claude-mythos-5-1" | "claude-fable-5" => (10.0, 50.0),
        "claude-opus-5-5" => (4.0, 20.0),
        "claude-opus-5" | "claude-opus-4-8" | "claude-opus-4-7" | "claude-opus-4-6" => (5.0, 25.0),
        "claude-sonnet-5-5" | "claude-sonnet-5" => (2.0, 10.0),
        "claude-sonnet-4-6" => (3.0, 15.0),
        "claude-haiku-5-5" => (0.10, 0.50),
        "claude-haiku-4-5" => (1.0, 5.0),
        _ => return None,
    };
    Some(price)
}

/// Whether `authority` (`host[:port]`) names this machine.
fn is_loopback(authority: &str) -> bool {
    let host = match authority.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => authority.split(':').next().unwrap_or_default(),
    };
    host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(s: &str) -> ModelId {
        ModelId(s.to_owned())
    }

    #[test]
    fn known_unknown_and_local() {
        assert_eq!(
            price_per_mtok(&id("anthropic/claude-haiku-4-5")),
            Some((1.0, 5.0))
        );
        assert_eq!(price_per_mtok(&id("ollama/gemma4:e4b")), Some((0.0, 0.0)));
        assert_eq!(price_per_mtok(&id("anthropic/claude-unknown")), None);
        assert_eq!(price_per_mtok(&id("mock")), None);
        assert_eq!(
            price_per_mtok(&id("anthropic/claude-haiku-4-5+ollama/gemma4:e4b")),
            Some((1.0, 5.0)),
            "a chain is priced by its primary"
        );
    }

    #[test]
    fn openai_compatible_is_free_on_loopback_only() {
        for local in [
            "openai/localhost:8080/qwen3",
            "openai/127.0.0.1:8000/Qwen/Qwen3-8B",
            "openai/[::1]:8080/m",
        ] {
            assert_eq!(price_per_mtok(&id(local)), Some((0.0, 0.0)), "{local}");
        }
        assert_eq!(price_per_mtok(&id("openai/api.openai.com/gpt-x")), None);
        // A decision model is self-hosted wherever it runs.
        for decider in [
            "systemone/localhost:11434/d3@decide-v1",
            "systemone/gpu-box:11434/d3@decide-v1",
        ] {
            assert_eq!(price_per_mtok(&id(decider)), Some((0.0, 0.0)), "{decider}");
        }
        assert_eq!(price_per_mtok(&id("openai/vllm.internal:8000/m")), None);
    }
}
