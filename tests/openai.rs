//! `OpenAiProvider` against a canned OpenAI-compatible server on a local
//! port: what it sends (auth, sampling, logprobs, schemas) and how it reads
//! what comes back (verdicts, probabilities, typed JSON, embeddings, cut-off
//! answers, refused parameters). Offline.

use std::sync::{Arc, Mutex};

use semcast::model::{CompletionRequest, ModelProvider, OpenAiProvider};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// One request the server saw.
#[derive(Debug, Clone)]
struct Seen {
    path: String,
    headers: Vec<(String, String)>,
    body: Value,
}

impl Seen {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

type Handler = dyn Fn(&Seen) -> (u16, Value) + Send + Sync;

/// A server answering each request with `handler`; returns its `/v1` base
/// URL and the log of requests.
async fn serve(
    handler: impl Fn(&Seen) -> (u16, Value) + Send + Sync + 'static,
) -> (String, Arc<Mutex<Vec<Seen>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let handler: Arc<Handler> = Arc::new(handler);
    let log = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                return;
            };
            let handler = Arc::clone(&handler);
            let log = Arc::clone(&log);
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut chunk = [0u8; 8192];
                let head_end = loop {
                    let n = socket.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                    if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break at + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let mut lines = head.split("\r\n");
                let path = lines.next().unwrap().split(' ').nth(1).unwrap().to_owned();
                let headers: Vec<(String, String)> = lines
                    .filter_map(|l| l.split_once(": "))
                    .map(|(k, v)| (k.to_owned(), v.to_owned()))
                    .collect();
                let length: usize = headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                    .map(|(_, v)| v.parse().unwrap())
                    .unwrap_or(0);
                while buf.len() < head_end + length {
                    let n = socket.read(&mut chunk).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&chunk[..n]);
                }
                let body = serde_json::from_slice(&buf[head_end..head_end + length])
                    .unwrap_or(Value::Null);
                let seen = Seen {
                    path,
                    headers,
                    body,
                };
                let (status, reply) = handler(&seen);
                log.lock().unwrap().push(seen);
                let reply = reply.to_string();
                let response = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\n\
                     content-length: {}\r\nconnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                socket.shutdown().await.ok();
            });
        }
    });
    (format!("http://{addr}/v1"), seen)
}

fn chat(content: &str) -> Value {
    json!({
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 1},
    })
}

fn request(input: &str) -> CompletionRequest {
    CompletionRequest {
        system: "Answer yes or no.".to_owned(),
        input: input.to_owned(),
        max_tokens: 8,
        schema: None,
        logprobs: false,
        decision: None,
    }
}

fn openai_error(param: &str, message: &str) -> Value {
    json!({"error": {"message": message, "type": "invalid_request_error",
                     "param": param, "code": "unsupported_parameter"}})
}

#[tokio::test]
async fn sends_a_greedy_unthinking_bearer_request_and_reads_the_verdict() {
    let (url, seen) = serve(|_| (200, chat("yes"))).await;
    let provider = OpenAiProvider::new(&url, "gpt-test")
        .unwrap()
        .with_api_key("sk-test");

    let out = provider.complete(vec![request("the sky is blue")]).await;
    let completion = out.into_iter().next().unwrap().unwrap();
    assert_eq!(completion.text, "yes");
    assert_eq!(completion.input_tokens, 20);
    assert_eq!(completion.output_tokens, 1);
    assert_eq!(completion.yes_probability, None);

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    let req = &seen[0];
    assert_eq!(req.path, "/v1/chat/completions");
    assert_eq!(req.header("authorization"), Some("Bearer sk-test"));
    assert_eq!(req.body["model"], "gpt-test");
    assert_eq!(req.body["temperature"], 0);
    assert_eq!(req.body["max_completion_tokens"], 8);
    assert_eq!(req.body["reasoning_effort"], "none");
    assert_eq!(req.body["chat_template_kwargs"]["enable_thinking"], false);
    assert_eq!(req.body["messages"][0]["content"], "Answer yes or no.");
    assert_eq!(req.body["messages"][1]["content"], "the sky is blue");
    assert!(req.body.get("logprobs").is_none());
    assert!(req.body.get("response_format").is_none());
}

#[tokio::test]
async fn azure_style_key_goes_in_its_own_header() {
    let (url, seen) = serve(|_| (200, chat("no"))).await;
    let provider = OpenAiProvider::new(&url, "dep")
        .unwrap()
        .with_api_key("az-key")
        .with_auth_header("api-key");
    provider.complete(vec![request("x")]).await[0]
        .as_ref()
        .unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0].header("api-key"), Some("az-key"));
    assert_eq!(seen[0].header("authorization"), None);
}

#[tokio::test]
async fn logprobs_become_a_yes_probability() {
    let (url, seen) = serve(|_| {
        (
            200,
            json!({
                "choices": [{
                    "message": {"role": "assistant", "content": "Yes"},
                    "finish_reason": "stop",
                    "logprobs": {"content": [{
                        "token": "Yes", "logprob": -0.1, "bytes": [89, 101, 115],
                        "top_logprobs": [
                            {"token": "Yes", "logprob": -0.1, "bytes": []},
                            {"token": "No", "logprob": -2.4, "bytes": []},
                            {"token": "yes", "logprob": -4.0, "bytes": []},
                        ],
                    }]},
                }],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1},
            }),
        )
    })
    .await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let mut req = request("x");
    req.logprobs = true;
    let completion = provider.complete(vec![req]).await.remove(0).unwrap();
    let p = completion.yes_probability.expect("a probability");
    let expected =
        ((-0.1f64).exp() + (-4.0f64).exp()) / ((-0.1f64).exp() + (-4.0f64).exp() + (-2.4f64).exp());
    assert!((f64::from(p) - expected).abs() < 1e-5, "{p} vs {expected}");

    let seen = seen.lock().unwrap();
    assert_eq!(seen[0].body["logprobs"], true);
    assert_eq!(seen[0].body["top_logprobs"], 5);
    assert_eq!(seen[0].header("authorization"), None, "no key, no header");
}

#[tokio::test]
async fn a_schema_is_sent_strict_and_its_json_returned() {
    let (url, seen) = serve(|_| (200, chat(r#"{"score": 0.8}"#))).await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let schema = json!({
        "type": "object",
        "properties": {"score": {"type": "number"}},
        "required": ["score"],
        "additionalProperties": false,
    });
    let mut req = request("x");
    req.schema = Some(schema.clone());
    let completion = provider.complete(vec![req]).await.remove(0).unwrap();
    let parsed: Value = serde_json::from_str(&completion.text).unwrap();
    assert_eq!(parsed["score"], 0.8);

    let seen = seen.lock().unwrap();
    let format = &seen[0].body["response_format"];
    assert_eq!(format["type"], "json_schema");
    assert_eq!(format["json_schema"]["strict"], true);
    assert_eq!(format["json_schema"]["schema"], schema);
    assert!(format["json_schema"]["name"].is_string());
}

#[tokio::test]
async fn a_refused_strict_schema_is_sent_loose() {
    let (url, seen) = serve(|seen| {
        if seen.body["response_format"]["json_schema"]["strict"] == true {
            (
                400,
                openai_error("response_format", "Invalid schema for response_format"),
            )
        } else {
            (200, chat(r#"{"label": "x"}"#))
        }
    })
    .await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let mut req = request("x");
    req.schema = Some(json!({"type": "object"}));
    let completion = provider.complete(vec![req]).await.remove(0).unwrap();
    assert_eq!(completion.text, r#"{"label": "x"}"#);
    assert_eq!(seen.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn refused_logprobs_cost_the_probability_not_the_row_and_are_remembered() {
    let (url, seen) = serve(|seen| {
        if seen.body.get("logprobs").is_some() {
            (
                400,
                openai_error(
                    "logprobs",
                    "logprobs are not supported with reasoning models",
                ),
            )
        } else {
            (200, chat("yes"))
        }
    })
    .await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let mut req = request("x");
    req.logprobs = true;

    let first = provider
        .complete(vec![req.clone()])
        .await
        .remove(0)
        .unwrap();
    assert_eq!(first.text, "yes");
    assert_eq!(first.yes_probability, None);
    assert_eq!(seen.lock().unwrap().len(), 2, "one refusal, one answer");

    let second = provider.complete(vec![req]).await.remove(0).unwrap();
    assert_eq!(second.yes_probability, None);
    assert_eq!(
        seen.lock().unwrap().len(),
        3,
        "the refusal is remembered: no second try with logprobs"
    );
}

#[tokio::test]
async fn refused_parameters_step_down_one_at_a_time() {
    // An OpenAI reasoning-model lookalike: no temperature, `minimal` effort
    // only, no chat_template_kwargs, no max_completion_tokens.
    let (url, seen) = serve(|seen| {
        let b = &seen.body;
        if b.get("temperature").is_some() {
            return (400, openai_error("temperature", "Unsupported value: 'temperature' does not support 0 with this model."));
        }
        if b["reasoning_effort"] == "none" {
            return (400, openai_error("reasoning_effort", "Unsupported value: 'reasoning_effort' does not support 'none' with this model."));
        }
        if b.get("chat_template_kwargs").is_some() {
            return (400, json!({"error": {"message": "Unrecognized request argument supplied: chat_template_kwargs"}}));
        }
        if b.get("max_completion_tokens").is_some() {
            return (400, json!({"error": {"message": "Unknown parameter: 'max_completion_tokens'."}}));
        }
        (200, chat("no"))
    })
    .await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let completion = provider
        .complete(vec![request("x")])
        .await
        .remove(0)
        .unwrap();
    assert_eq!(completion.text, "no");
    {
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 5);
        let last = &seen[4].body;
        assert_eq!(last["reasoning_effort"], "minimal");
        assert_eq!(last["max_tokens"], 8);
        assert!(last.get("temperature").is_none());
    }
    provider
        .complete(vec![request("y")])
        .await
        .remove(0)
        .unwrap();
    assert_eq!(seen.lock().unwrap().len(), 6, "every step remembered");
}

#[tokio::test]
async fn a_prompt_too_long_fails_its_row_without_asking_again() {
    let (url, seen) = serve(|_| {
        (
            400,
            json!({"object": "error", "message": "This model's maximum context length is 4096 tokens. However, you requested 9000 tokens (8992 in the messages, 8 in the completion). 'max_completion_tokens' is too large.", "type": "BadRequestError", "param": null, "code": 400}),
        )
    })
    .await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let out = provider.complete(vec![request("long")]).await;
    let error = out[0].as_ref().unwrap_err().to_string();
    assert!(error.contains("400"), "{error}");
    assert_eq!(seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn an_answer_cut_at_a_length_limit_fails_unless_it_is_a_verdict_at_its_cap() {
    let (url, _) = serve(|seen| {
        let input = seen.body["messages"][1]["content"].as_str().unwrap();
        let (content, tokens) = match input {
            // A reasoning model spent the budget thinking.
            "thinking" => (Value::Null, 8),
            // The context ran out before the cap.
            "context" => (json!("ye"), 3),
            // A verdict that kept talking to its cap: its first word stands.
            _ => (json!("Yes, because the"), 8),
        };
        (
            200,
            json!({"choices": [{"message": {"role": "assistant", "content": content},
                                "finish_reason": "length"}],
                   "usage": {"prompt_tokens": 5, "completion_tokens": tokens}}),
        )
    })
    .await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let mut typed = request("typed");
    typed.schema = Some(json!({"type": "object"}));
    let out = provider
        .complete(vec![
            request("thinking"),
            request("context"),
            request("verdict"),
            typed,
        ])
        .await;
    assert!(out[0].is_err());
    assert!(out[1].is_err());
    assert_eq!(out[2].as_ref().unwrap().text, "Yes, because the");
    assert!(out[3].is_err(), "cut-off JSON is not used");
}

#[tokio::test]
async fn a_verdict_at_a_length_limit_without_usage_is_kept() {
    // Some servers report no usage: "stopped short of its cap" is unknown,
    // and must not fail every verdict that reached it.
    let (url, _) = serve(|_| {
        (
            200,
            json!({"choices": [{"message": {"role": "assistant", "content": "Yes, because"},
                                "finish_reason": "length"}]}),
        )
    })
    .await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let out = provider.complete(vec![request("verdict")]).await;
    assert_eq!(out[0].as_ref().unwrap().text, "Yes, because");
}

#[tokio::test]
async fn embeddings_are_batched_and_ordered_by_index() {
    let (url, seen) = serve(|seen| {
        assert_eq!(seen.path, "/v1/embeddings");
        let inputs = seen.body["input"].as_array().unwrap();
        // Out of order on purpose: outputs must follow inputs.
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .rev()
            .map(|(i, text)| {
                let n: f32 = text.as_str().unwrap().parse().unwrap();
                json!({"object": "embedding", "index": i, "embedding": [n, 1.0]})
            })
            .collect();
        (200, json!({"object": "list", "data": data, "model": "e"}))
    })
    .await;
    let provider = OpenAiProvider::new(&url, "chat")
        .unwrap()
        .with_embed_model("emb");
    let texts: Vec<String> = (0..200).map(|i| i.to_string()).collect();
    let vectors = provider.embed(texts).await.unwrap();
    assert_eq!(vectors.len(), 200);
    for (i, v) in vectors.iter().enumerate() {
        assert_eq!(v, &vec![i as f32, 1.0]);
    }
    let queries = provider.embed_queries(vec!["7".to_owned()]).await.unwrap();
    assert_eq!(queries, vec![vec![7.0, 1.0]]);

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 3, "128 + 72, then the query");
    assert_eq!(seen[0].body["model"], "emb");
    assert_eq!(seen[0].body["input"].as_array().unwrap().len(), 128);
    assert_eq!(seen[0].body["encoding_format"], "float");
}

#[tokio::test]
async fn means_filter_end_to_end() {
    let (url, seen) = serve(|seen| {
        let input = seen.body["messages"][1]["content"].as_str().unwrap_or("");
        (
            200,
            chat(if input.contains("offline sync") {
                "yes"
            } else {
                "no"
            }),
        )
    })
    .await;
    let provider = OpenAiProvider::new(&url, "m").unwrap();
    let ctx = semcast::semcast_context(Arc::new(provider));
    ctx.sql(
        "CREATE TABLE meetings AS SELECT * FROM (VALUES
             (1, 'we agreed to ship offline sync in the third quarter'),
             (2, 'status round about the cafeteria menu, nothing else')
         ) AS t(meeting_id, transcript)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let batches = semcast::sql(
        &ctx,
        "SELECT meeting_id FROM meetings WHERE transcript MEANS 'discussed offline sync'",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    assert_eq!(rows, 1);
    assert_eq!(seen.lock().unwrap().len(), 2, "one call per row");
}
