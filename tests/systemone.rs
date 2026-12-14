//! `SystemOneProvider` against a canned `/v1/systemone` server on a local
//! port: the questions it sends for each kind of decision, how it reads the
//! answers back into each request's own contract, and how it reads a long
//! text in windows. Offline.

use std::sync::{Arc, Mutex};

use semcast::model::{
    CompletionRequest, DECISION_PROMPT_VERSION, Decision, ModelProvider, SystemOneProvider,
    means_question, relevance_question,
};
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

/// A server answering each request with `handler`; returns its root URL
/// and the log of requests.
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
    (format!("http://{addr}"), seen)
}

/// Answers every question: P(yes) `p` for each `noul`, level 2 of 4 for
/// each `score` — whichever questions the request asked.
fn answering(p: f64) -> impl Fn(&Seen) -> (u16, Value) + Send + Sync + 'static {
    move |seen: &Seen| {
        let answers: serde_json::Map<String, Value> = seen.body["questions"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, question)| {
                let answer = match question["type"].as_str().unwrap() {
                    "noul" => json!({ "type": "noul", "noul": p }),
                    _ => json!({ "type": "score", "score": 2.0 }),
                };
                (key.clone(), answer)
            })
            .collect();
        (
            200,
            json!({ "answers": answers, "usage": { "input_tokens": 50, "output_tokens": 0 } }),
        )
    }
}

fn request(input: &str, decision: Option<Decision>) -> CompletionRequest {
    CompletionRequest {
        system: "the chat prompt, which a decision model never reads".to_owned(),
        input: input.to_owned(),
        max_tokens: 8,
        schema: None,
        logprobs: true,
        decision,
    }
}

fn yes_no(question: &str) -> Option<Decision> {
    Some(Decision::YesNo {
        question: question.to_owned(),
    })
}

#[tokio::test]
async fn a_yes_no_question_is_one_noul_answered_as_a_verdict() {
    let (url, seen) = serve(answering(0.8)).await;
    let provider = SystemOneProvider::new(&url, "d3").unwrap();
    let question = means_question("the customer is angry", false);
    let answer = provider
        .complete(vec![request("I want a refund NOW", yes_no(&question))])
        .await
        .remove(0)
        .unwrap();
    assert_eq!(answer.text, "yes");
    assert_eq!(answer.yes_probability, Some(0.8));
    assert_eq!(answer.input_tokens, 50);
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0].path, "/v1/systemone");
    assert_eq!(seen[0].header("content-type"), Some("application/json"));
    assert_eq!(
        seen[0].body,
        json!({
            "model": "d3",
            "state": "I want a refund NOW",
            "questions": { "q0": { "type": "noul", "instructions": question } },
        })
    );
}

#[tokio::test]
async fn a_low_probability_is_a_no() {
    let (url, _) = serve(answering(0.2)).await;
    let provider = SystemOneProvider::new(&url, "d3").unwrap();
    let answer = provider
        .complete(vec![request("fine, thanks", yes_no("angry?"))])
        .await
        .remove(0)
        .unwrap();
    assert_eq!(answer.text, "no");
    assert_eq!(answer.yes_probability, Some(0.2));
}

#[tokio::test]
async fn named_questions_go_in_one_call_and_answer_as_one_object() {
    let (url, seen) = serve(answering(0.9)).await;
    let provider = SystemOneProvider::new(&url, "d3").unwrap();
    let fields = Decision::YesNoFields(vec![
        ("c0".to_owned(), "angry?".to_owned()),
        ("c1".to_owned(), "asks for a refund?".to_owned()),
    ]);
    let answer = provider
        .complete(vec![request("text", Some(fields))])
        .await
        .remove(0)
        .unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&answer.text).unwrap(),
        json!({ "c0": true, "c1": true })
    );
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "one call for both questions");
    assert_eq!(seen[0].body["questions"].as_object().unwrap().len(), 2);
}

#[tokio::test]
async fn a_scale_is_scored_by_its_expected_level() {
    let (url, seen) = serve(answering(0.5)).await;
    let provider = SystemOneProvider::new(&url, "d3").unwrap();
    let answer = provider
        .complete(vec![request(
            "doc",
            Some(relevance_question("offline sync", false)),
        )])
        .await
        .remove(0)
        .unwrap();
    // Level 2 of 0..=3.
    let score = serde_json::from_str::<Value>(&answer.text).unwrap()["score"]
        .as_f64()
        .unwrap();
    assert!((score - 2.0 / 3.0).abs() < 1e-9, "{score}");
    let seen = seen.lock().unwrap();
    let question = &seen[0].body["questions"]["q0"];
    assert_eq!(question["type"], "score");
    assert_eq!(question["criteria"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn a_long_text_is_read_in_windows_and_any_window_decides() {
    // Only the window holding the needle says yes.
    let (url, seen) = serve(|seen: &Seen| {
        let p = if seen.body["state"].as_str().unwrap().contains("NEEDLE") {
            0.95
        } else {
            0.05
        };
        answering(p)(seen)
    })
    .await;
    let provider = SystemOneProvider::new(&url, "d3")
        .unwrap()
        .with_max_state_bytes(4096);
    let text = "filler words here. ".repeat(1000) + "NEEDLE";
    let answer = provider
        .complete(vec![request(&text, yes_no("needle?"))])
        .await
        .remove(0)
        .unwrap();
    assert_eq!(answer.text, "yes");
    assert_eq!(answer.yes_probability, Some(0.95));
    let seen = seen.lock().unwrap();
    assert!(seen.len() > 1, "one call per window");
    assert!(
        seen.iter()
            .all(|s| s.body["state"].as_str().unwrap().len() <= 4096)
    );
    assert_eq!(answer.input_tokens, 50 * seen.len());
}

#[tokio::test]
async fn an_open_question_is_refused_without_a_call() {
    let (url, seen) = serve(answering(0.5)).await;
    let provider = SystemOneProvider::new(&url, "d3").unwrap();
    let error = provider
        .complete(vec![request("text", None)])
        .await
        .remove(0)
        .unwrap_err();
    assert!(error.to_string().contains("decision model"), "{error}");
    assert!(seen.lock().unwrap().is_empty());
    assert!(!provider.embeds());
}

#[tokio::test]
async fn a_refusal_fails_the_row() {
    let (url, _) = serve(|_: &Seen| {
        (
            400,
            json!({ "error": "text and schema must not exceed 64 KiB" }),
        )
    })
    .await;
    let provider = SystemOneProvider::new(&url, "d3").unwrap();
    let error = provider
        .complete(vec![request("text", yes_no("q?"))])
        .await
        .remove(0)
        .unwrap_err();
    assert!(error.to_string().contains("64 KiB"), "{error}");
}

#[test]
fn the_id_versions_the_wording() {
    let id = SystemOneProvider::new("http://127.0.0.1:8080/v1", "span-02")
        .unwrap()
        .id();
    assert_eq!(
        id.0,
        format!("systemone/127.0.0.1:8080/span-02@{DECISION_PROMPT_VERSION}")
    );
}
