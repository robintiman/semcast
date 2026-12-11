//! SemIR — the semantic intermediate representation (redesign phase 2).
//!
//! Every semantic operator is, underneath, one question put to a model about
//! one piece of text: `ASK(input, instruction, type)`. `x MEANS 'p'` is
//! `ASK(x, 'p', BOOL)`; `CONFIDENCE(x MEANS 'p')` is the probability of that
//! same `ASK`; `CAST(x AS T)` is `ASK(x, synth(T), T)`, asked per generation
//! unit of `T` ([`typed_answer_key`]); `x RELEVANCE TO 'q'` is
//! `ASK(x, 'q', SCORE)`, a 0–1 score; naming a `MEANING OF` group is an
//! `ASK` of the group's members (`LABEL`); `sem_agg(x, 'i')` is
//! `ASK(group, 'i', TEXT)`, keyed by the group's members
//! ([`aggregate_answer_key`]); a semantic join's `a MEANS b [FOR 'p']` is
//! `ASK((a, b), 'p', BOOL)`, asked of the ordered pair ([`pair_answer_key`]).
//!
//! An [`Ask`] has two identities, and keeping them apart is the point:
//!
//! - its **question**, [`Ask::expr_id`]: the normalized instruction, the
//!   output type, the model and the prompt version, *not* the input. Two
//!   queries asking the same question, through any syntax and over any
//!   column, share an `expr_id`.
//! - each **answer**, a [`CacheKey`]: the question plus a digest of the text
//!   it was asked about. That is the row key of the verdict store, so the
//!   store is content-addressed: the same question about the same text is
//!   paid for once, whichever table the text came from.
//!
//! Both are durable — stored answers outlive the process — so, like
//! [`crate::index::doc_hash`], the normalization and the digests must never
//! change; golden tests pin them. The key layout is the one the store has
//! always used, so introducing SemIR invalidates only answers stored under a
//! condition that wasn't already normalized (stray or repeated whitespace):
//! those are asked once more, under the normalized key.

use datafusion::logical_expr::Expr;

use crate::cache::{CacheKey, stable_digest};
use crate::model::ModelId;

/// What an [`Ask`] answers with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd)]
pub enum AskType {
    /// Yes or no — `MEANS`.
    Bool,
    /// The fields of one generation unit of a semantic type — `CAST`. Each
    /// field is stored apart, under [`typed_answer_key`].
    Typed,
    /// A relevance score from 0 to 1 — `RELEVANCE TO`.
    Score,
    /// A short name for a group of documents — `MEANING OF`. Asked of the
    /// group, not one text ([`answer_key_of_digest`]).
    Label,
    /// Free text about a group of documents — `sem_agg`. Asked of the group
    /// ([`aggregate_answer_key`]).
    Text,
}

impl AskType {
    /// The answer kind as the store names it. Durable: it is part of every
    /// key; `"means"` and `"relevance"` are what yes/no verdicts and
    /// relevance scores have always been stored as.
    /// A typed answer is stored per field, under the field's own name; this
    /// names the kind in its [`question_id`] only.
    pub fn field(self) -> &'static str {
        match self {
            AskType::Bool => "means",
            AskType::Typed => "typed",
            AskType::Score => "relevance",
            AskType::Label => "label",
            AskType::Text => "text",
        }
    }
}

/// The identity of a question, independent of what it is asked about. See
/// the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExprId(pub u128);

impl std::fmt::Display for ExprId {
    /// The digest's first 8 bytes in hex — enough to tell questions apart in
    /// a plan.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // `stable_digest` reads its 16 bytes little-endian, so the first 8
        // are the low half, in little-endian order.
        for byte in (self.0 as u64).to_le_bytes() {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// One question to a model about one input: `ASK(input, instruction, type)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd)]
pub struct Ask {
    /// The text under scrutiny, as an expression over the plan's columns.
    pub input: Expr,
    /// The instruction, normalized ([`normalize_instruction`]).
    pub instruction: String,
    pub output: AskType,
}

impl Ask {
    /// An `ASK`, its instruction normalized on the way in, so every node
    /// built from it agrees on the question.
    pub fn new(input: Expr, instruction: &str, output: AskType) -> Self {
        Self {
            input,
            instruction: normalize_instruction(instruction),
            output,
        }
    }

    /// The question's identity under `model` and `prompt_version`.
    pub fn expr_id(&self, model: &ModelId, prompt_version: &str) -> ExprId {
        question_id(&self.instruction, self.output, model, prompt_version)
    }
}

/// [`Ask::expr_id`] without building an [`Ask`] — for the physical layer,
/// which holds the instruction and type but no longer the input expression.
///
/// A digest of exactly the [`CacheKey`] fields that name the question (every
/// field but the input), so the question id and the store's row keys are two
/// views of one layout. `instruction` must already be normalized
/// ([`normalize_instruction`]); it is not normalized again here, since keys
/// are built per row.
pub fn question_id(
    instruction: &str,
    output: AskType,
    model: &ModelId,
    prompt_version: &str,
) -> ExprId {
    debug_assert_eq!(normalize_instruction(instruction), instruction);
    ExprId(stable_digest(&[
        instruction.as_bytes(),
        output.field().as_bytes(),
        model.0.as_bytes(),
        prompt_version.as_bytes(),
    ]))
}

/// The question a stored answer answers, from its key's parts, as
/// `semcast_verdicts` lists it: [`question_id`] of the instruction and the
/// answer kind its field names (a probability answers its verdict's
/// question; any field but the known kinds is a typed one). Stored
/// instructions are taken as they are, normalized or not.
pub fn question_of(type_version: &str, field: &str, model: &str, prompt_version: &str) -> ExprId {
    let kind = match field.strip_suffix(".yes_probability").unwrap_or(field) {
        "means" => AskType::Bool,
        "relevance" => AskType::Score,
        "label" => AskType::Label,
        _ => AskType::Typed,
    };
    ExprId(stable_digest(&[
        type_version.as_bytes(),
        kind.field().as_bytes(),
        model.as_bytes(),
        prompt_version.as_bytes(),
    ]))
}

/// The store key for one answer: the question, plus a digest of the text it
/// was asked about. The same layout the store has always used, so stored
/// answers are found by every build. `instruction` must already be
/// normalized, as for [`question_id`].
pub fn answer_key(
    instruction: &str,
    output: AskType,
    input: &str,
    model: &ModelId,
    prompt_version: &str,
) -> CacheKey {
    answer_key_of_digest(
        instruction,
        output,
        stable_digest(&[input.as_bytes()]),
        model,
        prompt_version,
    )
}

/// Where the model's P("yes") for a yes/no answer is kept: the answer's own
/// key, another field. Durable, like every part of a key.
pub fn probability_key(answer: &CacheKey) -> CacheKey {
    CacheKey {
        field: format!("{}.yes_probability", answer.field),
        ..answer.clone()
    }
}

/// [`answer_key`] for an input that isn't one text — a group of documents —
/// given the digest that names it.
pub fn answer_key_of_digest(
    instruction: &str,
    output: AskType,
    input_digest: u128,
    model: &ModelId,
    prompt_version: &str,
) -> CacheKey {
    debug_assert_eq!(normalize_instruction(instruction), instruction);
    CacheKey {
        type_version: instruction.to_owned(),
        field: output.field().to_owned(),
        input_digest,
        model_id: model.clone(),
        prompt_version: prompt_version.to_owned(),
    }
}

/// The digest naming an ordered pair of texts — the input of a semantic
/// join's `ASK`. `left` is the `MEANS` left-hand side: `(a, b)` and `(b, a)`
/// are different questions. Durable, like every part of a key.
pub fn pair_digest(left: &str, right: &str) -> u128 {
    stable_digest(&[b"pair", left.as_bytes(), right.as_bytes()])
}

/// The store key for a semantic join's answer about one ordered pair:
/// [`answer_key_of_digest`] of [`pair_digest`], a yes/no answer. Durable.
pub fn pair_answer_key(
    instruction: &str,
    left: &str,
    right: &str,
    model: &ModelId,
    prompt_version: &str,
) -> CacheKey {
    answer_key_of_digest(
        instruction,
        AskType::Bool,
        pair_digest(left, right),
        model,
        prompt_version,
    )
}

/// The digest naming one text as an `ASK` input: what [`answer_key`] keys
/// it by, and a member of a group in [`members_digest`].
pub fn input_digest(input: &str) -> u128 {
    stable_digest(&[input.as_bytes()])
}

/// The digest naming a group by its members' digests ([`input_digest`]),
/// sorted first, so the order rows arrive in never matters. Duplicates
/// count: a group holding a text twice is not the group holding it once.
pub fn members_digest(members: &[u128]) -> u128 {
    let mut sorted = members.to_vec();
    sorted.sort_unstable();
    let bytes: Vec<[u8; 16]> = sorted.iter().map(|digest| digest.to_le_bytes()).collect();
    let parts: Vec<&[u8]> = bytes.iter().map(|b| b.as_slice()).collect();
    stable_digest(&parts)
}

/// The store key of a `sem_agg` answer, `ASK(group, instruction, TEXT)`: the
/// group named by [`members_digest`]. Durable, like every part of a key.
///
/// A whole group's answer (`part: None`, field `text`) is keyed by its
/// members only, not by how it was computed: one call or a map-reduce, under
/// whichever character budget, it answers the same question about the same
/// texts, so changing the budget re-asks nothing already answered.
///
/// A partial answer (`part: Some(budget)`) covers one packed part of a group
/// too big for one call, or a reduce over such parts. It is keyed apart
/// (field `text.partial.<budget>`), so it is never read as a whole group's
/// answer, and by the budget it was packed under, which also fixes where its
/// members were truncated: a part's text is only the same under the same
/// budget.
pub fn aggregate_answer_key(
    instruction: &str,
    members: u128,
    part: Option<usize>,
    model: &ModelId,
    prompt_version: &str,
) -> CacheKey {
    let key = answer_key_of_digest(instruction, AskType::Text, members, model, prompt_version);
    match part {
        Some(budget) => CacheKey {
            field: format!("{}.partial.{budget}", key.field),
            ..key
        },
        None => key,
    }
}

/// The instruction a typed `ASK` is keyed under: one generation unit of a
/// semantic type, as `<type>@<unit hash in hex>`. The unit hash covers its
/// fields' names, types and docs ([`crate::types::unit_hash`]), so editing
/// one field asks that unit again and leaves the others' answers valid.
/// Durable, like every part of a key.
pub fn typed_unit(type_name: &str, unit_hash: u128) -> String {
    format!("{type_name}@{unit_hash:x}")
}

/// The store key for one field of a typed answer, `ASK(x, synth(T), T)`
/// asked of one generation unit ([`typed_unit`]): the unit, the field's
/// name, a digest of the text, the model and the prompt version. The layout
/// extraction has always stored, so no store loses an answer.
pub fn typed_answer_key(
    unit: &str,
    field: &str,
    input: &str,
    model: &ModelId,
    prompt_version: &str,
) -> CacheKey {
    CacheKey {
        type_version: unit.to_owned(),
        field: field.to_owned(),
        input_digest: stable_digest(&[input.as_bytes()]),
        model_id: model.clone(),
        prompt_version: prompt_version.to_owned(),
    }
}

/// The instruction as the model is asked it and the store keys it: leading
/// and trailing whitespace removed, and every run of whitespace inside
/// (spaces, tabs, a line break in a long condition) made one space.
///
/// Whitespace only. Case, punctuation and wording can change what a model
/// answers, so normalizing them would merge questions that aren't the same.
/// Durable, like every part of a key: golden tests pin it.
pub fn normalize_instruction(instruction: &str) -> String {
    instruction.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ModelId {
        ModelId("ollama/gemma4:e4b".to_owned())
    }

    #[test]
    fn a_stored_answer_names_its_question() {
        let key = answer_key("angry", AskType::Bool, "text", &model(), "means-v2");
        let question = question_id("angry", AskType::Bool, &model(), "means-v2");
        assert_eq!(
            question_of(
                &key.type_version,
                &key.field,
                &key.model_id.0,
                &key.prompt_version
            ),
            question
        );
        let probability = probability_key(&key);
        assert_eq!(
            question_of(
                &probability.type_version,
                &probability.field,
                &key.model_id.0,
                "means-v2"
            ),
            question
        );
    }

    #[test]
    fn whitespace_is_the_only_thing_normalized() {
        assert_eq!(
            normalize_instruction("  the customer\tis\n  angry "),
            "the customer is angry"
        );
        assert_eq!(normalize_instruction("Is Angry?"), "Is Angry?");
        // Unicode whitespace too: a no-break space, an ideographic space.
        assert_eq!(
            normalize_instruction("is\u{a0}very\u{3000}angry"),
            "is very angry"
        );
        assert_eq!(normalize_instruction(""), "");
    }

    #[test]
    fn syntax_and_input_do_not_change_the_question() {
        let a = Ask::new(datafusion::prelude::col("body"), "is  angry", AskType::Bool);
        let b = Ask::new(datafusion::prelude::col("notes"), "is angry", AskType::Bool);
        assert_eq!(
            a.expr_id(&model(), "means-v2"),
            b.expr_id(&model(), "means-v2")
        );
        assert_ne!(
            a.expr_id(&model(), "means-v2"),
            a.expr_id(&model(), "means-v3"),
            "a new prompt is a new question"
        );
    }

    /// The question id and the answer key must never change: answers are
    /// stored under them and outlive the process.
    #[test]
    fn ids_match_golden_values() {
        let id = question_id("the customer is angry", AskType::Bool, &model(), "means-v2");
        assert_eq!(id, ExprId(GOLDEN_QUESTION));
        // The digest's first 8 bytes, in order.
        assert_eq!(id.to_string(), "6db19d6a27db9def");
        let key = answer_key(
            "the customer is angry",
            AskType::Bool,
            "I am furious",
            &model(),
            "means-v2",
        );
        assert_eq!(key.type_version, "the customer is angry");
        assert_eq!(key.field, "means");
        assert_eq!(key.input_digest, stable_digest(&[b"I am furious"]));
        assert_eq!(key.input_digest, GOLDEN_INPUT);
    }

    /// A pair's key must never change either: joins read stored answers.
    #[test]
    fn pair_key_matches_golden_shape() {
        let key = pair_answer_key(
            "A and B refer to the same entity",
            "Acme Inc",
            "ACME Corporation",
            &model(),
            "match-v1",
        );
        assert_eq!(key.type_version, "A and B refer to the same entity");
        assert_eq!(key.field, "means");
        assert_eq!(key.prompt_version, "match-v1");
        assert_eq!(
            key.input_digest,
            stable_digest(&[b"pair", b"Acme Inc", b"ACME Corporation"])
        );
        assert_eq!(key.input_digest, GOLDEN_PAIR);
        assert_ne!(
            key.input_digest,
            pair_digest("ACME Corporation", "Acme Inc"),
            "the pair is ordered"
        );
    }

    /// A `sem_agg` key names the group by its members, in any order.
    #[test]
    fn aggregate_keys_match_golden_shape() {
        let a = input_digest("late delivery");
        let b = input_digest("broken lid");
        assert_eq!(a, stable_digest(&[b"late delivery"]));
        assert_eq!(members_digest(&[a, b]), members_digest(&[b, a]));
        assert_ne!(members_digest(&[a, b]), members_digest(&[a, b, b]));
        let members = members_digest(&[a, b]);
        let expected = stable_digest(&[&a.min(b).to_le_bytes()[..], &a.max(b).to_le_bytes()[..]]);
        assert_eq!(members, expected);
        let key = aggregate_answer_key("top complaint", members, None, &model(), "agg-v1");
        assert_eq!(key.type_version, "top complaint");
        assert_eq!(key.field, "text");
        assert_eq!(key.input_digest, members);
        assert_eq!(key.prompt_version, "agg-v1");
        let partial =
            aggregate_answer_key("top complaint", members, Some(48_000), &model(), "agg-v1");
        assert_eq!(partial.field, "text.partial.48000");
        assert_eq!(partial.input_digest, members);
    }

    const GOLDEN_QUESTION: u128 = 25513797799744841332576056727838765421;
    const GOLDEN_INPUT: u128 = 7014386744396058049177024359173512010;
    const GOLDEN_PAIR: u128 = 46651577953619753508222714171348242706;
}
