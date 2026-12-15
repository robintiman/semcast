//! The semantic type registry — where `CREATE SEMANTIC TYPE` definitions live
//! for the session. Both the DDL dispatch (via [`SemcastRuntime`]) and the
//! marker UDFs' `return_field_from_args` reach it through a shared `Arc`.
//!
//! [`SemcastRuntime`]: crate::index::registry::SemcastRuntime

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use datafusion::error::DataFusionError;

use super::SemanticType;

/// What `CREATE SEMANTIC TYPE` does when the name is taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnExists {
    /// Plain `CREATE`: an error.
    #[default]
    Fail,
    /// `CREATE OR REPLACE`: the new definition wins.
    Replace,
    /// `IF NOT EXISTS`: the old definition stays.
    Skip,
}

/// Registered semantic types, keyed by lowercased name. Names are matched
/// case-insensitively (a `CAST(x AS MeetingFacts)` resolves `meetingfacts`).
#[derive(Debug, Default)]
pub struct TypeRegistry {
    types: Mutex<HashMap<String, Arc<SemanticType>>>,
    /// Held across a type statement: a replace defines, re-plans the views
    /// over the type and may roll back, and none of it may interleave.
    ddl: tokio::sync::Mutex<()>,
    /// Bumped by every change, so a statement planned against the types can
    /// tell whether they changed before it took effect.
    generation: std::sync::atomic::AtomicU64,
}

impl TypeRegistry {
    /// Serialize type DDL: hold this across a statement that defines or
    /// drops a type.
    pub async fn lock_ddl(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.ddl.lock().await
    }

    /// How many times the types have changed.
    pub fn generation(&self) -> u64 {
        self.generation.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Count a change the types' readers must plan again for: the views
    /// over a replaced type, swapped after the type itself changed.
    pub fn touch(&self) {
        self.changed();
    }

    fn changed(&self) {
        self.generation
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    /// Register a type. Re-registering an existing name is an error.
    pub fn register(&self, ty: SemanticType) -> crate::Result<()> {
        self.define(ty, OnExists::Fail).map(|_| ())
    }

    /// Register a type, doing `on_exists` if the name is taken; whether
    /// `ty` is now the definition.
    pub fn define(&self, ty: SemanticType, on_exists: OnExists) -> crate::Result<bool> {
        let key = ty.name.to_lowercase();
        let mut types = self.types.lock().expect("type registry poisoned");
        if types.contains_key(&key) {
            match on_exists {
                OnExists::Fail => {
                    return Err(crate::SemcastError::DataFusion(DataFusionError::Plan(
                        format!(
                            "semantic type {} is already defined; use CREATE OR REPLACE \
                             SEMANTIC TYPE to change it",
                            ty.name
                        ),
                    )));
                }
                OnExists::Skip => return Ok(false),
                OnExists::Replace => {}
            }
        }
        types.insert(key, Arc::new(ty));
        self.changed();
        Ok(true)
    }

    /// Remove the type registered under `name` (case-insensitive); whether
    /// there was one.
    pub fn unregister(&self, name: &str) -> bool {
        let removed = self
            .types
            .lock()
            .expect("type registry poisoned")
            .remove(&name.to_lowercase())
            .is_some();
        if removed {
            self.changed();
        }
        removed
    }

    /// The type registered under `name` (case-insensitive), if any.
    pub fn get(&self, name: &str) -> Option<Arc<SemanticType>> {
        self.types
            .lock()
            .expect("type registry poisoned")
            .get(&name.to_lowercase())
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ty(name: &str) -> SemanticType {
        SemanticType {
            name: name.to_owned(),
            version: "v1".to_owned(),
            fields: vec![],
            together: vec![],
        }
    }

    #[test]
    fn register_then_get_is_case_insensitive() {
        let registry = TypeRegistry::default();
        registry.register(ty("MeetingFacts")).unwrap();
        assert!(registry.get("meetingfacts").is_some());
        assert!(registry.get("MEETINGFACTS").is_some());
        assert!(registry.get("Other").is_none());
    }

    #[test]
    fn duplicate_registration_errors() {
        let registry = TypeRegistry::default();
        registry.register(ty("Facts")).unwrap();
        let err = registry.register(ty("facts")).unwrap_err();
        assert!(err.to_string().contains("already defined"), "got: {err}");
    }
}
