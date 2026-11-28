//! Bounded in-memory A2A Task Ledger with explicit state machine transitions.
//!
//! Guarantees:
//! - Legal transitions only: `Submitted -> Working|Failed|Canceled`, `Working -> Completed|Failed|Canceled`.
//! - Terminal states (`Completed`, `Failed`, `Canceled`) reject all further transitions.
//! - Memory strictly bounded to `max_tasks` via deterministic oldest-terminal-first FIFO eviction.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::clock::Clock;
use crate::error::BridgeError;

/// Default maximum number of tasks retained in memory.
pub const DEFAULT_MAX_TASKS: usize = 1024;
/// Bounded extra headroom reserved exclusively for concurrently in-flight (non-terminal) tasks
/// so active tasks are never evicted mid-execution under burst load.
const MAX_INFLIGHT_HEADROOM: usize = 64;

/// Google A2A task lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskState {
    Submitted,
    Working,
    Completed,
    Failed,
    Canceled,
}

impl TaskState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Submitted => "submitted",
            Self::Working => "working",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Canceled => "canceled",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Canceled)
    }
}

/// Pure state-transition validator.
pub fn can_transition(from: TaskState, to: TaskState) -> bool {
    matches!(
        (from, to),
        (TaskState::Submitted, TaskState::Working)
            | (TaskState::Submitted, TaskState::Failed)
            | (TaskState::Submitted, TaskState::Canceled)
            | (TaskState::Working, TaskState::Completed)
            | (TaskState::Working, TaskState::Failed)
            | (TaskState::Working, TaskState::Canceled)
    )
}

/// One recorded state transition event in a task's history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskStatusEvent {
    pub state: TaskState,
    pub timestamp: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// A2A output artifact returned on task completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskArtifact {
    pub name: String,
    pub index: usize,
    pub parts: Vec<Value>,
}

/// Full persisted task record inside the in-memory ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub id: String,
    #[serde(rename = "contextId", skip_serializing_if = "Option::is_none")]
    pub context_id: Option<String>,
    pub skill: String,
    pub state: TaskState,
    pub created_at: String,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_message: Option<String>,
    pub artifacts: Vec<TaskArtifact>,
    pub history: Vec<TaskStatusEvent>,
}

impl TaskRecord {
    /// Serializes this record into a standard Google A2A `Task` JSON object.
    pub fn to_a2a_json(&self, history_limit: Option<usize>) -> Value {
        let history_slice: &[TaskStatusEvent] = match history_limit {
            Some(limit) if limit < self.history.len() => {
                &self.history[self.history.len() - limit..]
            }
            _ => &self.history,
        };
        let status_msg = self.status_message.as_ref().map(|m| {
            json!({
                "role": "agent",
                "parts": [
                    { "kind": "text", "type": "text", "text": m }
                ]
            })
        });
        let mut obj = json!({
            "kind": "task",
            "id": self.id,
            "status": {
                "state": self.state.as_str(),
                "timestamp": self.updated_at,
                "message": status_msg
            },
            "artifacts": self.artifacts,
            "history": history_slice,
            "metadata": {
                "skill": self.skill,
                "createdAt": self.created_at
            }
        });
        if let Some(ctx) = &self.context_id {
            if let Some(map) = obj.as_object_mut() {
                map.insert("contextId".to_string(), json!(ctx));
                map.insert("sessionId".to_string(), json!(ctx));
            }
        }
        obj
    }
}

#[derive(Debug)]
struct LedgerInner {
    tasks: HashMap<String, TaskRecord>,
    order: VecDeque<String>,
    max_tasks: usize,
    next_seq: u64,
    evicted_count: u64,
}

/// Thread-safe bounded A2A task ledger.
pub struct TaskLedger {
    inner: Mutex<LedgerInner>,
    clock: Arc<dyn Clock>,
}

impl TaskLedger {
    pub fn new(max_tasks: usize, clock: Arc<dyn Clock>) -> Self {
        Self {
            inner: Mutex::new(LedgerInner {
                tasks: HashMap::new(),
                order: VecDeque::new(),
                max_tasks: max_tasks.max(1),
                next_seq: 1,
                evicted_count: 0,
            }),
            clock,
        }
    }

    pub fn capacity(&self) -> usize {
        self.lock_inner().map(|g| g.max_tasks).unwrap_or(0)
    }

    pub fn len(&self) -> usize {
        self.lock_inner().map(|g| g.tasks.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn evicted_count(&self) -> u64 {
        self.lock_inner().map(|g| g.evicted_count).unwrap_or(0)
    }

    /// Creates a new task in `Submitted` state, evicting the oldest entry if at capacity.
    pub fn create_submitted(
        &self,
        requested_id: Option<String>,
        context_id: Option<String>,
        skill: String,
    ) -> Result<TaskRecord, BridgeError> {
        let now = self.clock.now_rfc3339();
        let mut guard = self.lock_inner()?;
        let id = match requested_id {
            Some(s) if !s.trim().is_empty() => {
                if guard.tasks.contains_key(&s) {
                    return Err(BridgeError::InvalidInput(format!("duplicate task id: {s}")));
                }
                s
            }
            _ => {
                let seq = guard.next_seq;
                guard.next_seq = guard.next_seq.saturating_add(1);
                format!("task-{seq:06}")
            }
        };

        let target = guard.max_tasks.saturating_sub(1);
        evict_terminal_until(&mut guard, target, None);
        let hard_cap = guard.max_tasks.saturating_add(MAX_INFLIGHT_HEADROOM);
        if guard.tasks.len() >= hard_cap {
            return Err(BridgeError::Protocol(
                "task ledger saturated with active in-flight tasks".to_string(),
            ));
        }

        let record = TaskRecord {
            id: id.clone(),
            context_id,
            skill,
            state: TaskState::Submitted,
            created_at: now.clone(),
            updated_at: now.clone(),
            status_message: Some("Task accepted".to_string()),
            artifacts: Vec::new(),
            history: vec![TaskStatusEvent {
                state: TaskState::Submitted,
                timestamp: now,
                message: Some("Task accepted".to_string()),
            }],
        };
        guard.tasks.insert(id.clone(), record.clone());
        guard.order.push_back(id);
        Ok(record)
    }

    /// Transitions an existing task to `next_state`, recording an audit history entry.
    pub fn transition(
        &self,
        id: &str,
        next_state: TaskState,
        message: Option<String>,
        artifacts: Option<Vec<TaskArtifact>>,
    ) -> Result<TaskRecord, BridgeError> {
        let now = self.clock.now_rfc3339();
        let mut guard = self.lock_inner()?;
        let record = guard
            .tasks
            .get_mut(id)
            .ok_or_else(|| BridgeError::TaskNotFound(id.to_string()))?;

        if !can_transition(record.state, next_state) {
            return Err(BridgeError::InvalidStateTransition {
                from: record.state.as_str().to_string(),
                to: next_state.as_str().to_string(),
            });
        }

        record.state = next_state;
        record.updated_at = now.clone();
        record.status_message = message.clone();
        if let Some(arts) = artifacts {
            record.artifacts = arts;
        }
        record.history.push(TaskStatusEvent {
            state: next_state,
            timestamp: now,
            message,
        });
        let updated = record.clone();
        if next_state.is_terminal() {
            let limit = guard.max_tasks;
            evict_terminal_until(&mut guard, limit, Some(id));
        }
        Ok(updated)
    }

    /// Fetches a snapshot of a task by ID.
    pub fn get(&self, id: &str) -> Result<TaskRecord, BridgeError> {
        let guard = self.lock_inner()?;
        guard
            .tasks
            .get(id)
            .cloned()
            .ok_or_else(|| BridgeError::TaskNotFound(id.to_string()))
    }

    fn lock_inner(&self) -> Result<std::sync::MutexGuard<'_, LedgerInner>, BridgeError> {
        self.inner
            .lock()
            .map_err(|_| BridgeError::Protocol("task ledger lock poisoned".to_string()))
    }
}

fn evict_terminal_until(inner: &mut LedgerInner, target_len: usize, protect_id: Option<&str>) {
    while inner.tasks.len() > target_len {
        let terminal_pos = inner.order.iter().position(|id| {
            if protect_id == Some(id.as_str()) {
                return false;
            }
            inner
                .tasks
                .get(id)
                .is_some_and(|task| task.state.is_terminal())
        });
        match terminal_pos.and_then(|pos| inner.order.remove(pos)) {
            Some(id) => {
                if inner.tasks.remove(&id).is_some() {
                    inner.evicted_count = inner.evicted_count.saturating_add(1);
                }
            }
            None => break,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::clock::FakeClock;

    #[test]
    fn enforces_valid_and_rejects_illegal_transitions() {
        let clock = Arc::new(FakeClock::new(1_000));
        let ledger = TaskLedger::new(8, clock.clone());
        let t = ledger
            .create_submitted(Some("t-1".into()), None, "diff_words".into())
            .unwrap();
        assert_eq!(t.state, TaskState::Submitted);

        clock.advance_ms(10);
        let t = ledger
            .transition("t-1", TaskState::Working, Some("running".into()), None)
            .unwrap();
        assert_eq!(t.state, TaskState::Working);

        clock.advance_ms(20);
        let t = ledger
            .transition(
                "t-1",
                TaskState::Completed,
                Some("done".into()),
                Some(vec![]),
            )
            .unwrap();
        assert_eq!(t.state, TaskState::Completed);
        assert_eq!(t.history.len(), 3);

        // Terminal task cannot transition again.
        let err = ledger
            .transition("t-1", TaskState::Failed, Some("late error".into()), None)
            .unwrap_err();
        assert!(matches!(err, BridgeError::InvalidStateTransition { .. }));
    }

    #[test]
    fn bounded_capacity_evicts_oldest_terminal_task_first() {
        let clock = Arc::new(FakeClock::new(10_000));
        let ledger = TaskLedger::new(2, clock);

        ledger
            .create_submitted(Some("t-active".into()), None, "diff_words".into())
            .unwrap();
        ledger
            .transition("t-active", TaskState::Working, None, None)
            .unwrap();

        ledger
            .create_submitted(Some("t-done".into()), None, "diff_words".into())
            .unwrap();
        ledger
            .transition("t-done", TaskState::Working, None, None)
            .unwrap();
        ledger
            .transition("t-done", TaskState::Completed, None, Some(vec![]))
            .unwrap();

        // Inserting a 3rd task into a capacity-2 ledger evicts t-done (terminal), keeping t-active.
        ledger
            .create_submitted(Some("t-new".into()), None, "evaluate_edit".into())
            .unwrap();

        assert_eq!(ledger.len(), 2);
        assert_eq!(ledger.evicted_count(), 1);
        assert!(ledger.get("t-done").is_err());
        assert!(ledger.get("t-active").is_ok());
        assert!(ledger.get("t-new").is_ok());
    }

    #[test]
    fn inflight_burst_never_evicts_active_tasks_and_trims_on_completion() {
        let clock = Arc::new(FakeClock::new(20_000));
        let ledger = TaskLedger::new(2, clock);

        // Start 4 concurrent tasks exceeding max_tasks=2; none should be evicted mid-flight.
        for i in 0..4 {
            let id = format!("burst-{i}");
            ledger
                .create_submitted(Some(id.clone()), None, "diff_words".into())
                .unwrap();
            ledger
                .transition(&id, TaskState::Working, None, None)
                .unwrap();
        }
        assert_eq!(ledger.len(), 4);
        assert_eq!(ledger.evicted_count(), 0);

        // Complete all 4 tasks; ledger should succeed on every transition and trim back to 2.
        for i in 0..4 {
            let id = format!("burst-{i}");
            ledger
                .transition(&id, TaskState::Completed, None, Some(vec![]))
                .unwrap();
        }
        assert_eq!(ledger.len(), 2);
        assert_eq!(ledger.evicted_count(), 2);
    }
}
