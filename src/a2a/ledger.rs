//! Bounded in-memory A2A Task Ledger with explicit state machine transitions.
//!
//! Guarantees:
//! - Legal transitions only: `Submitted -> Working|Failed|Canceled`, `Working -> Completed|Failed|Canceled`.
//! - Terminal states (`Completed`, `Failed`, `Canceled`) reject all further transitions.
//! - Memory bounded to `max_tasks` (plus `MAX_INFLIGHT_HEADROOM` = 64 active surge slots, then `BridgeError::Protocol`) via deterministic oldest-terminal-first FIFO eviction.
//! - Each starting execution gets a **ledger-lifetime** monotonically increasing `exec_gen`
//!   (`global_gen`), never a per-record counter. A stale completion from an older worker is
//!   rejected with [`BridgeError::StaleGeneration`]; because generation numbers are never reused,
//!   an ABA race on a re-registered/evicted task ID cannot succeed.
//! - Auto-generated task IDs are 128-bit unpredictable values sampled directly from the OS
//!   CSPRNG (`getrandom`), never predictable sequences or `RandomState` hashes. Explicit
//!   caller-supplied IDs never advance or influence that namespace.
//! - A [`WorkingGuard`] RAII guard marks a `Working` task `Failed` if its worker unwinds/panics.
//!   The guard only disarms *after* a successful terminal transition, and creation/non-fallback
//!   transitions reserve [`FALLBACK_RESERVE_BYTES`] inside [`MAX_TASK_BYTES`] and
//!   [`MAX_LEDGER_BYTES`] so a short `Failed` fallback can always succeed even under memory cap.
//! - Optional per-task owner IDs and bearer capability tokens are verified with a constant-time
//!   comparison; anonymous tasks (no owner, no token) remain accessible as before. Cancellation
//!   verifies credentials, records the terminal transition, and sets the cooperative flag under a
//!   single ledger lock.
//! - Total estimated record memory is re-checked (with `checked`/`saturating` arithmetic) against
//!   [`MAX_LEDGER_BYTES`] on **every** state transition, not only at record creation.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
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
/// Upper bound on the estimated in-memory size of a single task record.
pub const MAX_TASK_BYTES: usize = 8 * 1024 * 1024;
/// Upper bound on the estimated in-memory size of the whole ledger.
pub const MAX_LEDGER_BYTES: usize = 64 * 1024 * 1024;
/// Budget headroom withheld from non-fallback writes so a terminal `Failed` fallback
/// (including `WorkingGuard::drop`) can always record its audit event within both ceilings.
const FALLBACK_RESERVE_BYTES: usize = 1024;
/// Maximum UTF-8 byte length kept for a bounded fallback failure message.
const FALLBACK_MSG_MAX_BYTES: usize = 200;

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

    /// True for tasks that are currently executing and must never be evicted.
    pub fn is_active(self) -> bool {
        matches!(self, Self::Submitted | Self::Working)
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
///
/// Serialized into the A2A `history` array as a real `Message` object (`kind`, `messageId`,
/// `role`, `parts`) via [`TaskStatusEvent::to_a2a_message`]; the transition `state` and
/// `timestamp` are carried in the message's `metadata` rather than masquerading as message fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskStatusEvent {
    pub state: TaskState,
    /// Stable A2A `messageId` for this history message (e.g. `msg-000001`).
    #[serde(rename = "messageId", default)]
    pub message_id: String,
    pub timestamp: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

impl TaskStatusEvent {
    /// Default human-readable text for a state when the transition carried no message.
    fn default_text(state: TaskState) -> &'static str {
        match state {
            TaskState::Submitted => "Task accepted",
            TaskState::Working => "Task working",
            TaskState::Completed => "Task completed",
            TaskState::Failed => "Task failed",
            TaskState::Canceled => "Task canceled",
        }
    }

    /// Renders this transition as a schema-conforming A2A `Message` object.
    pub fn to_a2a_message(&self, task_id: &str) -> Value {
        let text = self
            .message
            .clone()
            .unwrap_or_else(|| Self::default_text(self.state).to_string());
        json!({
            "kind": "message",
            "messageId": self.message_id,
            "role": "agent",
            "taskId": task_id,
            "parts": [
                { "kind": "text", "type": "text", "text": text }
            ],
            "metadata": {
                "state": self.state.as_str(),
                "timestamp": self.timestamp
            }
        })
    }
}

/// A2A output artifact returned on task completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskArtifact {
    /// Stable A2A `artifactId`.
    #[serde(rename = "artifactId", default)]
    pub artifact_id: String,
    pub name: String,
    pub index: usize,
    pub parts: Vec<Value>,
}

impl TaskArtifact {
    /// Builds an artifact with an auto-generated `artifactId` derived from its index.
    pub fn new(name: String, index: usize, parts: Vec<Value>) -> Self {
        Self {
            artifact_id: format!("artifact-{:06}", index + 1),
            name,
            index,
            parts,
        }
    }
}

/// Full persisted task record inside the in-memory ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskRecord {
    pub id: String,
    #[serde(rename = "contextId", skip_serializing_if = "Option::is_none")]
    pub context_id: Option<String>,
    pub skill: String,
    pub state: TaskState,
    /// Ledger-lifetime monotonic execution generation, assigned from a global counter every time
    /// the task enters `Working`. A completion tagged with an older generation is rejected as
    /// stale; because numbers are never reused, an evicted-then-recreated task ID cannot be
    /// completed by a stale worker (no ABA race).
    #[serde(rename = "execGen", default)]
    pub exec_gen: u64,
    /// Optional caller-supplied owner ID; `None` means the task is anonymous.
    #[serde(rename = "ownerId", skip_serializing_if = "Option::is_none")]
    pub owner_id: Option<String>,
    /// Optional bearer capability token; `None` means no token check is applied.
    #[serde(rename = "authToken", skip_serializing_if = "Option::is_none")]
    pub auth_token: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_message: Option<String>,
    pub artifacts: Vec<TaskArtifact>,
    pub history: Vec<TaskStatusEvent>,
}

impl TaskRecord {
    /// Serializes this record into a standard Google A2A `Task` JSON object.
    ///
    /// Every `history` entry is emitted as a valid A2A `Message` (`kind`/`messageId`/`role`/
    /// `parts`), never as an ad-hoc status object.
    pub fn to_a2a_json(&self, history_limit: Option<usize>) -> Value {
        let history_slice: &[TaskStatusEvent] = match history_limit {
            Some(limit) if limit < self.history.len() => {
                &self.history[self.history.len() - limit..]
            }
            _ => &self.history,
        };
        let history_json: Vec<Value> = history_slice
            .iter()
            .map(|ev| ev.to_a2a_message(&self.id))
            .collect();
        let status_msg = self.status_message.as_ref().map(|m| {
            json!({
                "kind": "message",
                "messageId": self
                    .history
                    .last()
                    .map(|h| h.message_id.as_str())
                    .unwrap_or("msg-000000"),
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
            "history": history_json,
            "metadata": {
                "skill": self.skill,
                "createdAt": self.created_at,
                "execGen": self.exec_gen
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

    /// Whether the task is anonymous (no owner ID attached).
    pub fn is_anonymous(&self) -> bool {
        self.owner_id.is_none() && self.auth_token.is_none()
    }
}

/// Compares two capability tokens in constant time with respect to their contents.
///
/// The comparison length is `max(a.len(), b.len())`; differing lengths are folded into the
/// mismatch accumulator so no early exit reveals a prefix match. Byte slices are compared
/// with a `0` pad so short inputs never index out of bounds.
pub fn constant_time_token_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut diff = a.len() ^ b.len();
    let len = a.len().max(b.len());
    for i in 0..len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

/// Shared cooperative-cancellation slot for one task execution generation.
///
/// The slot is replaced (fresh `false` flag) whenever the task enters `Working`, so a flag read
/// by an in-flight worker belongs to exactly one generation.
#[derive(Debug)]
struct CancelSlot {
    flag: Arc<AtomicBool>,
}

#[derive(Debug)]
struct LedgerInner {
    tasks: HashMap<String, TaskRecord>,
    order: VecDeque<String>,
    cancels: HashMap<String, CancelSlot>,
    max_tasks: usize,
    /// Ledger-lifetime generation counter: every `Working` entry takes a fresh value from here,
    /// so generations are never reused across eviction/re-registration (no ABA race).
    global_gen: u64,
    message_seq: u64,
    evicted_count: u64,
    total_bytes: usize,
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
                cancels: HashMap::new(),
                max_tasks: max_tasks.max(1),
                global_gen: 0,
                message_seq: 0,
                evicted_count: 0,
                total_bytes: 0,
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

    /// Estimated total in-memory size of all retained task records.
    pub fn estimated_bytes(&self) -> usize {
        self.lock_inner().map(|g| g.total_bytes).unwrap_or(0)
    }

    /// Creates a new anonymous task in `Submitted` state with an auto-generated ID.
    pub fn create_submitted(
        &self,
        requested_id: Option<String>,
        context_id: Option<String>,
        skill: String,
    ) -> Result<TaskRecord, BridgeError> {
        self.create_owned(requested_id, context_id, skill, None, None)
    }

    /// Creates a new task in `Submitted` state, evicting the oldest terminal entry if at capacity.
    ///
    /// Auto-generated IDs are 128-bit unpredictable values sampled directly from the OS
    /// CSPRNG (`getrandom`), never sequential integers; explicit caller-supplied IDs live in a
    /// separate namespace and can never steer auto-ID generation.
    pub fn create_owned(
        &self,
        requested_id: Option<String>,
        context_id: Option<String>,
        skill: String,
        owner_id: Option<String>,
        auth_token: Option<String>,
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
            _ => next_auto_id(&mut guard)?,
        };

        let target = guard.max_tasks.saturating_sub(1);
        evict_terminal_until(&mut guard, target, None);
        let hard_cap = guard.max_tasks.saturating_add(MAX_INFLIGHT_HEADROOM);
        if guard.tasks.len() >= hard_cap {
            return Err(BridgeError::Protocol(
                "task ledger saturated with active in-flight tasks".to_string(),
            ));
        }

        guard.message_seq = guard.message_seq.checked_add(1).ok_or_else(|| {
            BridgeError::Protocol("task message sequence space exhausted".to_string())
        })?;
        let message_id = format!("msg-{:06}", guard.message_seq);
        let record = TaskRecord {
            id: id.clone(),
            context_id,
            skill,
            state: TaskState::Submitted,
            exec_gen: 0,
            owner_id,
            auth_token,
            created_at: now.clone(),
            updated_at: now.clone(),
            status_message: Some("Task accepted".to_string()),
            artifacts: Vec::new(),
            history: vec![TaskStatusEvent {
                state: TaskState::Submitted,
                message_id,
                timestamp: now,
                message: Some("Task accepted".to_string()),
            }],
        };

        let record_bytes = estimate_record_bytes(&record);
        let task_cap = MAX_TASK_BYTES.saturating_sub(FALLBACK_RESERVE_BYTES);
        if record_bytes > task_cap {
            return Err(BridgeError::PayloadTooLarge {
                limit: task_cap,
                actual: record_bytes,
            });
        }
        // Reserve fallback headroom on creation so a later `Failed` transition cannot fail on cap.
        let ledger_cap = MAX_LEDGER_BYTES.saturating_sub(FALLBACK_RESERVE_BYTES);
        let mut projected = guard.total_bytes.saturating_add(record_bytes);
        while projected > ledger_cap {
            match evict_one_terminal(&mut guard, None) {
                Some(removed) => projected = projected.saturating_sub(removed),
                None => {
                    return Err(BridgeError::PayloadTooLarge {
                        limit: ledger_cap,
                        actual: projected,
                    })
                }
            }
        }

        guard.total_bytes = projected;
        guard.tasks.insert(id.clone(), record.clone());
        guard.order.push_back(id.clone());
        guard.cancels.insert(
            id,
            CancelSlot {
                flag: Arc::new(AtomicBool::new(false)),
            },
        );
        Ok(record)
    }

    /// Atomically creates a task, transitions it into `Working`, arms a generation-bound
    /// [`WorkingGuard`], and allocates its cooperative cancellation flag in one lock acquisition.
    ///
    /// Eliminates the multi-step race window where another caller could observe or mutate an
    /// intermediate `Submitted` record before execution starts.
    pub fn start_owned_task(
        &self,
        requested_id: Option<String>,
        context_id: Option<String>,
        skill: String,
        owner_id: Option<String>,
        auth_token: Option<String>,
    ) -> Result<(TaskRecord, WorkingGuard<'_>, Arc<AtomicBool>), BridgeError> {
        let now = self.clock.now_rfc3339();
        let mut guard = self.lock_inner()?;
        let id = match requested_id {
            Some(s) if !s.trim().is_empty() => {
                if guard.tasks.contains_key(&s) {
                    return Err(BridgeError::InvalidInput(format!("duplicate task id: {s}")));
                }
                s
            }
            _ => next_auto_id(&mut guard)?,
        };

        let target = guard.max_tasks.saturating_sub(1);
        evict_terminal_until(&mut guard, target, None);
        let hard_cap = guard.max_tasks.saturating_add(MAX_INFLIGHT_HEADROOM);
        if guard.tasks.len() >= hard_cap {
            return Err(BridgeError::Protocol(
                "task ledger saturated with active in-flight tasks".to_string(),
            ));
        }

        let seq1 = guard.message_seq.checked_add(1).ok_or_else(|| {
            BridgeError::Protocol("task message sequence space exhausted".to_string())
        })?;
        let seq2 = seq1.checked_add(1).ok_or_else(|| {
            BridgeError::Protocol("task message sequence space exhausted".to_string())
        })?;
        let new_gen = guard
            .global_gen
            .checked_add(1)
            .ok_or_else(|| BridgeError::Protocol("execution generation exhausted".to_string()))?;

        let record = TaskRecord {
            id: id.clone(),
            context_id,
            skill,
            state: TaskState::Working,
            exec_gen: new_gen,
            owner_id,
            auth_token,
            created_at: now.clone(),
            updated_at: now.clone(),
            status_message: None,
            artifacts: Vec::new(),
            history: vec![
                TaskStatusEvent {
                    state: TaskState::Submitted,
                    message_id: format!("msg-{seq1:06}"),
                    timestamp: now.clone(),
                    message: Some("Task accepted".to_string()),
                },
                TaskStatusEvent {
                    state: TaskState::Working,
                    message_id: format!("msg-{seq2:06}"),
                    timestamp: now,
                    message: None,
                },
            ],
        };

        let record_bytes = estimate_record_bytes(&record);
        let task_cap = MAX_TASK_BYTES.saturating_sub(FALLBACK_RESERVE_BYTES);
        if record_bytes > task_cap {
            return Err(BridgeError::PayloadTooLarge {
                limit: task_cap,
                actual: record_bytes,
            });
        }
        let ledger_cap = MAX_LEDGER_BYTES.saturating_sub(FALLBACK_RESERVE_BYTES);
        let mut projected = guard.total_bytes.saturating_add(record_bytes);
        while projected > ledger_cap {
            match evict_one_terminal(&mut guard, None) {
                Some(removed) => projected = projected.saturating_sub(removed),
                None => {
                    return Err(BridgeError::PayloadTooLarge {
                        limit: ledger_cap,
                        actual: projected,
                    })
                }
            }
        }

        let flag = Arc::new(AtomicBool::new(false));
        guard.message_seq = seq2;
        guard.global_gen = new_gen;
        guard.total_bytes = projected;
        guard.tasks.insert(id.clone(), record.clone());
        guard.order.push_back(id.clone());
        guard.cancels.insert(
            id.clone(),
            CancelSlot {
                flag: Arc::clone(&flag),
            },
        );
        let work_guard = WorkingGuard {
            ledger: self,
            id,
            exec_gen: new_gen,
            armed: true,
        };
        Ok((record, work_guard, flag))
    }

    /// Transitions an existing task to `next_state`, recording an audit history entry.
    ///
    /// Entering `Working` increments `exec_gen`, representing a fresh execution generation.
    pub fn transition(
        &self,
        id: &str,
        next_state: TaskState,
        message: Option<String>,
        artifacts: Option<Vec<TaskArtifact>>,
    ) -> Result<TaskRecord, BridgeError> {
        self.transition_with_gen(id, None, next_state, message, artifacts)
    }

    /// Transitions a task, optionally requiring an exact execution generation.
    ///
    /// Passing `Some(expected_gen)` rejects stale completions from older worker executions with
    /// [`BridgeError::StaleGeneration`]. Entering `Working` takes a fresh **ledger-lifetime**
    /// generation (never `record.exec_gen + 1`, which would be reusable after an eviction) and
    /// resets the cooperative cancellation flag for the new generation.
    ///
    /// Both the per-record and the total-ledger byte budgets are re-validated on every transition;
    /// a rejected transition leaves the stored record byte-for-byte unchanged.
    pub fn transition_with_gen(
        &self,
        id: &str,
        expected_gen: Option<u64>,
        next_state: TaskState,
        message: Option<String>,
        artifacts: Option<Vec<TaskArtifact>>,
    ) -> Result<TaskRecord, BridgeError> {
        let now = self.clock.now_rfc3339();
        let mut guard = self.lock_inner()?;
        transition_locked(
            &mut guard,
            &now,
            id,
            expected_gen,
            next_state,
            message,
            artifacts,
            false,
        )
    }

    /// Starts a task: transitions `Submitted -> Working`, returning the new execution generation.
    pub fn start(&self, id: &str) -> Result<TaskRecord, BridgeError> {
        self.transition(id, TaskState::Working, None, None)
    }

    /// Fetches a snapshot of a task by ID (no ownership check; used internally).
    pub fn get(&self, id: &str) -> Result<TaskRecord, BridgeError> {
        let guard = self.lock_inner()?;
        guard
            .tasks
            .get(id)
            .cloned()
            .ok_or_else(|| BridgeError::TaskNotFound(id.to_string()))
    }

    /// Fetches a task after verifying the caller's owner ID and bearer token.
    ///
    /// Anonymous records (no `owner_id` and no `auth_token`) remain readable by anyone.
    /// When the record has an `owner_id`, the caller must supply the same owner; when it has an
    /// `auth_token`, the caller must supply a matching token.
    pub fn get_authorized(
        &self,
        id: &str,
        owner_id: Option<&str>,
        auth_token: Option<&str>,
    ) -> Result<TaskRecord, BridgeError> {
        let record = self.get(id)?;
        authorize_record(&record, owner_id, auth_token)?;
        Ok(record)
    }

    /// Starts cooperative cancellation for a task and transitions it to `Canceled`.
    ///
    /// Authorization, the terminal transition, and setting the cooperative flag all happen under
    /// the **single** ledger lock, so no cancel can interleave with eviction/re-registration of the
    /// same task ID. The transition commits first under the lock and the cooperative flag is set
    /// before releasing the lock so workers observing [`TaskLedger::cancel_flag`] abort promptly.
    pub fn cancel(
        &self,
        id: &str,
        owner_id: Option<&str>,
        auth_token: Option<&str>,
    ) -> Result<TaskRecord, BridgeError> {
        let now = self.clock.now_rfc3339();
        let mut guard = self.lock_inner()?;
        let record = guard
            .tasks
            .get(id)
            .ok_or_else(|| BridgeError::TaskNotFound(id.to_string()))?;
        authorize_record(record, owner_id, auth_token)?;
        if !can_transition(record.state, TaskState::Canceled) {
            return Err(BridgeError::InvalidStateTransition {
                from: record.state.as_str().to_string(),
                to: TaskState::Canceled.as_str().to_string(),
            });
        }
        let gen = record.exec_gen;
        let updated = transition_locked(
            &mut guard,
            &now,
            id,
            Some(gen),
            TaskState::Canceled,
            Some("Canceled by client".to_string()),
            None,
            true,
        )?;
        // Set the cooperative flag only after the transition to `Canceled` commits under the lock.
        if let Some(slot) = guard.cancels.get(id) {
            slot.flag.store(true, Ordering::SeqCst);
        }
        Ok(updated)
    }

    /// Returns the cooperative cancellation flag for the task's current execution generation.
    ///
    /// Worker loops should check this flag between iterations and abort early when it is set.
    pub fn cancel_flag(&self, id: &str) -> Result<Arc<AtomicBool>, BridgeError> {
        let guard = self.lock_inner()?;
        guard
            .cancels
            .get(id)
            .map(|slot| Arc::clone(&slot.flag))
            .ok_or_else(|| BridgeError::TaskNotFound(id.to_string()))
    }

    /// Returns `true` if cancellation has been requested for the task.
    pub fn is_canceled(&self, id: &str) -> bool {
        self.cancel_flag(id)
            .map(|f| f.load(Ordering::SeqCst))
            .unwrap_or(false)
    }

    /// Creates an RAII worker guard for a task currently in [`TaskState::Working`].
    ///
    /// Refuses non-`Working` records (including `Submitted` at `exec_gen = 0`) so a stale guard
    /// can never share generation `0` across an eviction/re-registration boundary (`R5-P2-01`).
    ///
    /// If the returned guard is dropped without [`WorkingGuard::complete`] or
    /// [`WorkingGuard::fail`] being called (e.g. the worker thread panics), the task is marked
    /// `Failed` instead of being stranded in `Working`.
    pub fn working_guard(&self, id: &str) -> Result<WorkingGuard<'_>, BridgeError> {
        let guard = self.lock_inner()?;
        let record = guard
            .tasks
            .get(id)
            .ok_or_else(|| BridgeError::TaskNotFound(id.to_string()))?;
        if record.state != TaskState::Working {
            return Err(BridgeError::InvalidStateTransition {
                from: record.state.as_str().to_string(),
                to: TaskState::Working.as_str().to_string(),
            });
        }
        Ok(WorkingGuard {
            ledger: self,
            id: record.id.clone(),
            exec_gen: record.exec_gen,
            armed: true,
        })
    }

    fn lock_inner(&self) -> Result<std::sync::MutexGuard<'_, LedgerInner>, BridgeError> {
        self.inner
            .lock()
            .map_err(|_| BridgeError::Protocol("task ledger lock poisoned".to_string()))
    }
}

/// RAII guard ensuring a `Working` task is marked `Failed` when its worker unwinds.
pub struct WorkingGuard<'a> {
    ledger: &'a TaskLedger,
    id: String,
    exec_gen: u64,
    armed: bool,
}

impl WorkingGuard<'_> {
    /// Execution generation this guard is bound to.
    pub fn exec_gen(&self) -> u64 {
        self.exec_gen
    }

    fn finish_with_lock(
        &mut self,
        next_state: TaskState,
        message: Option<String>,
        artifacts: Option<Vec<TaskArtifact>>,
        is_fallback: bool,
        owner_id: Option<&str>,
        auth_token: Option<&str>,
    ) -> Result<TaskRecord, BridgeError> {
        let now = self.ledger.clock.now_rfc3339();
        let mut guard = self.ledger.lock_inner()?;
        {
            let record = match guard.tasks.get(&self.id) {
                Some(r) => r,
                None => {
                    self.armed = false;
                    return Err(BridgeError::TaskNotFound(self.id.clone()));
                }
            };
            if record.exec_gen != self.exec_gen {
                self.armed = false;
                return Err(BridgeError::StaleGeneration {
                    expected: self.exec_gen,
                    actual: record.exec_gen,
                });
            }
            if let Err(err) = authorize_record(record, owner_id, auth_token) {
                self.armed = false;
                return Err(err);
            }
        }
        match transition_locked(
            &mut guard,
            &now,
            &self.id,
            Some(self.exec_gen),
            next_state,
            message,
            artifacts,
            is_fallback,
        ) {
            Ok(updated) => {
                self.armed = false;
                Ok(updated)
            }
            Err(BridgeError::InvalidStateTransition { .. }) => {
                let record = guard
                    .tasks
                    .get(&self.id)
                    .ok_or_else(|| BridgeError::TaskNotFound(self.id.clone()))?;
                if record.exec_gen != self.exec_gen {
                    self.armed = false;
                    return Err(BridgeError::StaleGeneration {
                        expected: self.exec_gen,
                        actual: record.exec_gen,
                    });
                }
                if let Err(err) = authorize_record(record, owner_id, auth_token) {
                    self.armed = false;
                    return Err(err);
                }
                self.armed = false;
                Ok(record.clone())
            }
            Err(err @ BridgeError::StaleGeneration { .. })
            | Err(err @ BridgeError::TaskNotFound(_))
            | Err(err @ BridgeError::Unauthorized(_)) => {
                self.armed = false;
                Err(err)
            }
            Err(err) => {
                if is_fallback {
                    self.armed = false;
                }
                Err(err)
            }
        }
    }

    /// Marks the task `Completed` for this exact execution generation.
    ///
    /// If `tasks/cancel` raced on this **same** generation and owner, returns that `Canceled`
    /// snapshot; stale generations or another owner's replacement record are rejected without leak.
    pub fn complete_or_canceled(
        mut self,
        artifacts: Option<Vec<TaskArtifact>>,
        owner_id: Option<&str>,
        auth_token: Option<&str>,
    ) -> Result<TaskRecord, BridgeError> {
        self.finish_with_lock(
            TaskState::Completed,
            Some("Completed".to_string()),
            artifacts,
            false,
            owner_id,
            auth_token,
        )
    }

    /// Marks the task `Failed` with bounded fallback reserve; returns `Canceled` if canceled first.
    pub fn fail_or_canceled(
        mut self,
        message: String,
        owner_id: Option<&str>,
        auth_token: Option<&str>,
    ) -> Result<TaskRecord, BridgeError> {
        let bounded_msg = clamp_fallback_message(&message);
        self.finish_with_lock(
            TaskState::Failed,
            Some(bounded_msg),
            None,
            true,
            owner_id,
            auth_token,
        )
    }

    /// Marks the task `Completed`; the guard is disarmed only if the transition succeeded.
    ///
    /// If the transition is rejected (e.g. `PayloadTooLarge` for an oversized artifact), the guard
    /// stays armed, so dropping it records a terminal `Failed` instead of stranding the record in
    /// `Working`.
    pub fn complete(
        mut self,
        artifacts: Option<Vec<TaskArtifact>>,
    ) -> Result<TaskRecord, BridgeError> {
        let result = self.ledger.transition_with_gen(
            &self.id,
            Some(self.exec_gen),
            TaskState::Completed,
            Some("Completed".to_string()),
            artifacts,
        );
        if result.is_ok() {
            self.armed = false;
        }
        result
    }

    /// Marks the task `Failed`; the guard is disarmed only if the transition succeeded.
    pub fn fail(mut self, message: String) -> Result<TaskRecord, BridgeError> {
        let now = self.ledger.clock.now_rfc3339();
        let bounded_msg = clamp_fallback_message(&message);
        let result = {
            let mut guard = self.ledger.lock_inner()?;
            transition_locked(
                &mut guard,
                &now,
                &self.id,
                Some(self.exec_gen),
                TaskState::Failed,
                Some(bounded_msg),
                None,
                true,
            )
        };
        if result.is_ok() {
            self.armed = false;
        }
        result
    }

    /// Disarms the guard without transitioning (e.g. the task was already canceled elsewhere).
    pub fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for WorkingGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let now = self.ledger.clock.now_rfc3339();
        if let Ok(mut guard) = self.ledger.lock_inner() {
            let _ = transition_locked(
                &mut guard,
                &now,
                &self.id,
                Some(self.exec_gen),
                TaskState::Failed,
                Some("worker thread aborted or panicked".to_string()),
                None,
                true,
            );
        }
    }
}

fn authorize_record(
    record: &TaskRecord,
    owner_id: Option<&str>,
    auth_token: Option<&str>,
) -> Result<(), BridgeError> {
    if let Some(expected) = &record.owner_id {
        let matches = owner_id.is_some_and(|given| constant_time_token_eq(given, expected));
        if !matches {
            return Err(BridgeError::Unauthorized(format!(
                "task '{}' is owned by another caller",
                record.id
            )));
        }
    }
    if let Some(expected) = &record.auth_token {
        let matches = auth_token.is_some_and(|given| constant_time_token_eq(given, expected));
        if !matches {
            return Err(BridgeError::Unauthorized(format!(
                "invalid capability token for task '{}'",
                record.id
            )));
        }
    }
    Ok(())
}

fn clamp_fallback_message(msg: &str) -> String {
    if msg.len() <= FALLBACK_MSG_MAX_BYTES {
        return msg.to_string();
    }
    let mut end = FALLBACK_MSG_MAX_BYTES;
    while end > 0 && !msg.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...", &msg[..end])
}

/// Core transition implementation; callers must already hold the ledger lock.
///
/// When `is_fallback` is `false`, [`FALLBACK_RESERVE_BYTES`] is withheld from [`MAX_TASK_BYTES`]
/// and [`MAX_LEDGER_BYTES`] so subsequent bounded fallback `Failed` recording can never be blocked
/// by byte budgets.
#[allow(clippy::too_many_arguments)]
fn transition_locked(
    guard: &mut LedgerInner,
    now: &str,
    id: &str,
    expected_gen: Option<u64>,
    next_state: TaskState,
    message: Option<String>,
    artifacts: Option<Vec<TaskArtifact>>,
    is_fallback: bool,
) -> Result<TaskRecord, BridgeError> {
    let record = guard
        .tasks
        .get(id)
        .ok_or_else(|| BridgeError::TaskNotFound(id.to_string()))?;

    if let Some(expected) = expected_gen {
        if record.exec_gen != expected {
            return Err(BridgeError::StaleGeneration {
                expected,
                actual: record.exec_gen,
            });
        }
    }

    if !can_transition(record.state, next_state) {
        return Err(BridgeError::InvalidStateTransition {
            from: record.state.as_str().to_string(),
            to: next_state.as_str().to_string(),
        });
    }

    let old_bytes = estimate_record_bytes(record);
    let new_gen = if next_state == TaskState::Working {
        guard
            .global_gen
            .checked_add(1)
            .ok_or_else(|| BridgeError::Protocol("execution generation exhausted".to_string()))?
    } else {
        record.exec_gen
    };

    // Build the updated record on a clone first so oversized results are rejected atomically.
    let mut updated = record.clone();
    let next_message_seq = guard.message_seq.checked_add(1).ok_or_else(|| {
        BridgeError::Protocol("task message sequence space exhausted".to_string())
    })?;
    let message_id = format!("msg-{:06}", next_message_seq);
    updated.state = next_state;
    updated.exec_gen = new_gen;
    updated.updated_at = now.to_string();
    updated.status_message = message.clone();
    if let Some(arts) = artifacts {
        updated.artifacts = arts;
    }
    updated.history.push(TaskStatusEvent {
        state: next_state,
        message_id,
        timestamp: now.to_string(),
        message,
    });
    let task_cap = if is_fallback {
        MAX_TASK_BYTES
    } else {
        MAX_TASK_BYTES.saturating_sub(FALLBACK_RESERVE_BYTES)
    };
    let ledger_cap = if is_fallback {
        MAX_LEDGER_BYTES
    } else {
        MAX_LEDGER_BYTES.saturating_sub(FALLBACK_RESERVE_BYTES)
    };
    let new_bytes = estimate_record_bytes(&updated);
    if new_bytes > task_cap {
        return Err(BridgeError::PayloadTooLarge {
            limit: task_cap,
            actual: new_bytes,
        });
    }
    // P1-05: re-check the TOTAL ledger byte budget on every transition, not just at creation.
    // Evict other terminal records (never this one) until the post-transition total fits.
    let mut projected = guard
        .total_bytes
        .saturating_sub(old_bytes)
        .saturating_add(new_bytes);
    while projected > ledger_cap {
        match evict_one_terminal(guard, Some(id)) {
            Some(removed) => projected = projected.saturating_sub(removed),
            None => {
                return Err(BridgeError::PayloadTooLarge {
                    limit: ledger_cap,
                    actual: projected,
                })
            }
        }
    }
    guard.message_seq = next_message_seq;
    guard.total_bytes = projected;
    if next_state == TaskState::Working {
        guard.global_gen = new_gen;
        // Fresh execution generation: reset cooperative cancellation.
        guard.cancels.insert(
            id.to_string(),
            CancelSlot {
                flag: Arc::new(AtomicBool::new(false)),
            },
        );
    }
    if let Some(slot) = guard.tasks.get_mut(id) {
        *slot = updated;
    }
    if next_state == TaskState::Canceled {
        if let Some(slot) = guard.cancels.get(id) {
            slot.flag.store(true, Ordering::SeqCst);
        }
    }
    let updated = guard
        .tasks
        .get(id)
        .cloned()
        .ok_or_else(|| BridgeError::TaskNotFound(id.to_string()))?;
    if next_state.is_terminal() {
        let limit = guard.max_tasks;
        evict_terminal_until(guard, limit, Some(id));
    }
    Ok(updated)
}

/// Derives an unguessable auto-generated task ID using 128 bits of OS CSPRNG entropy.
///
/// Sampled directly from the OS cryptographically secure pseudorandom number generator via
/// `getrandom`, rendered as 32 lowercase hex digits. Explicit caller-supplied IDs live in a
/// separate namespace and can never steer or collide with auto-generated IDs.
fn next_auto_id(inner: &mut LedgerInner) -> Result<String, BridgeError> {
    for _ in 0..8 {
        let candidate = auto_id_bytes()?;
        if !inner.tasks.contains_key(&candidate) {
            return Ok(candidate);
        }
    }
    // 8 consecutive 128-bit CSPRNG collisions are cryptographically implausible; fail closed.
    Err(BridgeError::Protocol(
        "could not allocate a unique task id".to_string(),
    ))
}

fn auto_id_bytes() -> Result<String, BridgeError> {
    let mut bytes = [0u8; 16];
    getrandom::getrandom(&mut bytes).map_err(|e| {
        BridgeError::Protocol(format!("OS CSPRNG unavailable for task id allocation: {e}"))
    })?;
    let mut hex = String::with_capacity(5 + 32);
    hex.push_str("task-");
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

fn estimate_record_bytes(record: &TaskRecord) -> usize {
    let mut n = record.id.len()
        + record.skill.len()
        + record.context_id.as_deref().map_or(0, str::len)
        + record.owner_id.as_deref().map_or(0, str::len)
        + record.auth_token.as_deref().map_or(0, str::len)
        + record.status_message.as_deref().map_or(0, str::len)
        + record.created_at.len()
        + record.updated_at.len()
        + 128;
    for artifact in &record.artifacts {
        n += artifact.name.len() + artifact.artifact_id.len() + 32;
        for part in &artifact.parts {
            n += serde_json::to_string(part).map_or(64, |s| s.len());
        }
    }
    for event in &record.history {
        n += event.message_id.len()
            + event.timestamp.len()
            + event.message.as_deref().map_or(0, str::len)
            + 24;
    }
    n
}

fn evict_terminal_until(inner: &mut LedgerInner, target_len: usize, protect_id: Option<&str>) {
    while inner.tasks.len() > target_len {
        if evict_one_terminal(inner, protect_id).is_none() {
            break;
        }
    }
}

/// Evicts the oldest terminal, non-protected task, returning the released byte estimate.
///
/// Returns `None` when no terminal record can be evicted.
fn evict_one_terminal(inner: &mut LedgerInner, protect_id: Option<&str>) -> Option<usize> {
    let terminal_pos = inner.order.iter().position(|id| {
        if protect_id == Some(id.as_str()) {
            return false;
        }
        inner
            .tasks
            .get(id)
            .is_some_and(|task| task.state.is_terminal())
    });
    let id = terminal_pos.and_then(|pos| inner.order.remove(pos))?;
    let released = match inner.tasks.remove(&id) {
        Some(record) => {
            let bytes = estimate_record_bytes(&record);
            inner.total_bytes = inner.total_bytes.saturating_sub(bytes);
            inner.evicted_count = inner.evicted_count.saturating_add(1);
            bytes
        }
        None => 0,
    };
    inner.cancels.remove(&id);
    Some(released)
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
        assert_eq!(t.exec_gen, 1);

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

        for i in 0..4 {
            let id = format!("burst-{i}");
            ledger
                .transition(&id, TaskState::Completed, None, Some(vec![]))
                .unwrap();
        }
        assert_eq!(ledger.len(), 2);
        assert_eq!(ledger.evicted_count(), 2);
    }

    #[test]
    fn auto_generated_ids_never_collide_with_prior_explicit_ids() {
        let clock = Arc::new(FakeClock::new(30_000));
        let ledger = TaskLedger::new(16, clock);
        // Explicitly claim the ID the next auto-generation would produce.
        ledger
            .create_submitted(Some("task-000001".into()), None, "diff_words".into())
            .unwrap();
        let auto = ledger
            .create_submitted(None, None, "diff_words".into())
            .unwrap();
        assert_ne!(auto.id, "task-000001");
        let auto2 = ledger
            .create_submitted(None, None, "diff_words".into())
            .unwrap();
        assert_ne!(auto2.id, auto.id);
        assert_eq!(ledger.len(), 3);
        assert_eq!(ledger.evicted_count(), 0);
    }

    #[test]
    fn auto_ids_are_unpredictable_and_ignore_user_supplied_ids() {
        let clock = Arc::new(FakeClock::new(31_000));
        let ledger = TaskLedger::new(16, clock);
        // An explicit ID that mimics the historical sequential namespace must not steer auto IDs.
        ledger
            .create_submitted(Some("task-000001".into()), None, "diff_words".into())
            .unwrap();
        // An explicit ID at `u64::MAX` used to advance `next_seq` to saturation; it must not.
        ledger
            .create_submitted(
                Some("task-18446744073709551615".into()),
                None,
                "diff_words".into(),
            )
            .unwrap();
        let a = ledger
            .create_submitted(None, None, "diff_words".into())
            .unwrap();
        let b = ledger
            .create_submitted(None, None, "diff_words".into())
            .unwrap();
        for id in [&a.id, &b.id] {
            let hex = id.strip_prefix("task-").expect("task- prefix");
            assert_eq!(hex.len(), 32, "expected 128-bit hex id, got {id}");
            assert!(hex.chars().all(|c| c.is_ascii_hexdigit()), "not hex: {id}");
        }
        assert_ne!(a.id, b.id);
        assert_ne!(a.id, "task-000001");
        assert_eq!(ledger.len(), 4);
        assert_eq!(ledger.evicted_count(), 0);
    }

    #[test]
    fn stale_execution_generation_is_rejected() {
        let clock = Arc::new(FakeClock::new(40_000));
        let ledger = TaskLedger::new(8, clock);
        ledger
            .create_submitted(Some("gen-1".into()), None, "diff_words".into())
            .unwrap();
        let started = ledger.start("gen-1").unwrap();
        assert_eq!(started.exec_gen, 1);

        // A stale completion from generation 0 must be rejected.
        let err = ledger
            .transition_with_gen("gen-1", Some(0), TaskState::Completed, None, None)
            .unwrap_err();
        assert!(matches!(
            err,
            BridgeError::StaleGeneration {
                expected: 0,
                actual: 1
            }
        ));
        // The record is untouched and still Working.
        assert_eq!(ledger.get("gen-1").unwrap().state, TaskState::Working);

        let done = ledger
            .transition_with_gen("gen-1", Some(1), TaskState::Completed, None, None)
            .unwrap();
        assert_eq!(done.state, TaskState::Completed);
    }

    #[test]
    fn aba_evicted_task_id_reuse_rejects_stale_worker_generation() {
        // P1-06: a worker holding a generation for a task that was evicted and re-registered under
        // the SAME ID must not be able to complete the new incarnation.
        let clock = Arc::new(FakeClock::new(41_000));
        let ledger = TaskLedger::new(1, clock);
        ledger
            .create_submitted(Some("aba-1".into()), None, "diff_words".into())
            .unwrap();
        let stale_gen = ledger.start("aba-1").unwrap().exec_gen;
        ledger
            .transition_with_gen("aba-1", Some(stale_gen), TaskState::Completed, None, None)
            .unwrap();

        // A new task forces eviction of the terminal `aba-1`, then re-register the same ID.
        ledger
            .create_submitted(Some("aba-2".into()), None, "diff_words".into())
            .unwrap();
        assert!(ledger.get("aba-1").is_err(), "aba-1 must have been evicted");
        ledger
            .create_submitted(Some("aba-1".into()), None, "diff_words".into())
            .unwrap();
        let fresh_gen = ledger.start("aba-1").unwrap().exec_gen;
        assert_ne!(
            fresh_gen, stale_gen,
            "generations must never be reused across eviction"
        );

        // The stale worker from the old incarnation cannot finalize the new one.
        let err = ledger
            .transition_with_gen("aba-1", Some(stale_gen), TaskState::Completed, None, None)
            .unwrap_err();
        assert!(matches!(
            err,
            BridgeError::StaleGeneration { expected, .. } if expected == stale_gen
        ));
        assert_eq!(ledger.get("aba-1").unwrap().state, TaskState::Working);
        // The current generation still works.
        assert!(ledger
            .transition_with_gen("aba-1", Some(fresh_gen), TaskState::Completed, None, None)
            .is_ok());
    }

    #[test]
    fn working_guard_rejected_completion_falls_back_to_failed() {
        // P1-06: if the terminal transition fails (oversized artifact), the guard must not leave
        // the record stranded in `Working`.
        let clock = Arc::new(FakeClock::new(42_000));
        let ledger = TaskLedger::new(8, clock);
        ledger
            .create_submitted(Some("guard-big".into()), None, "diff_words".into())
            .unwrap();
        ledger.start("guard-big").unwrap();
        let guard = ledger.working_guard("guard-big").unwrap();
        let huge = json!({ "blob": "x".repeat(MAX_TASK_BYTES + 1024) });
        let err = guard
            .complete(Some(vec![TaskArtifact::new(
                "huge".to_string(),
                0,
                vec![huge],
            )]))
            .unwrap_err();
        assert!(matches!(err, BridgeError::PayloadTooLarge { .. }));
        // Dropping the still-armed guard records the terminal failure.
        let record = ledger.get("guard-big").unwrap();
        assert_eq!(record.state, TaskState::Failed);
    }

    #[test]
    fn working_guard_marks_task_failed_when_worker_panics() {
        let clock = Arc::new(FakeClock::new(50_000));
        let ledger = TaskLedger::new(8, clock);
        ledger
            .create_submitted(Some("panic-1".into()), None, "diff_words".into())
            .unwrap();
        ledger.start("panic-1").unwrap();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ledger.working_guard("panic-1").unwrap();
            panic!("simulated worker panic");
        }));
        assert!(result.is_err());

        let record = ledger.get("panic-1").unwrap();
        assert_eq!(record.state, TaskState::Failed);
        assert!(record
            .status_message
            .as_deref()
            .is_some_and(|m| m.contains("panicked")));
    }

    #[test]
    fn working_guard_completion_and_failure_disarm_drop() {
        let clock = Arc::new(FakeClock::new(60_000));
        let ledger = TaskLedger::new(8, clock);
        ledger
            .create_submitted(Some("guard-ok".into()), None, "diff_words".into())
            .unwrap();
        ledger.start("guard-ok").unwrap();
        let guard = ledger.working_guard("guard-ok").unwrap();
        let done = guard.complete(Some(vec![])).unwrap();
        assert_eq!(done.state, TaskState::Completed);

        ledger
            .create_submitted(Some("guard-fail".into()), None, "diff_words".into())
            .unwrap();
        ledger.start("guard-fail").unwrap();
        let guard = ledger.working_guard("guard-fail").unwrap();
        let failed = guard.fail("tool error".to_string()).unwrap();
        assert_eq!(failed.state, TaskState::Failed);
        assert_eq!(failed.status_message.as_deref(), Some("tool error"));
    }

    #[test]
    fn owner_and_token_are_verified_with_constant_time_comparison() {
        let clock = Arc::new(FakeClock::new(70_000));
        let ledger = TaskLedger::new(8, clock);
        ledger
            .create_owned(
                Some("owned-1".into()),
                None,
                "diff_words".into(),
                Some("alice".into()),
                Some("s3cret".into()),
            )
            .unwrap();

        assert!(ledger
            .get_authorized("owned-1", Some("alice"), Some("s3cret"))
            .is_ok());
        assert!(matches!(
            ledger.get_authorized("owned-1", Some("bob"), Some("s3cret")),
            Err(BridgeError::Unauthorized(_))
        ));
        assert!(matches!(
            ledger.get_authorized("owned-1", Some("alice"), Some("wrong")),
            Err(BridgeError::Unauthorized(_))
        ));
        assert!(matches!(
            ledger.cancel("owned-1", Some("bob"), Some("s3cret")),
            Err(BridgeError::Unauthorized(_))
        ));
        let canceled = ledger
            .cancel("owned-1", Some("alice"), Some("s3cret"))
            .unwrap();
        assert_eq!(canceled.state, TaskState::Canceled);
    }

    #[test]
    fn anonymous_tasks_remain_accessible_without_owner_or_token() {
        let clock = Arc::new(FakeClock::new(80_000));
        let ledger = TaskLedger::new(8, clock);
        ledger
            .create_submitted(Some("anon-1".into()), None, "diff_words".into())
            .unwrap();
        assert!(ledger.get_authorized("anon-1", None, None).is_ok());
        let canceled = ledger.cancel("anon-1", None, None).unwrap();
        assert_eq!(canceled.state, TaskState::Canceled);
    }

    #[test]
    fn cancel_sets_cooperative_flag() {
        let clock = Arc::new(FakeClock::new(90_000));
        let ledger = TaskLedger::new(8, clock);
        ledger
            .create_submitted(Some("flag-1".into()), None, "diff_words".into())
            .unwrap();
        ledger.start("flag-1").unwrap();
        let flag = ledger.cancel_flag("flag-1").unwrap();
        assert!(!flag.load(Ordering::SeqCst));
        ledger.cancel("flag-1", None, None).unwrap();
        assert!(flag.load(Ordering::SeqCst));
        assert!(ledger.is_canceled("flag-1"));
    }

    #[test]
    fn a2a_json_includes_artifact_and_message_ids() {
        let clock = Arc::new(FakeClock::new(100_000));
        let ledger = TaskLedger::new(8, clock);
        ledger
            .create_submitted(Some("json-1".into()), None, "diff_words".into())
            .unwrap();
        ledger.start("json-1").unwrap();
        let artifact = TaskArtifact::new(
            "diff_words_result".to_string(),
            0,
            vec![json!({"kind": "data", "data": {"ok": true}})],
        );
        let task = ledger
            .transition(
                "json-1",
                TaskState::Completed,
                Some("Completed".to_string()),
                Some(vec![artifact]),
            )
            .unwrap();
        let value = task.to_a2a_json(None);
        assert_eq!(
            value["artifacts"][0]["artifactId"],
            Value::String("artifact-000001".to_string())
        );
        assert!(value["status"]["message"]["messageId"].is_string());
        assert!(value["history"][0]["messageId"].is_string());
        assert_eq!(value["history"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn constant_time_compare_handles_length_and_content_differences() {
        assert!(constant_time_token_eq("token", "token"));
        assert!(constant_time_token_eq("", ""));
        assert!(!constant_time_token_eq("token", "toke"));
        assert!(!constant_time_token_eq("token", "tokeX"));
        assert!(!constant_time_token_eq("Token", "token"));
    }

    #[test]
    fn ledger_accounting_tracks_and_releases_bytes() {
        let clock = Arc::new(FakeClock::new(110_000));
        let ledger = TaskLedger::new(2, clock);
        ledger
            .create_submitted(Some("bytes-1".into()), None, "diff_words".into())
            .unwrap();
        assert!(ledger.estimated_bytes() > 0);
        ledger.start("bytes-1").unwrap();
        ledger
            .transition("bytes-1", TaskState::Completed, None, Some(vec![]))
            .unwrap();
        ledger
            .create_submitted(Some("bytes-2".into()), None, "diff_words".into())
            .unwrap();
        ledger
            .create_submitted(Some("bytes-3".into()), None, "diff_words".into())
            .unwrap();
        // bytes-1 was evicted, its bytes released.
        assert_eq!(ledger.len(), 2);
        assert_eq!(ledger.evicted_count(), 1);
    }

    #[test]
    fn start_owned_task_is_atomic_and_blocks_stale_owner_leak() {
        let clock = Arc::new(FakeClock::new(120_000));
        let ledger = TaskLedger::new(1, clock);
        let (task, guard, flag) = ledger
            .start_owned_task(
                Some("shared-id".into()),
                None,
                "diff_words".into(),
                Some("alice".into()),
                Some("tok-a".into()),
            )
            .unwrap();
        assert_eq!(task.state, TaskState::Working);
        assert_eq!(task.history.len(), 2);
        assert!(!flag.load(Ordering::SeqCst));

        // Canceled generation returns the Canceled snapshot for the same owner/token.
        ledger
            .cancel("shared-id", Some("alice"), Some("tok-a"))
            .unwrap();
        // Cancel must also evict and allow true same-ID re-registration only with a new generation.
        let small = TaskLedger::new(2, Arc::new(FakeClock::new(121_000)));
        let (_, alice_stale_guard, _) = small
            .start_owned_task(
                Some("shared-id".into()),
                None,
                "diff_words".into(),
                Some("alice".into()),
                Some("tok-a".into()),
            )
            .unwrap();
        small
            .cancel("shared-id", Some("alice"), Some("tok-a"))
            .unwrap();
        for n in ["fill-1", "fill-2"] {
            small
                .create_submitted(Some(n.into()), None, "diff_words".into())
                .unwrap();
            small.transition(n, TaskState::Working, None, None).unwrap();
            small
                .transition(n, TaskState::Completed, None, None)
                .unwrap();
        }
        assert!(matches!(
            small.get("shared-id"),
            Err(BridgeError::TaskNotFound(_))
        ));
        let (bob_rec, bob_guard, _) = small
            .start_owned_task(
                Some("shared-id".into()),
                None,
                "diff_words".into(),
                Some("bob".into()),
                Some("tok-b".into()),
            )
            .unwrap();
        assert!(bob_rec.exec_gen > alice_stale_guard.exec_gen());
        let stale_err = alice_stale_guard
            .complete_or_canceled(Some(vec![]), Some("alice"), Some("tok-a"))
            .unwrap_err();
        assert!(
            matches!(stale_err, BridgeError::StaleGeneration { .. }),
            "{stale_err:?}"
        );
        assert_eq!(small.get("shared-id").unwrap().state, TaskState::Working);
        assert!(bob_guard
            .complete_or_canceled(Some(vec![]), Some("bob"), Some("tok-b"))
            .is_ok());
        assert!(guard
            .complete_or_canceled(Some(vec![]), Some("alice"), Some("tok-a"))
            .is_ok());

        // R3-P2-02: unauthorized owner/token must be rejected before transitioning on normal completion.
        let ledger2 = TaskLedger::new(8, Arc::new(FakeClock::new(125_000)));
        let (owned, bad_guard, _) = ledger2
            .start_owned_task(
                Some("owned-1".into()),
                None,
                "diff_words".into(),
                Some("alice".into()),
                Some("tok-a".into()),
            )
            .unwrap();
        assert_eq!(owned.state, TaskState::Working);
        let unauth_err = bad_guard
            .complete_or_canceled(Some(vec![]), Some("mallory"), Some("wrong"))
            .unwrap_err();
        assert!(
            matches!(unauth_err, BridgeError::Unauthorized(_)),
            "{unauth_err:?}"
        );
        // R3-P2-02: Drop after Unauthorized rejection MUST preserve the live Working state.
        assert_eq!(ledger2.get("owned-1").unwrap().state, TaskState::Working);
        let good_guard = ledger2.working_guard("owned-1").unwrap();
        let ok_rec = good_guard
            .complete_or_canceled(Some(vec![]), Some("alice"), Some("tok-a"))
            .unwrap();
        assert_eq!(ok_rec.state, TaskState::Completed);
    }

    fn fill_working_task_to_exact_bytes(
        ledger: &TaskLedger,
        id: &str,
        owner: Option<&str>,
        token: Option<&str>,
        target_bytes: usize,
    ) -> Option<Arc<std::sync::atomic::AtomicBool>> {
        let probe_ledger = TaskLedger::new(8, Arc::new(FakeClock::new(130_000)));
        if let (Some(o), Some(t)) = (owner, token) {
            let _ = probe_ledger
                .start_owned_task(
                    Some(id.to_string()),
                    None,
                    "diff_words".into(),
                    Some(o.into()),
                    Some(t.into()),
                )
                .unwrap();
            let probe_rec = probe_ledger.get(id).unwrap();
            let base = estimate_record_bytes(&probe_rec);
            let _flag = None::<Arc<std::sync::atomic::AtomicBool>>;
            let _ = probe_rec;
            let _ = base;
        }
        // Calibrate fixed overhead on an identical throwaway ledger transition with 1024-byte marker.
        let cal = TaskLedger::new(8, Arc::new(FakeClock::new(130_000)));
        let cal_art = TaskArtifact::new("fill".into(), 0, vec![json!({"s": "k".repeat(1024)})]);
        let cal_rec = if let (Some(o), Some(t)) = (owner, token) {
            let (_r, g, _f) = cal
                .start_owned_task(
                    Some(id.to_string()),
                    None,
                    "diff_words".into(),
                    Some(o.into()),
                    Some(t.into()),
                )
                .unwrap();
            let completed = g
                .complete_or_canceled(Some(vec![cal_art.clone()]), Some(o), Some(t))
                .unwrap();
            estimate_record_bytes(&completed) - 1024
        } else {
            cal.create_submitted(Some(id.to_string()), None, "diff_words".into())
                .unwrap();
            let working = cal
                .transition(id, TaskState::Working, None, Some(vec![cal_art]))
                .unwrap();
            estimate_record_bytes(&working) - 1024
        };
        let s_len = target_bytes.saturating_sub(cal_rec);
        let fill_art = TaskArtifact::new("fill".into(), 0, vec![json!({"s": "a".repeat(s_len)})]);
        if let (Some(o), Some(t)) = (owner, token) {
            let (_rec, _g, _flag) = ledger
                .start_owned_task(
                    Some(id.to_string()),
                    None,
                    "diff_words".into(),
                    Some(o.into()),
                    Some(t.into()),
                )
                .unwrap();
            unreachable!("calibrator for owned not used at exact reserve")
        } else {
            ledger
                .create_submitted(Some(id.to_string()), None, "diff_words".into())
                .unwrap();
            ledger
                .transition(id, TaskState::Working, None, Some(vec![fill_art]))
                .unwrap();
            None
        }
    }

    #[test]
    fn working_guard_fallback_and_cancel_succeed_at_task_and_ledger_cap() {
        let clock = Arc::new(FakeClock::new(130_000));
        let ledger = TaskLedger::new(32, clock);
        let task_reserve = MAX_TASK_BYTES - FALLBACK_RESERVE_BYTES;

        // 1. Per-task ceiling: saturate right to MAX_TASK_BYTES - FALLBACK_RESERVE_BYTES (0 B non-reserve).
        let _ =
            fill_working_task_to_exact_bytes(&ledger, "near-cap-nonfb", None, None, task_reserve);
        let nonfb_bytes = estimate_record_bytes(&ledger.get("near-cap-nonfb").unwrap());
        assert_eq!(nonfb_bytes, task_reserve);
        let nonfb_err = ledger
            .transition(
                "near-cap-nonfb",
                TaskState::Completed,
                Some("done".into()),
                None,
            )
            .unwrap_err();
        assert!(
            matches!(nonfb_err, BridgeError::PayloadTooLarge { .. }),
            "{nonfb_err:?}"
        );

        let _ =
            fill_working_task_to_exact_bytes(&ledger, "near-cap-fail", None, None, task_reserve);
        let live_guard = ledger.working_guard("near-cap-fail").unwrap();
        let failed = live_guard.fail("x".repeat(4000)).unwrap();
        assert_eq!(failed.state, TaskState::Failed);
        assert!(estimate_record_bytes(&failed) > task_reserve);
        assert!(failed.status_message.as_deref().unwrap_or("").len() <= FALLBACK_MSG_MAX_BYTES + 3);

        let _ =
            fill_working_task_to_exact_bytes(&ledger, "near-cap-cancel", None, None, task_reserve);
        let canceled_task = ledger.cancel("near-cap-cancel", None, None).unwrap();
        assert_eq!(canceled_task.state, TaskState::Canceled);
        assert!(estimate_record_bytes(&canceled_task) > task_reserve);

        // 2. Full 64 MiB ledger saturation (`MAX_LEDGER_BYTES - FALLBACK_RESERVE_BYTES`):
        // calibrate exact topper length so remaining non-reserve ledger headroom is 0 B.
        let sat = TaskLedger::new(32, Arc::new(FakeClock::new(131_000)));
        let chunk_len = MAX_TASK_BYTES - 512 * 1024;
        for idx in 0..8usize {
            let id = format!("fill-{idx}");
            sat.create_submitted(Some(id.clone()), None, "diff_words".into())
                .unwrap();
            let art =
                TaskArtifact::new("fill".into(), 0, vec![json!({"s": "z".repeat(chunk_len)})]);
            sat.transition(&id, TaskState::Working, None, Some(vec![art]))
                .unwrap();
        }
        let (_cancel_rec, cancel_guard, cancel_flag) = sat
            .start_owned_task(
                Some("cap-victim-cancel".into()),
                None,
                "diff_words".into(),
                Some("u".into()),
                Some("t".into()),
            )
            .unwrap();
        let (_fail_rec, fail_guard, _fail_flag) = sat
            .start_owned_task(
                Some("cap-victim-fail".into()),
                None,
                "diff_words".into(),
                Some("u".into()),
                Some("t".into()),
            )
            .unwrap();
        sat.create_submitted(Some("cap-nonfb".into()), None, "diff_words".into())
            .unwrap();
        sat.transition("cap-nonfb", TaskState::Working, None, None)
            .unwrap();

        let cal_top = TaskLedger::new(8, Arc::new(FakeClock::new(131_000)));
        cal_top
            .create_submitted(Some("topper".into()), None, "diff_words".into())
            .unwrap();
        let cal_top_rec = cal_top
            .transition(
                "topper",
                TaskState::Working,
                None,
                Some(vec![TaskArtifact::new(
                    "top".into(),
                    0,
                    vec![json!({"s": "q".repeat(1024)})],
                )]),
            )
            .unwrap();
        let topper_overhead = estimate_record_bytes(&cal_top_rec) - 1024;

        let ledger_cap = MAX_LEDGER_BYTES - FALLBACK_RESERVE_BYTES;
        let top_len = ledger_cap.saturating_sub(sat.estimated_bytes() + topper_overhead);
        assert!(top_len < MAX_TASK_BYTES - FALLBACK_RESERVE_BYTES);
        let top_art = TaskArtifact::new("top".into(), 0, vec![json!({"s": "q".repeat(top_len)})]);
        sat.create_submitted(Some("topper".into()), None, "diff_words".into())
            .unwrap();
        sat.transition("topper", TaskState::Working, None, Some(vec![top_art]))
            .unwrap();
        assert_eq!(sat.estimated_bytes(), ledger_cap);

        // Non-fallback transition MUST fail with PayloadTooLarge at exact ledger_cap.
        let nonfb_ledger_err = sat
            .transition("cap-nonfb", TaskState::Completed, Some("done".into()), None)
            .unwrap_err();
        assert!(
            matches!(nonfb_ledger_err, BridgeError::PayloadTooLarge { .. }),
            "{nonfb_ledger_err:?}"
        );

        // Both cancel() AND fail_or_canceled() MUST cross ledger_cap into FALLBACK_RESERVE_BYTES.
        let canceled = sat
            .cancel("cap-victim-cancel", Some("u"), Some("t"))
            .unwrap();
        assert_eq!(canceled.state, TaskState::Canceled);
        assert!(cancel_flag.load(Ordering::SeqCst));
        assert!(sat.estimated_bytes() > ledger_cap);
        assert!(sat.estimated_bytes() <= MAX_LEDGER_BYTES);
        let finished_cancel = cancel_guard
            .complete_or_canceled(Some(vec![]), Some("u"), Some("t"))
            .unwrap();
        assert_eq!(finished_cancel.state, TaskState::Canceled);

        let failed_victim = fail_guard
            .fail_or_canceled("boom".repeat(200), Some("u"), Some("t"))
            .unwrap();
        assert_eq!(failed_victim.state, TaskState::Failed);
        assert!(sat.estimated_bytes() > ledger_cap);
        assert!(sat.estimated_bytes() <= MAX_LEDGER_BYTES);
    }

    #[test]
    fn auto_ids_are_distinct_csprng_128bit_hex() {
        let clock = Arc::new(FakeClock::new(140_000));
        let ledger = TaskLedger::new(32, clock);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..16 {
            let t = ledger
                .create_submitted(None, None, "diff_words".into())
                .unwrap();
            assert!(t.id.starts_with("task-") && t.id.len() == 37, "{}", t.id);
            assert!(seen.insert(t.id));
        }
    }

    #[test]
    fn working_guard_rejects_submitted_and_terminal_states_preventing_gen_zero_aba() {
        let clock = Arc::new(FakeClock::new(150_000));
        let ledger = TaskLedger::new(2, clock);

        // R5-P2-01: Submitted tasks (exec_gen == 0) must not be issued a WorkingGuard.
        let sub = ledger
            .create_submitted(Some("aba-sub".into()), None, "diff_words".into())
            .unwrap();
        assert_eq!(sub.state, TaskState::Submitted);
        assert_eq!(sub.exec_gen, 0);
        let err = ledger
            .working_guard("aba-sub")
            .err()
            .expect("Submitted task must not yield a WorkingGuard");
        assert!(
            matches!(err, BridgeError::InvalidStateTransition { .. }),
            "{err:?}"
        );

        // Terminal states must also reject WorkingGuard.
        ledger.start("aba-sub").unwrap();
        let live = ledger.working_guard("aba-sub").unwrap();
        live.complete(Some(vec![])).unwrap();
        let done_err = ledger
            .working_guard("aba-sub")
            .err()
            .expect("Completed task must not yield a WorkingGuard");
        assert!(
            matches!(done_err, BridgeError::InvalidStateTransition { .. }),
            "{done_err:?}"
        );
    }

    #[test]
    fn public_transition_and_transition_with_gen_to_canceled_set_cancel_flag() {
        let clock = Arc::new(FakeClock::new(160_000));
        let ledger = TaskLedger::new(8, clock);

        ledger
            .create_submitted(Some("pub-cancel-1".into()), None, "diff_words".into())
            .unwrap();
        let rec1 = ledger.start("pub-cancel-1").unwrap();
        assert_eq!(rec1.exec_gen, 1);
        let flag1 = ledger.cancel_flag("pub-cancel-1").unwrap();
        assert!(!flag1.load(Ordering::SeqCst));
        let updated1 = ledger
            .transition(
                "pub-cancel-1",
                TaskState::Canceled,
                Some("canceled via transition".into()),
                None,
            )
            .unwrap();
        assert_eq!(updated1.state, TaskState::Canceled);
        assert!(flag1.load(Ordering::SeqCst));

        ledger
            .create_submitted(Some("pub-cancel-2".into()), None, "diff_words".into())
            .unwrap();
        let rec2 = ledger.start("pub-cancel-2").unwrap();
        let flag2 = ledger.cancel_flag("pub-cancel-2").unwrap();
        assert!(!flag2.load(Ordering::SeqCst));
        let updated2 = ledger
            .transition_with_gen(
                "pub-cancel-2",
                Some(rec2.exec_gen),
                TaskState::Canceled,
                Some("canceled via transition_with_gen".into()),
                None,
            )
            .unwrap();
        assert_eq!(updated2.state, TaskState::Canceled);
        assert!(flag2.load(Ordering::SeqCst));
    }
}
