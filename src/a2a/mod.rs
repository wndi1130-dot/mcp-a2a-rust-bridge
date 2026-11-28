//! Protocol 2: Google A2A (Agent2Agent) HTTP/1.1 server, Agent Card, and bounded Task Ledger.

pub mod http;
pub mod ledger;
pub mod protocol;

pub use http::{A2aConfig, A2aServer, A2aServerHandle};
pub use ledger::{TaskArtifact, TaskLedger, TaskRecord, TaskState, TaskStatusEvent};
pub use protocol::{agent_card, handle_jsonrpc_request};
