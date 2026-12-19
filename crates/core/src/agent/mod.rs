//! Tools for agent chats: a model in a chat can look through one folder
//! you choose and, with your approval, change files in it.
//!
//! - [`workspace`] keeps every path inside that folder.
//! - [`tools`] runs the calls: reading at once, changes as proposals that
//!   wait for you.
//! - [`secrets`] names the files that are asked about before reading.

pub mod secrets;
pub mod tools;
pub mod workspace;
