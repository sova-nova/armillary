//! Where conversations are kept.
//!
//! [`ConversationStore`] is the seam: the app only lists, loads, saves and
//! deletes through it. [`JsonStore`] keeps one JSON file per conversation,
//! readable only by you. A database can take its place later without the
//! chat code changing.

use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use super::{Conversation, FORMAT_VERSION, is_valid_id};

/// Conversation files are text; anything this big is not one of ours, and
/// reading it whole would only waste memory.
const MAX_FILE: u64 = 64 << 20;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("{path}: {source}")]
    Io { path: PathBuf, source: io::Error },
    #[error("{path} is not a conversation Armillary can read: {message}")]
    Invalid { path: PathBuf, message: String },
    #[error(
        "{path} was saved by a newer Armillary (format {version}); update Armillary to open it"
    )]
    TooNew { path: PathBuf, version: u32 },
    #[error("{0:?} is not a conversation id")]
    BadId(String),
}

/// What the conversation list shows, without loading every message.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Summary {
    pub id: String,
    pub title: String,
    pub updated_at: u64,
    #[serde(default)]
    pub model: Option<String>,
}

/// The saved conversations, newest first, and any file that could not be
/// read, so the app can say so instead of hiding it.
#[derive(Debug, Default)]
pub struct Listing {
    pub conversations: Vec<Summary>,
    pub unreadable: Vec<StoreError>,
}

pub trait ConversationStore {
    fn list(&self) -> Result<Listing, StoreError>;
    fn load(&self, id: &str) -> Result<Conversation, StoreError>;
    /// Creates or replaces the conversation, all at once or not at all.
    fn save(&self, conversation: &Conversation) -> Result<(), StoreError>;
    /// Deletes for good; deleting one that doesn't exist is not an error.
    fn delete(&self, id: &str) -> Result<(), StoreError>;
}

/// One `<id>.json` file per conversation in a folder only you can open
/// (mode 0700, files 0600).
#[derive(Debug, Clone)]
pub struct JsonStore {
    dir: PathBuf,
}

impl JsonStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        JsonStore { dir: dir.into() }
    }

    /// `~/.local/share/armillary/conversations`, or under `$XDG_DATA_HOME`.
    pub fn default_dir() -> Option<PathBuf> {
        Some(crate::paths::data_dir()?.join("conversations"))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, id: &str) -> Result<PathBuf, StoreError> {
        if !is_valid_id(id) {
            return Err(StoreError::BadId(id.to_owned()));
        }
        Ok(self.dir.join(format!("{id}.json")))
    }

    /// Creates the folder if needed and makes sure only you can open it,
    /// also when it was created earlier with looser permissions.
    fn ensure_dir(&self) -> Result<(), StoreError> {
        let io_err = |source| StoreError::Io {
            path: self.dir.clone(),
            source,
        };
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&self.dir)
            .map_err(io_err)?;
        fs::set_permissions(&self.dir, fs::Permissions::from_mode(0o700)).map_err(io_err)
    }
}

/// Reads a file, refusing anything too large to be a conversation.
fn read_capped(path: &Path) -> Result<String, StoreError> {
    let io_err = |source| StoreError::Io {
        path: path.to_owned(),
        source,
    };
    let file = fs::File::open(path).map_err(io_err)?;
    let mut text = String::new();
    file.take(MAX_FILE + 1)
        .read_to_string(&mut text)
        .map_err(io_err)?;
    if text.len() as u64 > MAX_FILE {
        return Err(StoreError::Invalid {
            path: path.to_owned(),
            message: "the file is too large".into(),
        });
    }
    Ok(text)
}

/// Parses a conversation file, checking its format version first so a
/// newer format gives a clear message instead of a parse error.
fn parse<T: for<'de> Deserialize<'de>>(path: &Path, text: &str) -> Result<T, StoreError> {
    #[derive(Deserialize)]
    struct Version {
        version: u32,
    }
    let invalid = |e: serde_json::Error| StoreError::Invalid {
        path: path.to_owned(),
        message: e.to_string(),
    };
    let Version { version } = serde_json::from_str(text).map_err(invalid)?;
    if version > FORMAT_VERSION {
        return Err(StoreError::TooNew {
            path: path.to_owned(),
            version,
        });
    }
    serde_json::from_str(text).map_err(invalid)
}

impl ConversationStore for JsonStore {
    fn list(&self) -> Result<Listing, StoreError> {
        let entries = match fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            // Nothing saved yet.
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Listing::default()),
            Err(source) => {
                return Err(StoreError::Io {
                    path: self.dir.clone(),
                    source,
                });
            }
        };
        let mut listing = Listing::default();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(id) = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".json"))
            else {
                continue; // Temporary files and anything else.
            };
            if !is_valid_id(id) {
                continue;
            }
            match read_capped(&path).and_then(|text| parse::<Summary>(&path, &text)) {
                Ok(mut summary) => {
                    // The file name is the id that load and delete use.
                    summary.id = id.to_owned();
                    listing.conversations.push(summary);
                }
                Err(e) => listing.unreadable.push(e),
            }
        }
        listing
            .conversations
            .sort_by_key(|s| std::cmp::Reverse(s.updated_at));
        Ok(listing)
    }

    fn load(&self, id: &str) -> Result<Conversation, StoreError> {
        let path = self.path(id)?;
        let mut conversation: Conversation = parse(&path, &read_capped(&path)?)?;
        conversation.id = id.to_owned();
        Ok(conversation)
    }

    fn save(&self, conversation: &Conversation) -> Result<(), StoreError> {
        let path = self.path(&conversation.id)?;
        self.ensure_dir()?;
        let tmp = self.dir.join(format!("{}.json.tmp", conversation.id));
        let io_err = |source| StoreError::Io {
            path: path.clone(),
            source,
        };
        // Plain chats stay version 1, so an older Armillary still opens
        // them; chats with tools need 2.
        let mut value =
            serde_json::to_value(conversation).map_err(|e| io_err(io::Error::other(e)))?;
        value["version"] = conversation.format_version().into();
        let text = serde_json::to_vec_pretty(&value).map_err(|e| io_err(io::Error::other(e)))?;
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(io_err)?;
        file.write_all(&text).map_err(io_err)?;
        // On disk before the rename, so a crash leaves the old or the new
        // version, never half of one.
        file.sync_all().map_err(io_err)?;
        fs::rename(&tmp, &path).map_err(io_err)
    }

    fn delete(&self, id: &str) -> Result<(), StoreError> {
        let path = self.path(id)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(source) => Err(StoreError::Io { path, source }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Message;

    fn temp_store(name: &str) -> JsonStore {
        let dir =
            std::env::temp_dir().join(format!("armillary-store-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        JsonStore::new(dir.join("conversations"))
    }

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn saves_lists_loads_and_deletes() {
        let store = temp_store("cycle");
        assert!(store.list().unwrap().conversations.is_empty());

        let mut older = Conversation::new(Some("gemma4".into()));
        older.push_user("First chat");
        older.updated_at = 1_000;
        let mut newer = Conversation::new(Some("qwen".into()));
        newer.push_user("Second chat");
        store.save(&older).unwrap();
        store.save(&newer).unwrap();

        let listing = store.list().unwrap();
        let titles: Vec<_> = listing
            .conversations
            .iter()
            .map(|s| s.title.as_str())
            .collect();
        assert_eq!(titles, ["Second chat", "First chat"]);
        assert!(listing.unreadable.is_empty());
        assert_eq!(store.load(&older.id).unwrap(), older);

        // Private: the folder and the files are yours alone.
        assert_eq!(mode(store.dir()), 0o700);
        assert_eq!(mode(&store.path(&older.id).unwrap()), 0o600);

        store.delete(&older.id).unwrap();
        store.delete(&older.id).unwrap();
        assert_eq!(store.list().unwrap().conversations.len(), 1);
        fs::remove_dir_all(store.dir().parent().unwrap()).unwrap();
    }

    #[test]
    fn only_chats_with_tools_are_saved_as_version_2() {
        let store = temp_store("versions");
        let version = |c: &Conversation| {
            store.save(c).unwrap();
            let text = fs::read_to_string(store.path(&c.id).unwrap()).unwrap();
            serde_json::from_str::<serde_json::Value>(&text).unwrap()["version"].clone()
        };
        let mut plain = Conversation::new(None);
        plain.push_user("hi");
        assert_eq!(version(&plain), 1);
        let mut tools = Conversation::new(None);
        tools.set_workspace(Some(Path::new("/home/me/project")));
        tools.push_user("hi");
        assert_eq!(version(&tools), 2);
        assert_eq!(store.load(&tools.id).unwrap(), tools);
        fs::remove_dir_all(store.dir().parent().unwrap()).unwrap();
    }

    #[test]
    fn tightens_a_folder_made_with_loose_permissions() {
        let store = temp_store("perms");
        fs::create_dir_all(store.dir()).unwrap();
        fs::set_permissions(store.dir(), fs::Permissions::from_mode(0o755)).unwrap();
        store.save(&Conversation::new(None)).unwrap();
        assert_eq!(mode(store.dir()), 0o700);
        fs::remove_dir_all(store.dir().parent().unwrap()).unwrap();
    }

    #[test]
    fn rejects_ids_that_are_not_file_names_of_ours() {
        let store = temp_store("ids");
        assert!(matches!(
            store.load("../../etc/passwd"),
            Err(StoreError::BadId(_))
        ));
        assert!(matches!(store.delete("x/y"), Err(StoreError::BadId(_))));
        let mut c = Conversation::new(None);
        c.id = "../escape".into();
        assert!(matches!(store.save(&c), Err(StoreError::BadId(_))));
    }

    #[test]
    fn reports_broken_and_newer_files_instead_of_hiding_them() {
        let store = temp_store("broken");
        let mut good = Conversation::new(None);
        good.push(Message::user("hello"));
        store.save(&good).unwrap();
        fs::write(store.dir().join("1-aa.json"), "{ not json").unwrap();
        fs::write(
            store.dir().join("2-bb.json"),
            r#"{"version": 99, "id": "2-bb", "title": "future", "updated_at": 1}"#,
        )
        .unwrap();
        fs::write(store.dir().join("notes.txt"), "ignored").unwrap();

        let listing = store.list().unwrap();
        assert_eq!(listing.conversations.len(), 1);
        assert_eq!(listing.unreadable.len(), 2);
        assert!(matches!(
            store.load("2-bb"),
            Err(StoreError::TooNew { version: 99, .. })
        ));
        fs::remove_dir_all(store.dir().parent().unwrap()).unwrap();
    }
}
