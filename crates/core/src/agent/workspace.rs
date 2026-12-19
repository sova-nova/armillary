//! The folder an agent chat works in, and the check that keeps every path
//! the model names inside it.
//!
//! A path from the model is resolved with symlinks followed, and the
//! result must lie inside the workspace; `..`, absolute paths elsewhere
//! and symlinks that lead out are all refused the same way. The model has
//! no tool that creates symlinks, and writes never follow one, so it
//! cannot build its own way out. Out of scope: another program, which
//! already runs as you, swapping a folder for a symlink between the check
//! and the use.

use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Why a folder can't be a workspace.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum WorkspaceError {
    #[error("{0} doesn't exist or can't be opened")]
    Missing(String),
    #[error("{0} is not a folder")]
    NotAFolder(String),
    #[error("{0} is too broad: choose a project folder inside it")]
    TooBroad(String),
}

/// A path the model may not use, in words it can act on.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PathError {
    #[error("no path was given")]
    Empty,
    #[error("{0} is outside the workspace; only paths inside it can be used")]
    Outside(String),
    #[error("{0} doesn't exist")]
    NotFound(String),
    #[error("{0} is a symlink; files are never written through a symlink")]
    Symlink(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Workspace {
    /// Canonical: absolute, symlinks resolved.
    root: PathBuf,
}

impl Workspace {
    /// Opens `folder` as a workspace. The filesystem root, your home
    /// folder and anything above it are refused: too much to hand over.
    pub fn open(folder: &Path) -> Result<Self, WorkspaceError> {
        let shown = crate::display::path(folder);
        let root = fs::canonicalize(folder).map_err(|_| WorkspaceError::Missing(shown.clone()))?;
        if !root.is_dir() {
            return Err(WorkspaceError::NotAFolder(shown));
        }
        let home = std::env::var_os("HOME").and_then(|h| fs::canonicalize(h).ok());
        let too_broad = root.parent().is_none() || home.is_some_and(|home| home.starts_with(&root));
        if too_broad {
            return Err(WorkspaceError::TooBroad(shown));
        }
        Ok(Workspace { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// How a path inside the workspace is shown to the model and to you:
    /// relative to the workspace, `.` for the workspace itself.
    pub fn relative(&self, path: &Path) -> String {
        match path.strip_prefix(&self.root) {
            Ok(rest) if rest.as_os_str().is_empty() => ".".to_owned(),
            Ok(rest) => rest.to_string_lossy().into_owned(),
            Err(_) => path.to_string_lossy().into_owned(),
        }
    }

    /// An existing file or folder, with symlinks resolved.
    pub fn existing(&self, given: &str) -> Result<PathBuf, PathError> {
        let joined = self.join(given)?;
        let real = fs::canonicalize(&joined).map_err(|_| {
            // A dangling path that would point outside still reads as
            // "outside", so the model learns the real reason.
            match self.lexically_inside(&joined) {
                true => PathError::NotFound(given.to_owned()),
                false => PathError::Outside(given.to_owned()),
            }
        })?;
        if !real.starts_with(&self.root) {
            return Err(PathError::Outside(given.to_owned()));
        }
        Ok(real)
    }

    /// Where a file may be written: inside the workspace, and not itself a
    /// symlink. Missing folders on the way are allowed (they are created
    /// when the write happens) as long as the deepest existing one is
    /// inside the workspace.
    pub fn writable(&self, given: &str) -> Result<PathBuf, PathError> {
        let joined = self.join(given)?;
        if !self.lexically_inside(&joined) {
            return Err(PathError::Outside(given.to_owned()));
        }
        if fs::symlink_metadata(&joined).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(PathError::Symlink(given.to_owned()));
        }
        // Walk up to the deepest part that exists and resolve it.
        let mut missing: Vec<&OsStr> = Vec::new();
        let mut existing = joined.as_path();
        while fs::symlink_metadata(existing).is_err() {
            missing.push(
                existing
                    .file_name()
                    .ok_or_else(|| PathError::Outside(given.to_owned()))?,
            );
            existing = existing
                .parent()
                .ok_or_else(|| PathError::Outside(given.to_owned()))?;
        }
        let real = fs::canonicalize(existing).map_err(|_| PathError::Outside(given.to_owned()))?;
        if !real.starts_with(&self.root) {
            return Err(PathError::Outside(given.to_owned()));
        }
        let mut target = real;
        target.extend(missing.iter().rev());
        if target == self.root {
            return Err(PathError::Outside(given.to_owned()));
        }
        Ok(target)
    }

    /// The model's path joined onto the workspace, with `.` and `..`
    /// folded away by text alone. Absolute paths are kept as they are.
    fn join(&self, given: &str) -> Result<PathBuf, PathError> {
        let given = given.trim();
        if given.is_empty() || given.contains('\0') {
            return Err(PathError::Empty);
        }
        let mut out = PathBuf::new();
        for part in self.root.join(given).components() {
            match part {
                Component::ParentDir => {
                    out.pop();
                }
                Component::CurDir => {}
                other => out.push(other),
            }
        }
        Ok(out)
    }

    fn lexically_inside(&self, path: &Path) -> bool {
        path.starts_with(&self.root)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    /// A scratch folder holding a workspace (`ws`) and a folder outside it.
    pub(crate) struct Scratch {
        pub dir: PathBuf,
    }

    impl Scratch {
        pub fn new(name: &str) -> Self {
            // Unique per test, also when two tests pick the same name.
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("armillary-agent-{name}-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(dir.join("ws/src")).unwrap();
            fs::create_dir_all(dir.join("outside")).unwrap();
            fs::write(dir.join("outside/secret.txt"), "outside").unwrap();
            fs::write(dir.join("ws/src/main.rs"), "fn main() {}\n").unwrap();
            Scratch { dir }
        }
        pub fn ws(&self) -> Workspace {
            Workspace::open(&self.dir.join("ws")).unwrap()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    #[test]
    fn refuses_folders_that_are_too_broad() {
        assert!(matches!(
            Workspace::open(Path::new("/")),
            Err(WorkspaceError::TooBroad(_))
        ));
        if let Some(home) = std::env::var_os("HOME") {
            let home = PathBuf::from(home);
            assert!(matches!(
                Workspace::open(&home),
                Err(WorkspaceError::TooBroad(_))
            ));
            if let Some(parent) = home.parent() {
                assert!(matches!(
                    Workspace::open(parent),
                    Err(WorkspaceError::TooBroad(_))
                ));
            }
        }
        let s = Scratch::new("open");
        assert!(matches!(
            Workspace::open(&s.dir.join("ws/src/main.rs")),
            Err(WorkspaceError::NotAFolder(_))
        ));
        assert!(matches!(
            Workspace::open(&s.dir.join("nope")),
            Err(WorkspaceError::Missing(_))
        ));
    }

    #[test]
    fn finds_paths_inside() {
        let s = Scratch::new("inside");
        let ws = s.ws();
        let main = ws.existing("src/main.rs").unwrap();
        assert_eq!(ws.relative(&main), "src/main.rs");
        assert_eq!(ws.existing("./src/../src/main.rs").unwrap(), main);
        assert_eq!(ws.existing(main.to_str().unwrap()).unwrap(), main);
        assert_eq!(ws.relative(&ws.existing(".").unwrap()), ".");
        assert_eq!(
            ws.existing("src/nope.rs"),
            Err(PathError::NotFound("src/nope.rs".into()))
        );
        assert_eq!(ws.existing(" "), Err(PathError::Empty));
    }

    #[test]
    fn refuses_every_way_out() {
        let s = Scratch::new("escape");
        let ws = s.ws();
        let outside = s.dir.join("outside/secret.txt");
        symlink(s.dir.join("outside"), s.dir.join("ws/link-out")).unwrap();
        symlink(&outside, s.dir.join("ws/file-link-out")).unwrap();
        for path in [
            "../outside/secret.txt",
            "src/../../outside/secret.txt",
            outside.to_str().unwrap(),
            "/etc/passwd",
            "link-out/secret.txt",
            "file-link-out",
            "..",
        ] {
            assert_eq!(
                ws.existing(path),
                Err(PathError::Outside(path.into())),
                "read {path}"
            );
            assert!(ws.writable(path).is_err(), "write {path}");
        }
        // A dangling path out still reads as "outside", not "not found".
        assert_eq!(
            ws.existing("../nope"),
            Err(PathError::Outside("../nope".into()))
        );
        // Writing through a folder symlink that leads out.
        assert_eq!(
            ws.writable("link-out/new.txt"),
            Err(PathError::Outside("link-out/new.txt".into()))
        );
    }

    #[test]
    fn symlinks_inside_are_read_but_never_written_through() {
        let s = Scratch::new("inner-link");
        let ws = s.ws();
        symlink(s.dir.join("ws/src/main.rs"), s.dir.join("ws/alias.rs")).unwrap();
        assert_eq!(
            ws.existing("alias.rs").unwrap(),
            ws.existing("src/main.rs").unwrap()
        );
        assert_eq!(
            ws.writable("alias.rs"),
            Err(PathError::Symlink("alias.rs".into()))
        );
    }

    #[test]
    fn new_files_may_go_into_new_folders() {
        let s = Scratch::new("write");
        let ws = s.ws();
        assert_eq!(
            ws.writable("src/main.rs").unwrap(),
            ws.root().join("src/main.rs")
        );
        assert_eq!(
            ws.writable("docs/a/b.md").unwrap(),
            ws.root().join("docs/a/b.md")
        );
        assert_eq!(ws.writable("."), Err(PathError::Outside(".".into())));
    }
}
