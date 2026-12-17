//! How paths are shown to people.

use std::path::{Path, PathBuf};

/// Shows a path under the home directory as `~/...`, the way shells do.
/// Shorter to read, and screenshots don't reveal the user name.
///
/// Only for display: files that other programs read, such as a Modelfile,
/// keep absolute paths.
pub fn path(p: &Path) -> String {
    tilde(p, std::env::var_os("HOME").map(PathBuf::from).as_deref())
}

fn tilde(p: &Path, home: Option<&Path>) -> String {
    match home.filter(|h| h.is_absolute() && h.parent().is_some()) {
        Some(home) => match p.strip_prefix(home) {
            Ok(rest) if rest.as_os_str().is_empty() => "~".to_owned(),
            Ok(rest) => format!("~/{}", rest.display()),
            Err(_) => p.display().to_string(),
        },
        None => p.display().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortens_paths_under_home() {
        let home = Some(Path::new("/home/me"));
        assert_eq!(
            tilde(Path::new("/home/me/.ollama/models"), home),
            "~/.ollama/models"
        );
        assert_eq!(tilde(Path::new("/home/me"), home), "~");
        assert_eq!(tilde(Path::new("/home/me2/x"), home), "/home/me2/x");
        assert_eq!(
            tilde(Path::new("/usr/local/bin/ollama"), home),
            "/usr/local/bin/ollama"
        );
        assert_eq!(tilde(Path::new("relative.gguf"), home), "relative.gguf");
        assert_eq!(tilde(Path::new("/home/me/x"), None), "/home/me/x");
        // A home of "/" (some service accounts) must not turn every path into ~.
        assert_eq!(tilde(Path::new("/etc/x"), Some(Path::new("/"))), "/etc/x");
    }
}
