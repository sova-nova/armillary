//! Files that look like they hold secrets. Reading one asks you first,
//! and searching skips them, so a key or password only reaches the model
//! when you say so.
//!
//! The list matches on the file name (plus `.git/config`, where remote
//! URLs can carry tokens). It errs on the side of asking: an
//! `.env.example` asks too, which costs one click.

use std::path::Path;

/// File names matched whole.
const NAMES: &[&str] = &[
    ".env",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_ecdsa_sk",
    "id_ed25519_sk",
];

/// Name prefixes: `.env.local`, `credentials.json`, `.credentials`.
const PREFIXES: &[&str] = &[".env.", "credentials", ".credentials"];

/// Extensions: private keys and password databases.
const EXTENSIONS: &[&str] = &["pem", "key", "kdbx"];

/// Whether `path` (relative to the workspace, or absolute) looks secret.
pub fn is_secret(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if NAMES.contains(&lower.as_str()) || PREFIXES.iter().any(|p| lower.starts_with(p)) {
        return true;
    }
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
    {
        return true;
    }
    lower == "config"
        && path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|p| p == ".git")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spots_secret_looking_files() {
        for secret in [
            ".env",
            "app/.env.local",
            ".env.example",
            "id_rsa",
            "/home/u/.ssh/id_ed25519",
            "server.pem",
            "tls/private.KEY",
            "vault.kdbx",
            "credentials.json",
            ".aws/credentials",
            ".git/config",
        ] {
            assert!(is_secret(Path::new(secret)), "{secret}");
        }
        for plain in [
            "src/main.rs",
            "id_rsa.pub",
            "identity.rs",
            "config",
            "src/config.rs",
            ".github/config",
            "keys.md",
            "environment.yml",
        ] {
            assert!(!is_secret(Path::new(plain)), "{plain}");
        }
    }
}
