//! Model files as Ollama blobs: hashing them, and placing them directly in a
//! local store without copying their bytes (see ADR 0003).

use std::ffi::CString;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// Read size for hashing. Large reads keep multi-GB files fast.
const HASH_CHUNK: usize = 4 * 1024 * 1024;

/// `statfs` magic numbers of filesystems with reflink support.
const BTRFS_MAGIC: i64 = 0x9123_683e;
const XFS_MAGIC: i64 = 0x5846_5342;

/// A blob's SHA-256 digest, as Ollama spells it: `sha256:<hex>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BlobDigest {
    hex: String,
}

impl BlobDigest {
    /// A digest from 64 hex digits, as the Hub publishes it.
    pub fn from_hex(hex: &str) -> Option<Self> {
        (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then(|| BlobDigest {
            hex: hex.to_ascii_lowercase(),
        })
    }

    pub fn hex(&self) -> &str {
        &self.hex
    }

    /// The file name Ollama uses for the blob in its store: `sha256-<hex>`.
    pub fn file_name(&self) -> String {
        format!("sha256-{}", self.hex)
    }
}

impl fmt::Display for BlobDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sha256:{}", self.hex)
    }
}

/// Hashes a file, calling `progress` with the number of bytes read so far.
/// When `progress` returns false, hashing stops with an `Interrupted`
/// error, so a cancelled import doesn't read the rest of a large file.
pub fn sha256_file(path: &Path, mut progress: impl FnMut(u64) -> bool) -> io::Result<BlobDigest> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0; HASH_CHUNK];
    let mut done = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        done += n as u64;
        if !progress(done) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "hashing was stopped",
            ));
        }
    }
    let hex = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(BlobDigest { hex })
}

/// How a file ended up in the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// A copy-on-write clone: an independent file sharing the same disk blocks.
    Reflink,
    /// A second name for the same file.
    Hardlink,
    /// The store already had this blob.
    AlreadyPresent,
}

/// Tries to put `src` into `blobs_dir` without copying its bytes. Returns
/// `Ok(None)` when that is not possible here and the caller should upload.
pub fn place_in_store(
    src: &Path,
    blobs_dir: &Path,
    digest: &BlobDigest,
    allow_hardlink: bool,
) -> io::Result<Option<Placement>> {
    let target = blobs_dir.join(digest.file_name());
    if target.exists() {
        return Ok(Some(Placement::AlreadyPresent));
    }
    // Neither reflinks nor hardlinks cross filesystems.
    if fs::metadata(src)?.dev() != fs::metadata(blobs_dir)?.dev() {
        return Ok(None);
    }

    if reflink_into(src, blobs_dir, &target)? {
        return Ok(Some(Placement::Reflink));
    }
    if allow_hardlink {
        // A hardlink appears under its final name in one atomic step.
        return match fs::hard_link(src, &target) {
            Ok(()) => Ok(Some(Placement::Hardlink)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                Ok(Some(Placement::AlreadyPresent))
            }
            Err(e) => Err(e),
        };
    }
    Ok(None)
}

/// Clones `src` to a temporary file next to `target`, then renames it into
/// place, so `target` never names a partial file. Returns `Ok(false)` if the
/// filesystem cannot clone.
fn reflink_into(src: &Path, dir: &Path, target: &Path) -> io::Result<bool> {
    let tmp = dir.join(format!(".armillary-{}.tmp", std::process::id()));
    let source = File::open(src)?;
    let dest = File::create_new(&tmp)?;
    // SAFETY: both descriptors are open for the duration of the call, and
    // FICLONE takes the source descriptor as its only argument.
    let result = unsafe { libc::ioctl(dest.as_raw_fd(), libc::FICLONE, source.as_raw_fd()) };
    drop(dest);
    if result != 0 {
        let _ = fs::remove_file(&tmp);
        let err = io::Error::last_os_error();
        // These mean "this filesystem or pair of files cannot clone".
        return match err.raw_os_error() {
            Some(libc::EOPNOTSUPP | libc::EXDEV | libc::EINVAL | libc::ENOTTY | libc::EPERM) => {
                Ok(false)
            }
            _ => Err(err),
        };
    }
    if let Err(e) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(true)
}

/// Removes a blob we placed, when the server turned out not to see it.
pub fn remove_placed(blobs_dir: &Path, digest: &BlobDigest) -> io::Result<()> {
    fs::remove_file(blobs_dir.join(digest.file_name()))
}

/// Whether we can write into a directory, without trying to.
pub fn is_writable(dir: &Path) -> bool {
    let Ok(c_path) = CString::new(dir.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `c_path` is a valid NUL-terminated string.
    unsafe { libc::access(c_path.as_ptr(), libc::W_OK | libc::X_OK) == 0 }
}

/// Free bytes available to unprivileged users on the filesystem of `path`.
pub fn free_space(path: &Path) -> Option<u64> {
    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: valid path string and a properly sized out-parameter.
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    Some(stat.f_bavail as u64 * stat.f_frsize as u64)
}

/// Whether the filesystem of `path` can make reflinks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReflinkSupport {
    Yes,
    /// XFS supports reflinks only when created with `reflink=1` (the
    /// default for years, but not guaranteed).
    Probably,
    No,
}

pub fn reflink_support(path: &Path) -> ReflinkSupport {
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return ReflinkSupport::No;
    };
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: valid path string and a properly sized out-parameter.
    if unsafe { libc::statfs(c_path.as_ptr(), &mut stat) } != 0 {
        return ReflinkSupport::No;
    }
    match stat.f_type as i64 {
        BTRFS_MAGIC => ReflinkSupport::Yes,
        XFS_MAGIC => ReflinkSupport::Probably,
        _ => ReflinkSupport::No,
    }
}

/// Extended attribute holding a digest verified for exactly this file.
const STAMP_XATTR: &str = "user.armillary.sha256";

/// Records a digest that was just verified (for example while
/// downloading), so importing the file later can skip hashing it again.
///
/// The record is an extended attribute tied to this exact file: device,
/// inode, size and modification time. A file that was edited, or copied or
/// unpacked from elsewhere (a new inode, even with attributes preserved),
/// no longer matches, so a stale or planted record is never trusted.
/// Filesystems without user attributes refuse; callers can ignore that,
/// and the file is simply hashed again when it is imported.
pub fn stamp_digest(path: &Path, digest: &BlobDigest) -> io::Result<()> {
    let meta = fs::metadata(path)?;
    let value = format!("{} {}", digest.hex, identity(&meta));
    set_xattr(path, STAMP_XATTR, value.as_bytes())
}

/// The digest [`stamp_digest`] recorded, if the file is still the same one.
pub fn stamped_digest(path: &Path) -> Option<BlobDigest> {
    let meta = fs::metadata(path).ok()?;
    let value = get_xattr(path, STAMP_XATTR)?;
    let (hex, rest) = std::str::from_utf8(&value).ok()?.split_once(' ')?;
    (rest == identity(&meta)).then_some(())?;
    BlobDigest::from_hex(hex)
}

fn identity(meta: &fs::Metadata) -> String {
    format!(
        "{} {} {} {}.{:09}",
        meta.dev(),
        meta.ino(),
        meta.size(),
        meta.mtime(),
        meta.mtime_nsec()
    )
}

/// Longest attribute value read back; ours are well under this.
const MAX_XATTR: usize = 4096;

/// Sets a user extended attribute on a file (not following symlinks is
/// unnecessary here: callers pass files they created).
pub(crate) fn set_xattr(path: &Path, name: &str, value: &[u8]) -> io::Result<()> {
    let c_path = CString::new(path.as_os_str().as_bytes())?;
    let c_name = CString::new(name)?;
    // SAFETY: valid C strings and a buffer of the given length.
    let rc = unsafe {
        libc::setxattr(
            c_path.as_ptr(),
            c_name.as_ptr(),
            value.as_ptr().cast(),
            value.len(),
            0,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Reads a user extended attribute, or `None` if it is missing, too long
/// or unsupported.
pub(crate) fn get_xattr(path: &Path, name: &str) -> Option<Vec<u8>> {
    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let c_name = CString::new(name).ok()?;
    let mut buf = vec![0u8; MAX_XATTR];
    // SAFETY: valid C strings and a buffer of the given length.
    let n = unsafe {
        libc::getxattr(
            c_path.as_ptr(),
            c_name.as_ptr(),
            buf.as_mut_ptr().cast(),
            buf.len(),
        )
    };
    let n = usize::try_from(n).ok()?;
    buf.truncate(n);
    Some(buf)
}

/// The `blobs` directory of a store.
pub fn blobs_dir(store: &Path) -> PathBuf {
    store.join("blobs")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ldc-blob-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn stamped_digest_belongs_to_one_exact_file() {
        let dir = temp_dir("stamp");
        let file = dir.join("model.gguf");
        fs::write(&file, b"weights").unwrap();
        let digest = sha256_file(&file, |_| true).unwrap();
        assert_eq!(stamped_digest(&file), None);

        if let Err(e) = stamp_digest(&file, &digest) {
            eprintln!("skipping: no user xattrs in {}: {e}", dir.display());
            return;
        }
        assert_eq!(stamped_digest(&file), Some(digest.clone()));

        // Renaming keeps the file, and the record.
        let renamed = dir.join("renamed.gguf");
        fs::rename(&file, &renamed).unwrap();
        assert_eq!(stamped_digest(&renamed), Some(digest.clone()));

        // A copy with the attribute carried along is a different file.
        let copy = dir.join("copy.gguf");
        fs::copy(&renamed, &copy).unwrap();
        let value = get_xattr(&renamed, STAMP_XATTR).unwrap();
        set_xattr(&copy, STAMP_XATTR, &value).unwrap();
        assert_eq!(stamped_digest(&copy), None);

        // So is the same file after an edit.
        fs::write(&renamed, b"other weights").unwrap();
        assert_eq!(stamped_digest(&renamed), None);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn digests_come_from_64_hex_digits() {
        let hex = "7BCFCA74279608552011D3C4D11E9298934502FFA410EB21B9047A6276B87BA6";
        let digest = BlobDigest::from_hex(hex).unwrap();
        assert_eq!(digest.hex(), hex.to_ascii_lowercase());
        assert_eq!(BlobDigest::from_hex("abc"), None);
        assert_eq!(BlobDigest::from_hex(&"g".repeat(64)), None);
    }

    #[test]
    fn hashing_stops_when_told() {
        let dir = temp_dir("hash-stop");
        let file = dir.join("big");
        fs::write(&file, vec![0u8; HASH_CHUNK * 3]).unwrap();
        let mut calls = 0;
        let err = sha256_file(&file, |_| {
            calls += 1;
            false
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        assert_eq!(calls, 1);
    }

    #[test]
    fn hashes_files_like_sha256sum() {
        let dir = temp_dir("hash");
        let file = dir.join("f");
        fs::write(&file, "hello\n").unwrap();
        let mut seen = 0;
        let digest = sha256_file(&file, |n| {
            seen = n;
            true
        })
        .unwrap();
        assert_eq!(
            digest.to_string(),
            "sha256:5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
        );
        assert_eq!(
            digest.file_name(),
            "sha256-5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
        );
        assert_eq!(seen, 6);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn places_files_without_copying() {
        let dir = temp_dir("place");
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let src = dir.join("model.gguf");
        fs::write(&src, "GGUF data").unwrap();
        let digest = sha256_file(&src, |_| true).unwrap();
        let target = blobs.join(digest.file_name());

        let support = reflink_support(&dir);
        let placed = place_in_store(&src, &blobs, &digest, true).unwrap();
        match support {
            ReflinkSupport::Yes => assert_eq!(placed, Some(Placement::Reflink)),
            _ => assert!(matches!(
                placed,
                Some(Placement::Reflink | Placement::Hardlink)
            )),
        }
        assert_eq!(fs::read(&target).unwrap(), b"GGUF data");
        // No temporary file is left behind.
        assert_eq!(fs::read_dir(&blobs).unwrap().count(), 1);

        assert_eq!(
            place_in_store(&src, &blobs, &digest, true).unwrap(),
            Some(Placement::AlreadyPresent)
        );
        remove_placed(&blobs, &digest).unwrap();
        assert!(!target.exists());
        assert!(src.exists(), "the original must never be touched");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn without_reflink_or_link_permission_asks_for_upload() {
        let dir = temp_dir("nolink");
        let blobs = dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let src = dir.join("model.gguf");
        fs::write(&src, "x").unwrap();
        let digest = sha256_file(&src, |_| true).unwrap();
        if reflink_support(&dir) == ReflinkSupport::No {
            assert_eq!(place_in_store(&src, &blobs, &digest, false).unwrap(), None);
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reports_free_space_and_writability() {
        let dir = temp_dir("space");
        assert!(free_space(&dir).unwrap() > 0);
        assert!(is_writable(&dir));
        assert!(!is_writable(Path::new("/proc/1")));
        fs::remove_dir_all(&dir).unwrap();
    }
}
