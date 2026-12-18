//! Starting and stopping an `ollama serve` that Armillary owns (ADR 0005).
//!
//! `ollama serve` starts a `llama-server` child for each loaded model. To
//! stop all of them and nothing else, the server is started as the leader
//! of a new process group, and stop signals go to that group only. Any
//! process outside it, such as a server started in a terminal, is never
//! signalled.

use std::io;
use std::path::Path;
use std::process::{ExitStatus, Stdio};
use std::time::Duration;

use tokio::process::{Child, ChildStderr, ChildStdout, Command};

use super::settings::{MANAGED_VARS, ServerSettings};

/// A running `ollama serve` that this process started.
#[derive(Debug)]
pub struct OwnServer {
    child: Child,
    /// Also the process group id, since the server leads its own group.
    pid: u32,
}

impl OwnServer {
    /// Starts `binary serve` with `settings`. Ollama logs to stderr; take
    /// both pipes with [`OwnServer::take_output`] and read them, or the
    /// server blocks once a pipe fills up.
    ///
    /// Call this from a thread that lives as long as the server should:
    /// Linux sends the server SIGTERM when the thread that started it ends
    /// (`PR_SET_PDEATHSIG`), which also covers the app crashing.
    pub fn spawn(binary: &Path, settings: &ServerSettings) -> io::Result<Self> {
        let mut command = Command::new(binary);
        command
            .arg("serve")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .kill_on_drop(true);
        for var in MANAGED_VARS {
            command.env_remove(var);
        }
        command.envs(settings.env());

        let parent = std::process::id();
        // SAFETY: runs in the child between fork and exec, where only
        // async-signal-safe calls are allowed: prctl, getppid and building
        // an io::Error from an errno (no allocation) all are.
        unsafe {
            command.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(io::Error::last_os_error());
                }
                // The parent may have died before prctl took effect.
                if libc::getppid() as u32 != parent {
                    return Err(io::Error::from_raw_os_error(libc::ESRCH));
                }
                Ok(())
            });
        }

        let child = command.spawn()?;
        let pid = child
            .id()
            .ok_or_else(|| io::Error::other("the server exited at once"))?;
        Ok(OwnServer { child, pid })
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn take_output(&mut self) -> (Option<ChildStdout>, Option<ChildStderr>) {
        (self.child.stdout.take(), self.child.stderr.take())
    }

    /// `Some` once the server has exited by itself.
    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        let status = self.child.try_wait()?;
        if status.is_some() {
            self.kill_leftovers();
        }
        Ok(status)
    }

    /// Waits for the server to exit by itself.
    pub async fn wait(&mut self) -> io::Result<ExitStatus> {
        let status = self.child.wait().await?;
        self.kill_leftovers();
        Ok(status)
    }

    /// Asks the server and its runners to stop, and kills them if they
    /// are still running after `grace`.
    pub async fn stop(&mut self, grace: Duration) -> io::Result<ExitStatus> {
        if let Some(status) = self.child.try_wait()? {
            self.kill_leftovers();
            return Ok(status);
        }
        self.signal_group(libc::SIGTERM);
        let status = match tokio::time::timeout(grace, self.child.wait()).await {
            Ok(status) => status?,
            Err(_) => {
                self.signal_group(libc::SIGKILL);
                self.child.wait().await?
            }
        };
        self.kill_leftovers();
        Ok(status)
    }

    /// Runners outlive a server that crashed. Called right after the
    /// server is reaped: while any runner is alive the kernel keeps the
    /// group id reserved, so it cannot name someone else's processes. If
    /// none is left the signal finds no one.
    fn kill_leftovers(&self) {
        self.signal_group(libc::SIGKILL);
    }

    fn signal_group(&self, signal: libc::c_int) {
        let Ok(pgid) = libc::pid_t::try_from(self.pid) else {
            return;
        };
        // A pgid of 0 or 1 would mean our own group or every process.
        if pgid > 1 {
            // SAFETY: kill has no memory-safety preconditions. A negative
            // pid targets exactly the process group we created.
            unsafe {
                libc::kill(-pgid, signal);
            }
        }
    }
}

/// "exit code 1", "killed by signal 9 (SIGKILL)" and so on.
pub fn describe_exit(status: ExitStatus) -> String {
    use std::os::unix::process::ExitStatusExt;
    if let Some(code) = status.code() {
        return format!("exit code {code}");
    }
    match status.signal() {
        Some(signal) => {
            let name = match signal {
                libc::SIGTERM => " (SIGTERM)",
                libc::SIGKILL => " (SIGKILL, often the out-of-memory killer)",
                libc::SIGSEGV => " (SIGSEGV, a crash)",
                libc::SIGABRT => " (SIGABRT, a crash)",
                _ => "",
            };
            format!("killed by signal {signal}{name}")
        }
        None => "stopped".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::ExitStatusExt;

    #[test]
    fn describes_exits() {
        assert_eq!(describe_exit(ExitStatus::from_raw(1 << 8)), "exit code 1");
        assert!(describe_exit(ExitStatus::from_raw(9)).contains("SIGKILL"));
    }

    /// A shell script stands in for `ollama`: it starts a child (like a
    /// runner) and ignores nothing, so stopping must end both.
    #[tokio::test]
    async fn stop_ends_the_whole_group() {
        let dir = std::env::temp_dir().join(format!("armillary-proc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("fake-ollama");
        std::fs::write(
            &script,
            "#!/bin/sh\necho \"serve $1 KV=$OLLAMA_KV_CACHE_TYPE DEBUG=$OLLAMA_DEBUG\"\nsleep 300 &\necho $! > \"$(dirname \"$0\")/runner.pid\"\nwait\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let settings = ServerSettings {
            kv_cache_type: Some("q8_0".into()),
            ..Default::default()
        };
        let mut server = OwnServer::spawn(&script, &settings).unwrap();
        let (stdout, _) = server.take_output();
        let mut lines =
            tokio::io::AsyncBufReadExt::lines(tokio::io::BufReader::new(stdout.unwrap()));
        let first = lines.next_line().await.unwrap().unwrap();
        // Managed variables not in the settings are removed, not inherited.
        assert_eq!(first, "serve serve KV=q8_0 DEBUG=");

        let runner_pid = loop {
            if let Ok(text) = std::fs::read_to_string(dir.join("runner.pid"))
                && let Ok(pid) = text.trim().parse::<i32>()
            {
                break pid;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let status = server.stop(Duration::from_secs(5)).await.unwrap();
        assert!(!status.success());
        tokio::time::sleep(Duration::from_millis(100)).await;
        // SAFETY: signal 0 only checks whether the process exists.
        let runner_alive = unsafe { libc::kill(runner_pid, 0) } == 0
            && !std::fs::read_to_string(format!("/proc/{runner_pid}/stat"))
                .unwrap_or_default()
                .contains(") Z ");
        assert!(!runner_alive, "the runner outlived the server");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
