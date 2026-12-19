//! GPU memory and system RAM, read without root.
//!
//! AMD cards report VRAM through sysfs (amdgpu's `mem_info_vram_*`).
//! NVIDIA cards are read with `nvidia-smi`; that path has unit tests on
//! sample output but has not been run on real NVIDIA hardware. Other GPUs
//! are not reported yet.

use std::fs;
use std::path::Path;
use std::time::Duration;

use tokio::process::Command;

const AMD_VENDOR: &str = "0x1002";
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(3);

/// One GPU's dedicated memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuMemory {
    pub name: String,
    pub total: u64,
    pub used: u64,
}

/// System RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ram {
    pub total: u64,
    /// What new allocations can get without swapping (`MemAvailable`).
    pub available: u64,
}

/// Every GPU whose memory we can read: AMD from sysfs, then NVIDIA.
pub async fn gpus() -> Vec<GpuMemory> {
    let mut gpus = amd_gpus(
        Path::new("/sys/class/drm"),
        Path::new("/usr/share/hwdata/pci.ids"),
    );
    gpus.extend(nvidia_gpus().await);
    gpus
}

fn amd_gpus(drm: &Path, pci_ids: &Path) -> Vec<GpuMemory> {
    let Ok(entries) = fs::read_dir(drm) else {
        return Vec::new();
    };
    let mut cards: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        // card0, card1, ... but not connectors such as card1-DP-1.
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_prefix("card"))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect();
    cards.sort();

    let pci_names = fs::read_to_string(pci_ids).unwrap_or_default();
    cards
        .iter()
        .filter_map(|card| {
            let device = card.join("device");
            let read = |file: &str| {
                fs::read_to_string(device.join(file))
                    .ok()
                    .map(|s| s.trim().to_owned())
            };
            if read("vendor")? != AMD_VENDOR {
                return None;
            }
            let total = read("mem_info_vram_total")?.parse().ok()?;
            let used = read("mem_info_vram_used")?.parse().ok()?;
            let name = read("product_name")
                .filter(|n| !n.is_empty())
                .or_else(|| read("device").and_then(|id| pci_device_name(&pci_names, "1002", &id)))
                .unwrap_or_else(|| "AMD GPU".to_owned());
            Some(GpuMemory { name, total, used })
        })
        .collect()
}

/// Looks up a device in the `pci.ids` database that `lspci` uses: vendor
/// lines start in column 0, their devices are indented by one tab.
fn pci_device_name(pci_ids: &str, vendor: &str, device: &str) -> Option<String> {
    let device = device.trim_start_matches("0x").to_ascii_lowercase();
    let mut in_vendor = false;
    for line in pci_ids.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        if !line.starts_with('\t') {
            in_vendor = line.starts_with(vendor);
            continue;
        }
        if in_vendor && !line.starts_with("\t\t") {
            let entry = &line[1..];
            if let Some(name) = entry.strip_prefix(&device) {
                return Some(name.trim().to_owned());
            }
        }
    }
    None
}

async fn nvidia_gpus() -> Vec<GpuMemory> {
    let child = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(NVIDIA_SMI_TIMEOUT, child).await {
        Ok(Ok(output)) if output.status.success() => {
            parse_nvidia_smi(&String::from_utf8_lossy(&output.stdout))
        }
        _ => Vec::new(),
    }
}

/// Parses `name, total MiB, used MiB` lines.
fn parse_nvidia_smi(text: &str) -> Vec<GpuMemory> {
    const MIB: u64 = 1024 * 1024;
    text.lines()
        .filter_map(|line| {
            let mut fields = line.rsplitn(3, ',').map(str::trim);
            let used: u64 = fields.next()?.parse().ok()?;
            let total: u64 = fields.next()?.parse().ok()?;
            let name = fields.next()?.to_owned();
            Some(GpuMemory {
                name,
                total: total * MIB,
                used: used * MIB,
            })
        })
        .collect()
}

/// Memory free right now for a quick fit hint: the first GPU's unused
/// memory and available RAM, in bytes (0 when unknown).
pub async fn free_now() -> (u64, u64) {
    let gpu = gpus()
        .await
        .into_iter()
        .next()
        .map_or(0, |g| g.total.saturating_sub(g.used));
    (gpu, ram().map_or(0, |r| r.available))
}

pub fn ram() -> Option<Ram> {
    parse_meminfo(&fs::read_to_string("/proc/meminfo").ok()?)
}

fn parse_meminfo(text: &str) -> Option<Ram> {
    let kib = |key: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(key))?;
        line.split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()
            .map(|v| v * 1024)
    };
    Some(Ram {
        total: kib("MemTotal:")?,
        available: kib("MemAvailable:")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PCI_IDS: &str = "# comment\n\
        1002  Advanced Micro Devices, Inc. [AMD/ATI]\n\
        \t744c  Navi 31 [Radeon RX 7900 XT/7900 XTX]\n\
        \t747e  Navi 32 [Radeon RX 7700 XT / 7800 XT]\n\
        \t\t1002 0e3b  Some subsystem\n\
        10de  NVIDIA Corporation\n\
        \t747e  Not this one\n";

    #[test]
    fn finds_pci_device_names() {
        assert_eq!(
            pci_device_name(PCI_IDS, "1002", "0x747E").as_deref(),
            Some("Navi 32 [Radeon RX 7700 XT / 7800 XT]")
        );
        assert_eq!(pci_device_name(PCI_IDS, "1002", "0x9999"), None);
    }

    #[test]
    fn reads_amd_cards_from_sysfs() {
        let root = std::env::temp_dir().join(format!("ldc-drm-{}", std::process::id()));
        let card = root.join("drm/card1/device");
        fs::create_dir_all(&card).unwrap();
        fs::create_dir_all(root.join("drm/card1-DP-1")).unwrap();
        fs::write(card.join("vendor"), "0x1002\n").unwrap();
        fs::write(card.join("device"), "0x747e\n").unwrap();
        fs::write(card.join("mem_info_vram_total"), "12868124672\n").unwrap();
        fs::write(card.join("mem_info_vram_used"), "1571921920\n").unwrap();
        let ids = root.join("pci.ids");
        fs::write(&ids, PCI_IDS).unwrap();

        let gpus = amd_gpus(&root.join("drm"), &ids);
        assert_eq!(
            gpus,
            vec![GpuMemory {
                name: "Navi 32 [Radeon RX 7700 XT / 7800 XT]".into(),
                total: 12_868_124_672,
                used: 1_571_921_920,
            }]
        );

        // An NVIDIA card in sysfs is left to nvidia-smi.
        fs::write(card.join("vendor"), "0x10de\n").unwrap();
        assert!(amd_gpus(&root.join("drm"), &ids).is_empty());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn parses_nvidia_smi_output() {
        let out =
            "NVIDIA GeForce RTX 4090, 24564, 1234\nNVIDIA RTX A6000, Server Edition, 49140, 0\n";
        let gpus = parse_nvidia_smi(out);
        assert_eq!(
            gpus[0],
            GpuMemory {
                name: "NVIDIA GeForce RTX 4090".into(),
                total: 24564 << 20,
                used: 1234 << 20
            }
        );
        // A comma inside the name is kept.
        assert_eq!(gpus[1].name, "NVIDIA RTX A6000, Server Edition");
        assert!(parse_nvidia_smi("garbage\n").is_empty());
    }

    #[test]
    fn parses_meminfo() {
        let text = "MemTotal:       32768288 kB\nMemFree:         6600000 kB\nMemAvailable:   24106380 kB\n";
        assert_eq!(
            parse_meminfo(text),
            Some(Ram {
                total: 32_768_288 * 1024,
                available: 24_106_380 * 1024
            })
        );
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n"), None);
    }
}
