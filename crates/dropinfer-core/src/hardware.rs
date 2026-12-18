use serde::{Deserialize, Serialize};
use std::process::Command;

/// Discovered GPU device capabilities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDevice {
    pub index: u32,
    pub name: String,
    pub backend: GpuBackend,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackend {
    Cuda,
    Metal,
    Vulkan,
    Rocm,
}

/// Complete snapshot of host compute and memory resources.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_logical_cores: usize,
    pub cpu_isa_features: Vec<String>,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub gpus: Vec<GpuDevice>,
}

impl HardwareProfile {
    /// Total free VRAM across detected GPUs.
    pub fn total_free_vram_bytes(&self) -> u64 {
        self.gpus.iter().map(|g| g.free_vram_bytes).sum()
    }

    /// Total dedicated VRAM across detected GPUs.
    pub fn total_vram_bytes(&self) -> u64 {
        self.gpus.iter().map(|g| g.total_vram_bytes).sum()
    }

    /// Probe the current host hardware safely without requiring elevated privileges.
    pub fn detect() -> Self {
        let os = std::env::consts::OS.to_string();
        let arch = std::env::consts::ARCH.to_string();
        let cpu_logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);

        let cpu_isa_features = detect_isa_features();
        let (total_ram_bytes, available_ram_bytes) = detect_system_memory();
        let gpus = detect_gpus(&os, total_ram_bytes);

        Self {
            os,
            arch,
            cpu_logical_cores,
            cpu_isa_features,
            total_ram_bytes,
            available_ram_bytes,
            gpus,
        }
    }
}

fn detect_isa_features() -> Vec<String> {
    let mut feats = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            feats.push("avx2".to_string());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            feats.push("fma".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            feats.push("avx512f".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        feats.push("neon".to_string());
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            if cpuinfo.contains("asimddp") || cpuinfo.contains("dotprod") {
                feats.push("dotprod".to_string());
            }
            if cpuinfo.contains("fphp") || cpuinfo.contains("asimdhp") {
                feats.push("fp16".to_string());
            }
            if cpuinfo.contains("i8mm") {
                feats.push("i8mm".to_string());
            }
        }
    }
    feats
}

fn detect_system_memory() -> (u64, u64) {
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let mut total_kb: u64 = 0;
        let mut avail_kb: u64 = 0;
        let mut free_kb: u64 = 0;
        for line in meminfo.lines() {
            let mut parts = line.split_whitespace();
            let key = parts.next().unwrap_or("");
            let val: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            match key {
                "MemTotal:" => total_kb = val,
                "MemAvailable:" => avail_kb = val,
                "MemFree:" => free_kb = val,
                _ => {}
            }
        }
        if total_kb > 0 {
            let effective_avail = if avail_kb > 0 { avail_kb } else { free_kb };
            return (total_kb * 1024, effective_avail * 1024);
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(s) = String::from_utf8(out.stdout) {
                if let Ok(total) = s.trim().parse::<u64>() {
                    return (total, (total as f64 * 0.70) as u64);
                }
            }
        }
    }

    // Safe fallback if OS memory counters are unavailable.
    let fallback = 8 * 1024 * 1024 * 1024;
    (fallback, fallback / 2)
}

fn detect_gpus(os: &str, total_ram_bytes: u64) -> Vec<GpuDevice> {
    let mut devices = Vec::new();

    // Probe NVIDIA CUDA GPUs via nvidia-smi if available.
    if let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if output.status.success() {
            if let Ok(text) = String::from_utf8(output.stdout) {
                for line in text.lines() {
                    let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                    if cols.len() == 4 {
                        let index = cols[0].parse::<u32>().unwrap_or(0);
                        let name = cols[1].to_string();
                        let total_mb = cols[2].parse::<u64>().unwrap_or(0);
                        let free_mb = cols[3].parse::<u64>().unwrap_or(0);
                        devices.push(GpuDevice {
                            index,
                            name,
                            backend: GpuBackend::Cuda,
                            total_vram_bytes: total_mb * 1024 * 1024,
                            free_vram_bytes: free_mb * 1024 * 1024,
                        });
                    }
                }
            }
        }
    }

    // On macOS Apple Silicon, unified memory is directly addressable via Metal.
    if devices.is_empty() && os == "macos" && std::env::consts::ARCH == "aarch64" {
        let unified_budget = (total_ram_bytes as f64 * 0.75) as u64;
        devices.push(GpuDevice {
            index: 0,
            name: "Apple Silicon Unified Metal GPU".to_string(),
            backend: GpuBackend::Metal,
            total_vram_bytes: total_ram_bytes,
            free_vram_bytes: unified_budget,
        });
    }

    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_detection_returns_positive_cores_and_memory() {
        let hw = HardwareProfile::detect();
        assert!(hw.cpu_logical_cores >= 1);
        assert!(hw.total_ram_bytes > 0);
        assert!(hw.available_ram_bytes > 0);
    }
}
