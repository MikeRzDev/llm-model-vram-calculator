// Package hw detects local GPU memory and system RAM.
package hw

import (
	"bufio"
	"context"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"time"
)

// GB is 2^30 bytes (GiB), the unit tools report memory in.
const GB = 1 << 30

// Hardware describes the memory available for inference.
type Hardware struct {
	VRAM    int64  `json:"vram_bytes"` // total usable GPU memory across all GPUs
	GPUs    int    `json:"gpus"`
	GPUName string `json:"gpu_name,omitempty"`
	RAM     int64  `json:"ram_bytes"`
	Unified bool   `json:"unified_memory"` // Apple Silicon: GPU uses system RAM
	Source  string `json:"source"`
}

func run(name string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, name, args...).Output()
	return strings.TrimSpace(string(out)), err
}

// Detect inspects the local machine. It never fails; unknown values are 0.
func Detect() Hardware {
	h := Hardware{Source: "auto-detected"}
	switch runtime.GOOS {
	case "darwin":
		if s, err := run("sysctl", "-n", "hw.memsize"); err == nil {
			h.RAM, _ = strconv.ParseInt(s, 10, 64)
		}
		if runtime.GOARCH == "arm64" {
			h.Unified = true
			h.GPUs = 1
			brand, _ := run("sysctl", "-n", "machdep.cpu.brand_string")
			h.GPUName = brand
			h.VRAM = MetalBudget(h.RAM)
			if s, err := run("sysctl", "-n", "iogpu.wired_limit_mb"); err == nil {
				if mb, _ := strconv.ParseInt(s, 10, 64); mb > 0 {
					h.VRAM = mb << 20
				}
			}
		}
	case "linux":
		h.RAM = linuxMemTotal()
	case "windows":
		// RAM detection on Windows is left to the user (--ram).
	}
	if !h.Unified {
		detectNvidia(&h)
	}
	return h
}

// MetalBudget is the default GPU working-set limit macOS grants on Apple
// Silicon (~2/3 of RAM up to 36 GB, ~3/4 above).
func MetalBudget(ram int64) int64 {
	if ram <= 36*GB {
		return ram * 2 / 3
	}
	return ram * 3 / 4
}

func linuxMemTotal() int64 {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "MemTotal:") {
			fs := strings.Fields(line)
			if len(fs) >= 2 {
				kb, _ := strconv.ParseInt(fs[1], 10, 64)
				return kb << 10
			}
		}
	}
	return 0
}

func detectNvidia(h *Hardware) {
	out, err := run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits")
	if err != nil || out == "" {
		return
	}
	for _, line := range strings.Split(out, "\n") {
		parts := strings.Split(line, ",")
		if len(parts) < 2 {
			continue
		}
		mib, err := strconv.ParseInt(strings.TrimSpace(parts[1]), 10, 64)
		if err != nil {
			continue
		}
		h.GPUs++
		h.VRAM += mib << 20
		if h.GPUName == "" {
			h.GPUName = strings.TrimSpace(parts[0])
		}
	}
	if h.GPUs > 1 {
		h.GPUName = strconv.Itoa(h.GPUs) + "× " + h.GPUName
	}
}
