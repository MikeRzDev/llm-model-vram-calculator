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
	VRAM    int64  `json:"vram_bytes"` // total usable GPU memory across all GPUs (PerGPU × GPUs)
	GPUs    int    `json:"gpus"`
	GPUName string `json:"gpu_name,omitempty"`
	RAM     int64  `json:"ram_bytes"`
	Unified bool   `json:"unified_memory"` // Apple Silicon: GPU uses system RAM
	Source  string `json:"source"`
}

// PerGPU is the memory of one GPU. People size a machine by its cards
// ("4× 80 GB"), so this is what settings and flags take; VRAM is the total.
func (h Hardware) PerGPU() int64 { return h.VRAM / int64(max(h.GPUs, 1)) }

// SetGPUs describes n GPUs with perGPU bytes each. Zero of either is no GPU.
// The card's name is kept, with its count.
func (h *Hardware) SetGPUs(n int, perGPU int64) {
	name := h.GPUName
	if i := strings.Index(name, "× "); i > 0 {
		if _, err := strconv.Atoi(name[:i]); err == nil {
			name = name[i+len("× "):]
		}
	}
	if n <= 0 || perGPU <= 0 {
		h.GPUs, h.VRAM, h.GPUName = 0, 0, ""
		return
	}
	h.GPUs, h.VRAM, h.GPUName = n, perGPU*int64(n), name
	if n > 1 && name != "" {
		h.GPUName = strconv.Itoa(n) + "× " + name
	}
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
			if v, err := run("sw_vers", "-productVersion"); err == nil {
				major, _ := strconv.Atoi(strings.SplitN(v, ".", 2)[0])
				legacyMetal = major > 0 && major < 26
			}
			h.VRAM = MetalBudget(h.RAM)
			// Ask Metal itself: the rule has changed between macOS releases.
			if s, err := run("osascript", "-l", "JavaScript", "-e",
				`ObjC.import("Metal"); $.MTLCreateSystemDefaultDevice().recommendedMaxWorkingSetSize`); err == nil {
				if v, _ := strconv.ParseInt(s, 10, 64); v > 0 && v <= h.RAM {
					h.VRAM = v
				}
			}
			if s, err := run("sysctl", "-n", "iogpu.wired_limit_mb"); err == nil {
				if mb, _ := strconv.ParseInt(s, 10, 64); mb > 0 {
					h.VRAM = mb << 20 // raised by the user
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

// legacyMetal is set by Detect on a Mac running macOS 15 or earlier.
var legacyMetal bool

// metalPage is the granularity of the limit (one 16 KiB page).
const metalPage = 16384

// metalShare is the share of RAM that macOS 26 and later grant the GPU by
// default, read from recommendedMaxWorkingSetSize in logs of 8 GB to 512 GB
// machines: 2/3 below 16 GB, rising in steps to 29/32 at 512 GB.
func metalShare(ram int64) (num, den int64) {
	switch {
	case ram < 16*GB:
		return 2, 3
	case ram < 32*GB:
		return 37, 50 // 0.74
	case ram < 64*GB:
		return 39, 50 // 0.78
	case ram < 128*GB:
		return 81, 100
	case ram < 256*GB:
		return 21, 25 // 0.84
	case ram < 512*GB:
		return 87, 100
	}
	return 29, 32 // 0.90625
}

// MetalBudget is the default GPU working-set limit of an Apple Silicon Mac
// with ram bytes of memory (Metal's recommendedMaxWorkingSetSize). On this
// machine it follows the installed macOS; elsewhere it is the rule of macOS
// 26 and later.
func MetalBudget(ram int64) int64 {
	if legacyMetal {
		return MetalBudgetLegacy(ram)
	}
	num, den := metalShare(ram)
	return (ram/metalPage*num + den - 1) / den * metalPage
}

// MetalBudgetLegacy is the rule of macOS 15 and earlier: 2/3 of RAM below
// 36 GB, 3/4 from 36 GB up.
func MetalBudgetLegacy(ram int64) int64 {
	num, den := int64(2), int64(3)
	if ram >= 36*GB {
		num, den = 3, 4
	}
	return (ram/metalPage*num + den - 1) / den * metalPage
}

// IsDefaultMetalBudget reports whether vram is a default limit for ram, as
// opposed to one the user set.
func IsDefaultMetalBudget(ram, vram int64) bool {
	num, den := metalShare(ram)
	return vram == MetalBudget(ram) || vram == MetalBudgetLegacy(ram) || vram == (ram/metalPage*num+den-1)/den*metalPage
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
