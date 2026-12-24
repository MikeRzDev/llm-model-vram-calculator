//go:build unix

package quote

import (
	"os/exec"
	"syscall"
	"time"
)

// killTree makes the end of cmd's context end everything cmd started, not
// just cmd: an agent CLI can be a wrapper around the real program, which
// would go on browsing and spending, and hold the output pipe open.
func killTree(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) }
	cmd.WaitDelay = 5 * time.Second
}
