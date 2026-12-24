//go:build !unix

package quote

import (
	"os/exec"
	"time"
)

// killTree bounds the wait for cmd's output once its context ends; only cmd
// itself is killed here.
func killTree(cmd *exec.Cmd) { cmd.WaitDelay = 5 * time.Second }
