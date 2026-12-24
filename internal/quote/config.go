package quote

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"

	"vramcalc/internal/browse"
)

// Settings is the saved quote setup (~/.config/vramcalc/config.json on
// Linux, ~/Library/Application Support/vramcalc/config.json on macOS).
// It holds no API key and no reference to one.
type Settings struct {
	LLM      LLM    `json:"llm"`
	Country  string `json:"country,omitempty"`
	Currency string `json:"currency,omitempty"`
	// TimeoutMin bounds one quote, in minutes (0 = default).
	TimeoutMin int `json:"timeout_minutes,omitempty"`
	// Buyer is "consumer" (default) or "enterprise".
	Buyer string `json:"buyer,omitempty"`
	// LivePrices looks up real prices with Camoufox on retailer sites.
	LivePrices LivePrices `json:"live_prices,omitempty"`
	// CustomRetailers adds shops beyond the built-in ones.
	CustomRetailers []browse.Retailer `json:"custom_retailers,omitempty"`
}

// LivePrices is the saved browser setup. The browser is on unless it is
// turned off: the model that writes the quote drives Camoufox to read real
// prices.
type LivePrices struct {
	Off       bool     `json:"off,omitempty"`
	Retailers []string `json:"retailers,omitempty"` // names, domains or presets; empty = by buyer
	Proxy     string   `json:"proxy,omitempty"`     // http://[user:pass@]host:port (the file is 0600)
}

// RetailerSpec is the retailer list to use: the saved one, else the
// preset for the buyer type.
func (s Settings) RetailerSpec() []string {
	if len(s.LivePrices.Retailers) > 0 {
		return s.LivePrices.Retailers
	}
	if s.Buyer == "enterprise" {
		return []string{"enterprise"}
	}
	return []string{"consumer"}
}

// LiveLookup builds the live lookup from the settings (nil when disabled).
func (s Settings) LiveLookup() (*Live, error) {
	if s.LivePrices.Off {
		return nil, nil
	}
	b, err := browse.Find()
	if err != nil {
		return nil, err
	}
	rs, err := browse.Resolve(s.RetailerSpec(), s.CustomRetailers)
	if err != nil {
		return nil, err
	}
	px, err := browse.ParseProxy(s.LivePrices.Proxy)
	if err != nil {
		return nil, err
	}
	return &Live{Browser: b, Retailers: rs, Proxy: px,
		Session: func(ctx context.Context) (Driver, func(), error) {
			s, err := b.Open(ctx, browse.SessionConfig{Retailers: rs, Proxy: px, Timeout: 30})
			if err != nil {
				return nil, nil, err
			}
			return s, func() { s.Close() }, nil
		}}, nil
}

// ConfigPath is where Settings are stored.
func ConfigPath() (string, error) {
	if p := os.Getenv("VRAMCALC_CONFIG"); p != "" {
		return p, nil
	}
	dir, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "vramcalc", "config.json"), nil
}

// LoadSettings reads the saved setup; a missing file is not an error.
func LoadSettings() (Settings, error) {
	var s Settings
	p, err := ConfigPath()
	if err != nil {
		return s, err
	}
	b, err := os.ReadFile(p)
	if errors.Is(err, os.ErrNotExist) {
		return s, nil
	}
	if err != nil {
		return s, err
	}
	return s, json.Unmarshal(b, &s)
}

// Save writes the setup and returns the path.
func (s Settings) Save() (string, error) {
	p, err := ConfigPath()
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
		return "", err
	}
	b, _ := json.MarshalIndent(s, "", "  ")
	// Into a new file (mode 0600: it can hold a proxy password), then in
	// place of the old one, so that an interrupted save leaves a whole file.
	dst := p
	if real, err := filepath.EvalSymlinks(p); err == nil {
		dst = real // a config kept elsewhere and linked here stays linked
	}
	f, err := os.CreateTemp(filepath.Dir(dst), ".config-*.json")
	if err != nil {
		return "", err
	}
	defer os.Remove(f.Name()) // gone once renamed
	_, err = f.Write(append(b, '\n'))
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return "", err
	}
	return p, os.Rename(f.Name(), dst)
}
