# Starting the Presentation

## 1. Start the server

In a terminal, from the `presentation/` folder:

```bash
cd "/Users/alexanderkranz/University/Bachelor Thesis/low-dimensional-control-from-lqr-to-rl/presentation"
python3 -c "
import http.server as s
class H(s.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-store'); super().end_headers()
s.ThreadingHTTPServer(('', 8000), H).serve_forever()"
```

This serves the deck with caching switched off, so the browser always loads the latest files.
Stop it with `Ctrl + C`.

## 2. Open the deck

Open <http://localhost:8000> in Chrome. If the URL ends in `#…`, remove it (or press `Home`) to start at
the title.

## 3. Open the presenter view

Press `S` in the deck window. The presenter view opens in its own window and follows the deck:
the current slide, the cues of the scene (the current click in white, later clicks dimmed with `▸`, reminders in
orange), the next scene on the last click of a scene, and along the top the clock against 30:00, the clicks and
the time spent in the current part against its budget, and whether you are ahead or behind the plan.
The timer starts on the first click; `T` resets it.

## 4. Arrange the two screens

1. Move the deck window to the projector and press `F` for fullscreen.
2. Keep the presenter window on the laptop screen and make it fullscreen (green button or `Ctrl + Cmd + F`).
3. Click once into the deck window, so that the clicker keys go there (the presenter window also
   accepts `→` and `←`).

## Keys in the deck

| Key | Action |
| --- | --- |
| `→`, `Space`, `PageDown` | next step |
| `←`, `PageUp` | previous step |
| `R` | replay the animation of the current step |
| `G` | jump grid of all scenes, including the backup (arrows + `Enter`, `Esc` to close) |
| `S` | presenter view |
| `F` | fullscreen |
| `Home` / `End` | first / last step |

After the closing scene, the next click opens the backup overview: click a panel with the mouse to open
a topic; at its end, the next click returns to the overview.

## If something looks outdated

- Reload with `Cmd + Shift + R`, and reopen the presenter view with `S`.
- A bookmarked `#number` points to a step number, which changes when scenes are added; press `Home`.

## PDF fallback

```bash
node tools/export_pdf.mjs            # export/defense.pdf, with backup
node tools/export_pdf.mjs --main     # export/defense-main.pdf, main talk only
```
