# Wyrmspan Bot — Running Instructions

## Prerequisites

Make sure you have pulled both required Ollama models (one-time setup):
```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

---

## Step 1 — Find your Mac's local IP
```bash
ipconfig getifaddr en0
```
Note this IP (e.g. `192.168.1.42`). You'll need it for other devices.

---

## Step 2 — Start Ollama (Terminal tab 1)
```bash
pkill ollama && OLLAMA_HOST=0.0.0.0 OLLAMA_ORIGINS="*" ollama serve
```
Keep this tab open and running.

---

## Step 3 — Serve the website (Terminal tab 2)
```bash
cd "/Users/shrutidesaraju/Documents/Agents /Wyrmspan Bot"
python3 -m http.server 8080
```
Keep this tab open and running.

---

## Step 4 — Start the email bot (Terminal tab 3)

> **First time only** — set up the virtual environment and install dependencies:
> ```bash
> cd "/Users/shrutidesaraju/Documents/Agents /Wyrmspan Bot"
> python3 -m venv venv
> source venv/bin/activate
> pip install requests numpy
> ```

```bash
cd "/Users/shrutidesaraju/Documents/Agents /Wyrmspan Bot"
source venv/bin/activate
python3 wyrmspan_email_bot.py
```
Keep this tab open and running.

The bot checks `testingagent486@gmail.com` every 1 minute and auto-replies to any Wyrmspan questions sent to it from anywhere in the world.

---

## Step 5 — Open the website

**On your Mac** — open the HTML file directly in a browser. Leave the Ollama URL as:
```
http://localhost:11434
```

**On any other local network device** — open a browser and go to:
```
http://<your-mac-ip>:8080/Wyrmspan_FAQ_Bot.html
```
Then change the Ollama URL field to:
```
http://<your-mac-ip>:11434
```
Click **⟳ Test connection**.

---

## Keeping Everything Running Long-Term

All three terminal tabs must stay open for everything to keep working. They will stop if:
- A terminal tab is closed
- Your Mac goes to sleep
- A fatal error crashes a process

### Option A — Prevent Mac from sleeping
Go to System Settings > Energy Saver and turn off automatic sleep / enable "Prevent automatic sleeping when display is off."

### Option B — Run as background processes (survives terminal closes)

Use `nohup` to run each process in the background so closing the terminal won't kill them:

```bash
# Ollama (already runs as a background service normally, use Step 2 command instead)

# Website server
nohup python3 -m http.server 8080 > /dev/null 2>&1 &

# Email bot
nohup venv/bin/python3 wyrmspan_email_bot.py > bot.log 2>&1 &
```

To stop background processes later:
```bash
pkill -f "http.server"
pkill -f "wyrmspan_email_bot"
```

To check the email bot logs:
```bash
tail -f "/Users/shrutidesaraju/Documents/Agents /Wyrmspan Bot/bot.log"
```
