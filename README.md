# Alexa Skill - Chat with Gemini

Alexa-hosted Python Custom Skill integrating Amazon Alexa with the **Google Gemini REST API** (`gemini-3.8-flash` by default).

**Credit to [Scintilla Hub](https://www.youtube.com/@scintillahub)** for the original template.

## Features

* **Per-session multi-turn chat:** Conversation history is stored in Alexa `session_attributes` (isolated per session, cold-start safe, automatically capped in turns and bytes).
* **Voice-optimized Gemini config:** Uses `systemInstruction` (zero-latency launch), `gemini-3.8-flash` with `thinkingLevel: "low"`, bounded `maxOutputTokens`, and a 6.5s timeout to stay within Alexa's ~8-second deadline.
* **Safe Alexa speech output:** Strips Markdown formatting, caps spoken length, and XML-escapes reserved SSML characters (`&`, `<`, `>`).
* **Open-ended `AMAZON.SearchQuery` input:** Supports starter phrases (`ask`, `tell me`, `explain`, `answer`, `gemini`, `search`, etc.), `ResetChatIntent` (`"start over"`), plus full `Help`, `Fallback`, `Cancel`/`Stop`, and `SessionEndedRequest` handling.
* **Optional Google Search grounding:** Toggle live web grounding via `ENABLE_GOOGLE_SEARCH=true`.

## Requirements

* A Google AI Studio API key from [Google AI Studio](https://aistudio.google.com/apikey).
* An Amazon Developer account with access to the [Alexa Developer Console](https://developer.amazon.com/alexa/console/ask).

## Creating the Alexa Skill

1. Open the Alexa Developer Console and click **Create Skill**.
2. Name your skill (for example, `Chat with Gemini`) and select **English (US)** as the primary locale.
3. Choose **Other > Custom > Alexa-hosted (Python)**.
4. Leave the default hosting region (**US East (N. Virginia)**) or pick your preferred region.
5. Under **Templates**, choose **Import Skill**, enter this repository URL, and confirm. *(Note: the placeholder Lambda ARNs in `skill.json` are replaced automatically with your own Alexa-hosted Lambda endpoints during import.)*

## Configuring the Skill

1. Under **Invocations > Skill Invocation Name**, confirm or customize the invocation phrase (default: `chat with gemini`), then click **Save** and **Build Skill**.
2. Open the **Code** tab and create `lambda/.env` using `lambda/.env.example` as a template:
   ```shell
   GOOGLE_API_KEY=your_google_api_key_here
   ```
3. Optionally customize `GEMINI_MODEL`, `GEMINI_THINKING_LEVEL`, `ENABLE_GOOGLE_SEARCH`, or `SYSTEM_PROMPT` in `lambda/.env`.
4. Click **Save**, then **Deploy**.

## Using & Testing on Alexa

1. Open the **Test** tab and switch testing from **Off** to **Development**.
2. Launch the skill: *"Alexa, open chat with gemini"*.
3. Ask questions using a starter phrase:
   * *"Ask why is the sky blue"*
   * *"Tell me a quick pasta recipe"*
   * *"Explain how solar panels work"*
4. Say *"start over"* or *"new conversation"* to clear chat history, *"help"* for instructions, or *"stop"* to exit.

## Running Unit Tests Locally

```shell
python3 -m venv .venv
source .venv/bin/activate
pip install -r lambda/requirements.txt pytest
pytest
```
