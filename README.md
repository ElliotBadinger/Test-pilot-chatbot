# Test Pilot Chatbot

This repository currently contains the original Python chatbot training artifacts plus operational verification helpers for the deployed Cloudflare Worker that owns the Telegram command surface.

## Correct Cloudflare Worker target

The live Telegram/ENDPOINT_STATE Worker is **`prolific-monitor-production`**, not a `test-pilot-chatbot` Worker. The deployed command endpoint is:

```text
https://prolific-monitor-production.windsurf-epistemophile.workers.dev/telegram/commands
```

That endpoint expects Telegram webhook payloads on `/telegram/commands` and, in production, validates the `x-telegram-bot-api-secret-token` header against `TELEGRAM_WEBHOOK_SECRET`. A successful command webhook returns `{ "ok": true }`; command replies are delivered through the Telegram Bot API rather than echoed in the HTTP response body.

## Verification

Run static checks:

```sh
npm run verify
```

Run live verification against the correct Worker:

```sh
NODE_USE_ENV_PROXY=1 npm run live:telegram
```

Without `TELEGRAM_WEBHOOK_SECRET`, live verification confirms that the production webhook rejects missing secrets with `401 invalid_telegram_webhook_secret`, which proves the check is exercising the real `/telegram/commands` contract. To verify accepted `/start`, `/help`, and `/status` command webhooks, provide the webhook secret:

```sh
NODE_USE_ENV_PROXY=1 TELEGRAM_WEBHOOK_SECRET=... npm run live:telegram
```

You can override the target Worker URL if needed:

```sh
NODE_USE_ENV_PROXY=1 WORKER_URL=https://prolific-monitor-production.windsurf-epistemophile.workers.dev npm run live:telegram
```

## Deployment caution

Do not deploy the sample/test chatbot code in this repository over `prolific-monitor-production`. The previous `test-pilot-chatbot` Worker deployment was the wrong target and has been deleted from Cloudflare.
