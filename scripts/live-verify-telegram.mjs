const DEFAULT_WORKER_URL = "https://prolific-monitor-production.windsurf-epistemophile.workers.dev";
const TELEGRAM_COMMAND_PATH = "/telegram/commands";
const HEALTH_PATH = "/health";
const DEFAULT_TEST_USER_ID = 987654321;
const commands = ["/start", "/help", "/status"];

const workerUrl = new URL(process.env.WORKER_URL ?? DEFAULT_WORKER_URL);

await verifyHealth(workerUrl);
await verifyTelegramWebhookContract(workerUrl);

async function verifyHealth(baseUrl) {
  const url = new URL(HEALTH_PATH, baseUrl);
  const response = await fetch(url);
  const body = await response.json().catch(() => null);

  if (!response.ok && response.status !== 207) {
    console.error("Worker health check failed", { status: response.status, body });
    process.exit(1);
  }

  console.log(`Verified ${HEALTH_PATH}: status=${response.status}, state=${body?.status ?? "unknown"}`);
}

async function verifyTelegramWebhookContract(baseUrl) {
  const webhookSecret = process.env.TELEGRAM_WEBHOOK_SECRET?.trim();

  if (!webhookSecret) {
    await verifyTelegramWebhookRejectsMissingSecret(baseUrl);
    console.log("Set TELEGRAM_WEBHOOK_SECRET to live-verify accepted Telegram commands against /telegram/commands.");
    return;
  }

  await verifyTelegramCommands(baseUrl, webhookSecret);
}

async function verifyTelegramWebhookRejectsMissingSecret(baseUrl) {
  const response = await postTelegramCommand(baseUrl, "/start");
  const body = await response.json().catch(() => null);

  if (response.status !== 401 || body?.error !== "invalid_telegram_webhook_secret") {
    console.error("Expected /telegram/commands to reject a missing Telegram webhook secret", {
      status: response.status,
      body,
    });
    process.exit(1);
  }

  console.log("Verified /telegram/commands rejects missing Telegram webhook secret with 401.");
}

async function verifyTelegramCommands(baseUrl, webhookSecret) {
  for (const [index, command] of commands.entries()) {
    const response = await postTelegramCommand(baseUrl, command, webhookSecret, index);
    const body = await response.json().catch(() => null);

    if (!response.ok || body?.ok !== true) {
      console.error(`Telegram webhook command ${command} failed`, { status: response.status, body });
      process.exit(1);
    }

    console.log(`Verified Telegram webhook command ${command}: status=${response.status}`);
  }
}

function postTelegramCommand(baseUrl, command, webhookSecret, index = 0) {
  const webhookUrl = new URL(TELEGRAM_COMMAND_PATH, baseUrl);
  const userId = Number(process.env.TELEGRAM_TEST_USER_ID ?? DEFAULT_TEST_USER_ID);
  const chatId = Number(process.env.TELEGRAM_TEST_CHAT_ID ?? userId);
  const headers = { "content-type": "application/json; charset=utf-8" };

  if (webhookSecret) {
    headers["x-telegram-bot-api-secret-token"] = webhookSecret;
  }

  return fetch(webhookUrl, {
    method: "POST",
    headers,
    body: JSON.stringify({
      update_id: Date.now() + index,
      message: {
        message_id: index + 1,
        from: { id: userId, is_bot: false, first_name: "Live" },
        chat: { id: chatId, type: "private" },
        date: Math.floor(Date.now() / 1000),
        text: command,
      },
    }),
  });
}
