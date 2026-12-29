import crypto from "node:crypto";
import { getStore } from "@netlify/blobs";

// SHA-256 hash of Maxim's local 256-bit publish secret (raw key stays ONLY on the living-room PC).
const EXPECTED_KEY_HASH =
  "a925a1b53525b7df43590e2271e44175768d7a85e24a5e8801ba5dfddd264d1e";

const STORE_NAME = "snooker-live-endpoint";
const BLOB_KEY = "current";
const STALE_TTL_MS = 95_000;
const ALLOWED_TUNNEL_RE = /^https:\/\/[a-z0-9][a-z0-9-]{2,80}\.trycloudflare\.com$/;

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store, no-cache, must-revalidate",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, X-Live-Publish-Key",
    },
  });
}

function isAuthorized(req) {
  const provided = (req.headers.get("x-live-publish-key") || "").trim();
  if (!provided || provided.length < 16 || provided.length > 256) return false;
  const providedHash = crypto.createHash("sha256").update(provided, "utf8").digest();
  const expectedBuf = Buffer.from(EXPECTED_KEY_HASH, "hex");
  if (providedHash.length !== expectedBuf.length) return false;
  return crypto.timingSafeEqual(providedHash, expectedBuf);
}

export default async function handler(req) {
  if (req.method === "OPTIONS") {
    return new Response(null, {
      status: 204,
      headers: {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, X-Live-Publish-Key",
      },
    });
  }

  let store;
  try {
    store = getStore(STORE_NAME);
  } catch (err) {
    return jsonResponse({ online: false, url: null, error: "store_unavailable" }, 503);
  }

  if (req.method === "GET") {
    try {
      const data = await store.get(BLOB_KEY, { type: "json" });
      if (!data || !data.online || typeof data.url !== "string") {
        return jsonResponse({ online: false, url: null });
      }
      const ageMs = Date.now() - Number(data.updatedAt || 0);
      if (!ALLOWED_TUNNEL_RE.test(data.url) || ageMs > STALE_TTL_MS || ageMs < -60_000) {
        return jsonResponse({ online: false, url: null, stale: true });
      }
      return jsonResponse({
        online: true,
        url: data.url,
        updatedAt: data.updatedAt,
      });
    } catch {
      return jsonResponse({ online: false, url: null });
    }
  }

  if (req.method === "POST") {
    if (!isAuthorized(req)) {
      return jsonResponse({ ok: false, error: "unauthorized" }, 401);
    }

    let body;
    try {
      body = await req.json();
    } catch {
      return jsonResponse({ ok: false, error: "invalid_json" }, 400);
    }

    const wantOnline = Boolean(body?.online);
    const rawUrl = typeof body?.url === "string" ? body.url.trim().replace(/\/+$/, "") : "";

    if (!wantOnline || !rawUrl) {
      await store.setJSON(BLOB_KEY, {
        online: false,
        url: null,
        updatedAt: Date.now(),
      });
      return jsonResponse({ ok: true, online: false, url: null });
    }

    if (!ALLOWED_TUNNEL_RE.test(rawUrl)) {
      return jsonResponse({ ok: false, error: "invalid_tunnel_url" }, 400);
    }

    const record = {
      online: true,
      url: rawUrl,
      updatedAt: Date.now(),
    };
    await store.setJSON(BLOB_KEY, record);
    return jsonResponse({ ok: true, ...record });
  }

  return jsonResponse({ ok: false, error: "method_not_allowed" }, 405);
}

export const config = {
  path: "/api/live-endpoint",
};
