import type { NextRequest } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const base = (process.env.VAD_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
  const headers = new Headers();
  const contentType = request.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  try {
    const options: RequestInit & { duplex?: "half" } = {
      method: request.method, headers, cache: "no-store", signal: AbortSignal.timeout(90_000),
    };
    if (request.method !== "GET" && request.method !== "HEAD") {
      options.body = request.body;
      options.duplex = "half";
    }
    const upstream = await fetch(`${base}/api/${path.map(encodeURIComponent).join("/")}${request.nextUrl.search}`, options);
    return new Response(upstream.body, { status: upstream.status, headers: {
      "content-type": upstream.headers.get("content-type") || "application/json",
      "cache-control": "no-store",
    } });
  } catch {
    return Response.json({ detail: "L’API Python est indisponible. Vérifiez le service sur le port 8000." }, { status: 503 });
  }
}

export const GET = proxy;
export const POST = proxy;
