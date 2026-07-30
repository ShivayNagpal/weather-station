// Setup type definitions for built-in Supabase Runtime APIs
import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from "jsr:@supabase/supabase-js@2";

const API_SECRET_TOKEN = Deno.env.get("EDGE_FUNCTION_API_SECRET_TOKEN");

// Normalize the incoming `time` field to a correct UTC ISO string.
//
// Current behavior of your ESP32:
//   - It sends local IST time but labels it with a trailing "Z" (UTC).
//   - Example: "2025-01-01T10:00:00Z"  (this is actually 10:00 IST).
//
// This function detects that pattern (string ending with "Z") and
// reinterprets it as IST clock time, then converts to the real UTC instant.
// If the string does NOT end with "Z", we assume it already has the correct
// timezone/offset and just parse it normally.
function normalizeTimeToUtcIso(rawTime: unknown): string {
  if (typeof rawTime !== "string") {
    throw new Error("Invalid time: must be a string in ISO format.");
  }

  const trimmed = rawTime.trim();
  if (!trimmed) {
    throw new Error("Invalid time: empty string.");
  }

  const istOffsetMs = 5.5 * 60 * 60 * 1000;

  let date: Date;

  if (trimmed.endsWith("Z")) {
    // Current firmware case:
    // "2025-01-01T10:00:00Z" but that "10:00" is IST.
    const parsedAsUtc = new Date(trimmed);
    if (Number.isNaN(parsedAsUtc.getTime())) {
      throw new Error("Invalid time: could not parse as ISO timestamp.");
    }
    // Subtract 5h30 to get the real UTC instant for that IST clock time.
    const actualUtc = new Date(parsedAsUtc.getTime() - istOffsetMs);
    date = actualUtc;
  } else {
    // Future-proofing: if you later fix the firmware to send a proper
    // offset (e.g. "...+05:30" or true UTC without lying),
    // we just accept it as-is.
    const parsed = new Date(trimmed);
    if (Number.isNaN(parsed.getTime())) {
      throw new Error("Invalid time: could not parse as ISO timestamp.");
    }
    date = parsed;
  }

  return date.toISOString(); // always a proper UTC instant
}

// Helper for validating optional numeric fields (allows null/undefined).
function validateNumberField(name: string, value: unknown) {
  if (value !== undefined && value !== null && typeof value !== "number") {
    throw new Error(`Invalid ${name}: must be a number if provided.`);
  }
}

Deno.serve(async (req) => {
  // Only allow POST
  if (req.method !== "POST") {
    return new Response(
      JSON.stringify({
        message: "Method Not Allowed",
      }),
      {
        status: 405,
        headers: {
          "Content-Type": "application/json",
        },
      },
    );
  }

  try {
    // --- Auth: Bearer token check ---
    const authHeader = req.headers.get("Authorization");
    if (!authHeader || !authHeader.startsWith("Bearer ")) {
      return new Response(
        JSON.stringify({
          message: "Missing Authorization header",
        }),
        {
          status: 401,
          headers: {
            "Content-Type": "application/json",
          },
        },
      );
    }

    const token = authHeader.replace("Bearer ", "").trim();
    if (token !== API_SECRET_TOKEN) {
      return new Response(
        JSON.stringify({
          message: "Invalid API token",
        }),
        {
          status: 403,
          headers: {
            "Content-Type": "application/json",
          },
        },
      );
    }

    // --- Supabase client (service role) ---
    const supabaseUrl = Deno.env.get("SUPABASE_URL") ?? "";
    const serviceRoleKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") ?? "";
    const supabase = createClient(supabaseUrl, serviceRoleKey);

    // --- Parse JSON body ---
    const body = await req.json();
    const {
      time,
      temperature,
      pressure,
      humidity,
      rain_tips,
      pm_25,
      pm_10,
    } = body ?? {};

    // --- Validate and normalize `time` ---
    let normalizedTime: string;
    try {
      normalizedTime = normalizeTimeToUtcIso(time);
    } catch (e) {
      return new Response(
        JSON.stringify({
          message: (e as Error).message,
        }),
        {
          status: 400,
          headers: {
            "Content-Type": "application/json",
          },
        },
      );
    }

    // --- Validate numeric fields (optional) ---
    try {
      validateNumberField("temperature", temperature);
      validateNumberField("pressure", pressure);
      validateNumberField("humidity", humidity);
      validateNumberField("rain_tips", rain_tips);
      validateNumberField("pm_25", pm_25);
      validateNumberField("pm_10", pm_10);
    } catch (validationError) {
      return new Response(
        JSON.stringify({
          message: (validationError as Error).message,
        }),
        {
          status: 400,
          headers: {
            "Content-Type": "application/json",
          },
        },
      );
    }

    // --- Build insert object dynamically ---
    const insertData: Record<string, unknown> = {
      time: normalizedTime, // <-- corrected UTC instant
    };

    if (temperature !== undefined) insertData.temperature = temperature;
    if (pressure !== undefined) insertData.pressure = pressure;
    if (humidity !== undefined) insertData.humidity = humidity;
    if (rain_tips !== undefined) insertData.rain_tips = rain_tips;
    if (pm_25 !== undefined) insertData.pm_25 = pm_25;
    if (pm_10 !== undefined) insertData.pm_10 = pm_10;

    const { error } = await supabase.from("weather_data").insert([insertData]);
    if (error) {
      throw error;
    }

    // Success: just return 200 with an empty body
    return new Response(null, {
      status: 200,
    });
  } catch (err) {
    return new Response(
      JSON.stringify({
        message: (err as Error)?.message ?? String(err),
      }),
      {
        headers: {
          "Content-Type": "application/json",
        },
        status: 500,
      },
    );
  }
});