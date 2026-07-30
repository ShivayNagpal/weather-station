// Setup type definitions for built-in Supabase Runtime APIs
import "jsr:@supabase/functions-js/edge-runtime.d.ts";
import { createClient } from 'jsr:@supabase/supabase-js@2';
const API_SECRET_TOKEN = Deno.env.get('EDGE_FUNCTION_API_SECRET_TOKEN');
Deno.serve(async (req)=>{
  if (req.method !== 'POST') {
    return new Response(JSON.stringify({
      message: 'Method Not Allowed'
    }), {
      status: 405,
      headers: {
        'Content-Type': 'application/json'
      }
    });
  }
  try {
    const authHeader = req.headers.get('Authorization');
    if (!authHeader || !authHeader.startsWith('Bearer ')) {
      return new Response(JSON.stringify({
        message: 'Missing Authorization header'
      }), {
        status: 401,
        headers: {
          'Content-Type': 'application/json'
        }
      });
    }
    const token = authHeader.replace('Bearer ', '').trim();
    if (token !== API_SECRET_TOKEN) {
      return new Response(JSON.stringify({
        message: 'Invalid API token'
      }), {
        status: 403,
        headers: {
          'Content-Type': 'application/json'
        }
      });
    }
    const supabase = createClient(Deno.env.get('SUPABASE_URL') ?? '', Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ?? '');
    const body = await req.json();
    const { time, temperature, pressure, humidity, rain_tips, pm_25, pm_10 } = body;
    // Validate time (required)
    if (typeof time !== 'string') {
      return new Response(JSON.stringify({
        message: 'Invalid time: must be a string in ISO format.'
      }), {
        status: 400,
        headers: {
          'Content-Type': 'application/json'
        }
      });
    }
    // Validate optional numeric fields
    const validateNumberField = (name, value)=>{
      if (value !== undefined && typeof value !== 'number') {
        throw new Error(`Invalid ${name}: must be a number if provided.`);
      }
    };
    try {
      validateNumberField('temperature', temperature);
      validateNumberField('pressure', pressure);
      validateNumberField('humidity', humidity);
      validateNumberField('rain_tips', rain_tips);
      validateNumberField('pm_25', pm_25);
      validateNumberField('pm_10', pm_10);
    } catch (validationError) {
      return new Response(JSON.stringify({
        message: validationError.message
      }), {
        status: 400,
        headers: {
          'Content-Type': 'application/json'
        }
      });
    }
    // Build insert object dynamically
    const insertData = {
      time
    };
    if (temperature !== undefined) insertData.temperature = temperature;
    if (pressure !== undefined) insertData.pressure = pressure;
    if (humidity !== undefined) insertData.humidity = humidity;
    if (rain_tips !== undefined) insertData.rain_tips = rain_tips;
    if (pm_25 !== undefined) insertData.pm_25 = pm_25;
    if (pm_10 !== undefined) insertData.pm_10 = pm_10;
    const { error } = await supabase.from('weather_data').insert([
      insertData
    ]);
    if (error) throw error;
    // Success: just return 200 with an empty body
    return new Response(null, {
      status: 200
    });
  } catch (err) {
    return new Response(JSON.stringify({
      message: err?.message ?? String(err)
    }), {
      headers: {
        'Content-Type': 'application/json'
      },
      status: 500
    });
  }
});
