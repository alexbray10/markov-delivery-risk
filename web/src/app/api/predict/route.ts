import { NextResponse } from "next/server";

import {
  PredictionValidationError,
  findForbiddenFutureField,
  predictDeliveryRisk,
} from "@/lib/model";

export async function POST(request: Request) {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json(
      { error: "Request body harus berupa JSON yang valid." },
      { status: 400 }
    );
  }

  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    return NextResponse.json(
      { error: "Request body harus berupa objek JSON." },
      { status: 400 }
    );
  }

  const payload = body as Record<string, unknown>;
  const forbiddenFound = findForbiddenFutureField(payload);
  if (forbiddenFound) {
    return NextResponse.json(
      {
        error: `Field '${forbiddenFound}' tidak diperbolehkan pada prediksi karena merupakan informasi aktual pasca-pengiriman (data leakage).`,
      },
      { status: 400 }
    );
  }

  try {
    const result = predictDeliveryRisk(
      payload.order_purchase_date,
      payload.carrier_handoff_date,
      payload.estimated_delivery_date
    );
    return NextResponse.json(result, { status: 200 });
  } catch (error) {
    if (error instanceof PredictionValidationError) {
      return NextResponse.json({ error: error.message }, { status: 400 });
    }
    return NextResponse.json(
      { error: "Terjadi kesalahan internal saat memproses prediksi." },
      { status: 500 }
    );
  }
}
