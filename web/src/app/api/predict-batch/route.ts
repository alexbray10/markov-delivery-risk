import { NextResponse } from "next/server";

import {
  PredictionValidationError,
  findForbiddenFutureField,
  predictBatchOrders,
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
      { error: "Request body harus berupa objek JSON dengan field 'orders'." },
      { status: 400 }
    );
  }

  const payload = body as Record<string, unknown>;
  const forbiddenTop = findForbiddenFutureField(payload);
  if (forbiddenTop) {
    return NextResponse.json(
      {
        error: `Field '${forbiddenTop}' tidak diperbolehkan pada prediksi batch karena merupakan informasi aktual pasca-pengiriman (data leakage).`,
      },
      { status: 400 }
    );
  }

  try {
    const response = predictBatchOrders(payload.orders);
    return NextResponse.json(response, { status: 200 });
  } catch (error) {
    if (error instanceof PredictionValidationError) {
      return NextResponse.json({ error: error.message }, { status: 400 });
    }
    return NextResponse.json(
      { error: "Terjadi kesalahan internal saat memproses prediksi batch." },
      { status: 500 }
    );
  }
}
