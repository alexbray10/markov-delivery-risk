import { NextResponse } from "next/server";

import { getModelArtifacts } from "@/lib/model";

export const dynamic = "force-dynamic";

export async function GET() {
  const artifacts = getModelArtifacts();
  return NextResponse.json({
    status: "ok",
    service: "markov-delivery-risk-web",
    schema_version: artifacts.schema_version,
    model_version: artifacts.metadata.model_version,
    timestamp_utc: new Date().toISOString(),
  });
}
