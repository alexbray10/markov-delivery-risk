import rawArtifacts from "@/data/model_artifacts.json";

export interface PreprocessingAuditStep {
  step: string;
  rows_before: number;
  rows_after: number;
  rows_dropped: number;
}

export interface SplitStats {
  name: string;
  count: number;
  proportion: number;
  carrier_handoff_min: string;
  carrier_handoff_max: string;
  late_count: number;
  on_time_count: number;
  late_rate: number;
}

export interface ConfusionMatrix {
  tp: number;
  tn: number;
  fp: number;
  fn: number;
}

export interface EvaluationMetrics {
  threshold: number;
  sample_count: number;
  positive_count: number;
  negative_count: number;
  predicted_positive_count: number;
  confusion_matrix: ConfusionMatrix;
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  brier_score: number;
  warnings: string[];
}

export interface ThresholdCandidate {
  threshold: number;
  is_midpoint: boolean;
  is_interior_midpoint: boolean;
  f1_score: number;
  precision: number;
  recall: number;
  accuracy: number;
  predicted_positive_count: number;
  confusion_matrix: ConfusionMatrix;
}

export interface DelaySeverityStats {
  late_count: number;
  median_days_late: number | null;
  mean_days_late: number | null;
}

export interface ModelArtifacts {
  schema_version: string;
  metadata: {
    model_name: string;
    model_version: string;
    trained_at_utc: string;
    dataset_file: string;
    calendar_date_normalization: boolean;
    excluded_non_positive_promised_window: boolean;
    excluded_negative_slack: boolean;
    limitations: string[];
  };
  preprocessing_audit: PreprocessingAuditStep[];
  split_summary: {
    total_clean_rows: number;
    ratios: {
      train: number;
      validation: number;
      test: number;
    };
    train: SplitStats;
    validation: SplitStats;
    test: SplitStats;
    temporal_cutoff_overlap: {
      train_cutoff_carrier_timestamp: string;
      train_cutoff_carrier_date: string;
      train_orders_delivered_after_cutoff_timestamp: number;
      train_orders_delivered_after_cutoff_timestamp_pct: number;
      train_orders_delivered_after_cutoff_date: number;
      train_orders_delivered_after_cutoff_date_pct: number;
      note: string;
    };
  };
  markov_model: {
    states: string[];
    handoff_states: string[];
    absorbing_states: string[];
    slack_ratio_cutoff_rule: {
      feature: string;
      formula: string;
      method: string;
      percentiles: number[];
      cutoffs: {
        p5: number;
        p25: number;
        p50: number;
      };
      tier_conditions: Record<string, string>;
    };
    state_observation_counts: Record<string, number>;
    transition_counts: number[][];
    transition_matrix: number[][];
    row_sums: number[];
    handoff_delay_probabilities: Record<string, number>;
    historical_delay_severity: Record<string, DelaySeverityStats>;
    warnings: string[];
  };
  baseline: {
    description: string;
    late_probability: number;
  };
  threshold_selection: {
    selected_threshold: number;
    is_midpoint: boolean;
    is_interior_midpoint: boolean;
    selection_criterion: string;
    validation_metrics: EvaluationMetrics;
    candidates: ThresholdCandidate[];
  };
  test_evaluation: {
    markov_chain: EvaluationMetrics;
    baseline: EvaluationMetrics;
  };
}

export interface OperationalPlaybook {
  priority_label: string;
  summary: string;
  actions: string[];
}

export interface PredictionResult {
  state: string;
  remaining_slack_days: number;
  promised_window_days: number;
  remaining_slack_ratio: number;
  delay_probability: number;
  delay_probability_percent: number;
  risk_category: "High Risk" | "Low Risk";
  threshold: number;
  safe_handoff_deadline: string;
  min_safe_slack_days: number;
  historical_median_days_late: number | null;
  historical_mean_days_late: number | null;
  operational_playbook: OperationalPlaybook;
  disclaimer: string;
}

export interface BatchOrderInput {
  order_id: unknown;
  order_purchase_date: unknown;
  carrier_handoff_date: unknown;
  estimated_delivery_date: unknown;
  [key: string]: unknown;
}

export interface BatchOrderPrediction extends PredictionResult {
  order_id: string;
  order_purchase_date: string;
  carrier_handoff_date: string;
  estimated_delivery_date: string;
}

export interface BatchPredictionResponse {
  summary: {
    total_orders: number;
    high_risk_count: number;
    low_risk_count: number;
    counts_by_state: Record<string, number>;
    expected_late_orders: number;
    threshold: number;
  };
  results: BatchOrderPrediction[];
  disclaimer: string;
}

export class PredictionValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PredictionValidationError";
  }
}

export const STATE_CRITICAL_SLACK = "Handoff Critical Slack";
export const STATE_LOW_SLACK = "Handoff Low Slack";
export const STATE_MODERATE_SLACK = "Handoff Moderate Slack";
export const STATE_HIGH_SLACK = "Handoff High Slack";

export const HANDOFF_STATES = [
  STATE_CRITICAL_SLACK,
  STATE_LOW_SLACK,
  STATE_MODERATE_SLACK,
  STATE_HIGH_SLACK,
] as const;

export const FORBIDDEN_FUTURE_FIELDS = [
  "actual_delivery_date",
  "order_delivered_customer_date",
  "actualDeliveryDate",
] as const;

export const MAX_BATCH_ORDERS = 200;

const ISO_DATE_PATTERN = /^(\d{4})-(\d{2})-(\d{2})$/;
const MS_PER_DAY = 86_400_000;

export const PROBABILISTIC_DISCLAIMER =
  "Hasil ini merupakan estimasi probabilistik berdasarkan frekuensi historis pada tahap carrier handoff, bukan pelacakan GPS real-time dan bukan kepastian hasil pengiriman.";

const OPERATIONAL_PLAYBOOKS: Record<string, OperationalPlaybook> = {
  [STATE_CRITICAL_SLACK]: {
    priority_label: "Prioritas Intervensi Tinggi",
    summary:
      "Pesanan berada di zona Critical Slack dengan risiko keterlambatan tertinggi dan melewati ambang risiko validasi.",
    actions: [
      "Eskalasi segera ke tim operasional kurir untuk percepatan pengiriman (priority dispatch).",
      "Siapkan notifikasi proaktif kepada pelanggan mengenai potensi keterlambatan pengiriman.",
      "Tinjau ulang SLA proses pengemasan penjual agar pesanan berikutnya diserahkan sebelum Safe Handoff Deadline.",
    ],
  },
  [STATE_LOW_SLACK]: {
    priority_label: "Pantauan Ketat",
    summary:
      "Sisa waktu relatif mulai menipis (Low Slack); risiko masih di bawah ambang High Risk tetapi lebih tinggi dari rata-rata historis.",
    actions: [
      "Masukkan pesanan ke daftar pantauan harian untuk memastikan tidak terjadi hambatan transit lanjutan.",
      "Pastikan dokumen pengiriman dan alamat tujuan lengkap agar tidak tertunda di hub sortir.",
    ],
  },
  [STATE_MODERATE_SLACK]: {
    priority_label: "Pantauan Standar",
    summary:
      "Pesanan memiliki cadangan waktu menengah (Moderate Slack) dengan tingkat risiko keterlambatan moderat.",
    actions: [
      "Lanjutkan alur pemrosesan pengiriman standar sesuai jadwal kurir reguler.",
      "Pantau pembaruan status pengiriman secara berkala menjelang tanggal estimasi.",
    ],
  },
  [STATE_HIGH_SLACK]: {
    priority_label: "Risiko Rendah (Alur Normal)",
    summary:
      "Pesanan diserahkan cepat dengan cadangan waktu relatif besar (High Slack) dan probabilitas keterlambatan historis terendah.",
    actions: [
      "Tidak diperlukan intervensi khusus; jalankan pengiriman sesuai SLA standar.",
    ],
  },
};

export function getModelArtifacts(): ModelArtifacts {
  return rawArtifacts as ModelArtifacts;
}

export function findForbiddenFutureField(payload: Record<string, unknown>): string | undefined {
  return FORBIDDEN_FUTURE_FIELDS.find((key) => Object.prototype.hasOwnProperty.call(payload, key));
}

export function formatUtcMsToIsoDate(utcMs: number): string {
  const dt = new Date(utcMs);
  const year = dt.getUTCFullYear();
  const month = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const day = String(dt.getUTCDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

export function parseStrictCalendarDateUtc(value: unknown, fieldLabel: string): number {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new PredictionValidationError(`${fieldLabel} wajib diisi dengan format YYYY-MM-DD.`);
  }

  const trimmed = value.trim();
  const match = ISO_DATE_PATTERN.exec(trimmed);
  if (!match) {
    throw new PredictionValidationError(
      `${fieldLabel} harus menggunakan format tanggal YYYY-MM-DD yang valid.`
    );
  }

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);

  if (month < 1 || month > 12 || day < 1 || day > 31) {
    throw new PredictionValidationError(`${fieldLabel} berisi tanggal kalender yang tidak valid.`);
  }

  const utcMs = Date.UTC(year, month - 1, day);
  const check = new Date(utcMs);
  if (
    check.getUTCFullYear() !== year ||
    check.getUTCMonth() !== month - 1 ||
    check.getUTCDate() !== day
  ) {
    throw new PredictionValidationError(
      `${fieldLabel} (${trimmed}) bukan tanggal kalender yang valid.`
    );
  }

  return utcMs;
}

export function assignHandoffState(
  remainingSlackRatio: number,
  cutoffs: { p5: number; p25: number; p50: number }
): string {
  if (remainingSlackRatio <= cutoffs.p5) {
    return STATE_CRITICAL_SLACK;
  }
  if (remainingSlackRatio <= cutoffs.p25) {
    return STATE_LOW_SLACK;
  }
  if (remainingSlackRatio <= cutoffs.p50) {
    return STATE_MODERATE_SLACK;
  }
  return STATE_HIGH_SLACK;
}

export function computeSafeHandoffDeadlineUtc(
  estimatedUtcMs: number,
  promisedWindowDays: number,
  p5Cutoff: number
): { safeDeadlineIso: string; minSafeSlackDays: number } {
  const minSafeSlackDays = Math.floor(p5Cutoff * promisedWindowDays) + 1;
  const safeUtcMs = estimatedUtcMs - minSafeSlackDays * MS_PER_DAY;
  return {
    safeDeadlineIso: formatUtcMsToIsoDate(safeUtcMs),
    minSafeSlackDays,
  };
}

export function predictDeliveryRisk(
  orderPurchaseDate: unknown,
  carrierHandoffDate: unknown,
  estimatedDeliveryDate: unknown
): PredictionResult {
  const purchaseUtc = parseStrictCalendarDateUtc(orderPurchaseDate, "order_purchase_date");
  const handoffUtc = parseStrictCalendarDateUtc(carrierHandoffDate, "carrier_handoff_date");
  const estimatedUtc = parseStrictCalendarDateUtc(
    estimatedDeliveryDate,
    "estimated_delivery_date"
  );

  const promisedWindowDays = Math.round((estimatedUtc - purchaseUtc) / MS_PER_DAY);
  if (promisedWindowDays <= 0) {
    throw new PredictionValidationError(
      "Tanggal estimasi pengiriman (estimated_delivery_date) harus lebih lambat dari tanggal pembelian (order_purchase_date) agar promised window > 0 hari."
    );
  }

  if (handoffUtc < purchaseUtc) {
    throw new PredictionValidationError(
      "Tanggal penyerahan ke kurir (carrier_handoff_date) tidak boleh lebih awal dari tanggal pembelian (order_purchase_date)."
    );
  }

  const remainingSlackDays = Math.round((estimatedUtc - handoffUtc) / MS_PER_DAY);
  if (remainingSlackDays < 0) {
    throw new PredictionValidationError(
      "Tanggal estimasi pengiriman (estimated_delivery_date) tidak boleh lebih awal dari tanggal penyerahan ke kurir (carrier_handoff_date) karena berada di luar cakupan early-risk prediction."
    );
  }

  const artifacts = getModelArtifacts();
  const cutoffs = artifacts.markov_model.slack_ratio_cutoff_rule.cutoffs;
  const threshold = artifacts.threshold_selection.selected_threshold;
  const delayProbs = artifacts.markov_model.handoff_delay_probabilities;
  const severityMap = artifacts.markov_model.historical_delay_severity;

  const remainingSlackRatio = remainingSlackDays / promisedWindowDays;
  const state = assignHandoffState(remainingSlackRatio, cutoffs);
  const delayProbability = delayProbs[state];
  if (typeof delayProbability !== "number") {
    throw new Error(`Missing delay probability for state: ${state}`);
  }

  const riskCategory = delayProbability >= threshold ? "High Risk" : "Low Risk";
  const delayProbabilityPercent = Number((delayProbability * 100).toFixed(2));
  const { safeDeadlineIso, minSafeSlackDays } = computeSafeHandoffDeadlineUtc(
    estimatedUtc,
    promisedWindowDays,
    cutoffs.p5
  );
  const severity = severityMap[state] ?? {
    late_count: 0,
    median_days_late: null,
    mean_days_late: null,
  };

  return {
    state,
    remaining_slack_days: remainingSlackDays,
    promised_window_days: promisedWindowDays,
    remaining_slack_ratio: remainingSlackRatio,
    delay_probability: delayProbability,
    delay_probability_percent: delayProbabilityPercent,
    risk_category: riskCategory,
    threshold,
    safe_handoff_deadline: safeDeadlineIso,
    min_safe_slack_days: minSafeSlackDays,
    historical_median_days_late: severity.median_days_late,
    historical_mean_days_late: severity.mean_days_late,
    operational_playbook: OPERATIONAL_PLAYBOOKS[state],
    disclaimer: PROBABILISTIC_DISCLAIMER,
  };
}

export function predictBatchOrders(orders: unknown): BatchPredictionResponse {
  if (!Array.isArray(orders)) {
    throw new PredictionValidationError("Field 'orders' wajib berupa array pesanan.");
  }
  if (orders.length === 0) {
    throw new PredictionValidationError("Daftar pesanan ('orders') tidak boleh kosong.");
  }
  if (orders.length > MAX_BATCH_ORDERS) {
    throw new PredictionValidationError(
      `Jumlah pesanan melebihi batas maksimal ${MAX_BATCH_ORDERS} baris per permintaan.`
    );
  }

  const artifacts = getModelArtifacts();
  const countsByState: Record<string, number> = {};
  for (const stateName of HANDOFF_STATES) {
    countsByState[stateName] = 0;
  }

  const results: BatchOrderPrediction[] = [];
  let highRiskCount = 0;
  let expectedLateOrders = 0;

  for (let idx = 0; idx < orders.length; idx += 1) {
    const rawItem = orders[idx];
    const rowNum = idx + 1;
    if (typeof rawItem !== "object" || rawItem === null || Array.isArray(rawItem)) {
      throw new PredictionValidationError(`Baris ke-${rowNum} harus berupa objek pesanan JSON.`);
    }

    const item = rawItem as BatchOrderInput;
    const forbidden = findForbiddenFutureField(item);
    if (forbidden) {
      throw new PredictionValidationError(
        `Baris ke-${rowNum}: field '${forbidden}' tidak diperbolehkan pada prediksi karena merupakan informasi aktual pasca-pengiriman (data leakage).`
      );
    }

    if (typeof item.order_id !== "string" || item.order_id.trim().length === 0) {
      throw new PredictionValidationError(`Baris ke-${rowNum}: 'order_id' wajib diisi.`);
    }

    const orderId = item.order_id.trim();
    try {
      const prediction = predictDeliveryRisk(
        item.order_purchase_date,
        item.carrier_handoff_date,
        item.estimated_delivery_date
      );
      countsByState[prediction.state] = (countsByState[prediction.state] ?? 0) + 1;
      if (prediction.risk_category === "High Risk") {
        highRiskCount += 1;
      }
      expectedLateOrders += prediction.delay_probability;

      results.push({
        order_id: orderId,
        order_purchase_date: String(item.order_purchase_date).trim(),
        carrier_handoff_date: String(item.carrier_handoff_date).trim(),
        estimated_delivery_date: String(item.estimated_delivery_date).trim(),
        ...prediction,
      });
    } catch (error) {
      if (error instanceof PredictionValidationError) {
        throw new PredictionValidationError(`Baris ke-${rowNum} (${orderId}): ${error.message}`);
      }
      throw error;
    }
  }

  results.sort((a, b) => {
    if (b.delay_probability !== a.delay_probability) {
      return b.delay_probability - a.delay_probability;
    }
    if (a.remaining_slack_ratio !== b.remaining_slack_ratio) {
      return a.remaining_slack_ratio - b.remaining_slack_ratio;
    }
    if (a.remaining_slack_days !== b.remaining_slack_days) {
      return a.remaining_slack_days - b.remaining_slack_days;
    }
    return a.order_id.localeCompare(b.order_id);
  });

  return {
    summary: {
      total_orders: results.length,
      high_risk_count: highRiskCount,
      low_risk_count: results.length - highRiskCount,
      counts_by_state: countsByState,
      expected_late_orders: expectedLateOrders,
      threshold: artifacts.threshold_selection.selected_threshold,
    },
    results,
    disclaimer: PROBABILISTIC_DISCLAIMER,
  };
}
