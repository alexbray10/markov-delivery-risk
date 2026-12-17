"use client";

import { FormEvent, useMemo, useState } from "react";

import {
  ModelArtifacts,
  PredictionResult,
  STATE_CRITICAL_SLACK,
  STATE_HIGH_SLACK,
  STATE_LOW_SLACK,
  STATE_MODERATE_SLACK,
  formatUtcMsToIsoDate,
  parseStrictCalendarDateUtc,
  predictDeliveryRisk,
} from "@/lib/model";

interface PredictionPanelProps {
  artifacts: ModelArtifacts;
}

type Locale = "id" | "en";
type ValidationErrorCode =
  | "missing_dates"
  | "invalid_date"
  | "window_non_positive"
  | "handoff_before_purchase"
  | "estimated_before_handoff"
  | "network_error";

const MS_PER_DAY = 86_400_000;
const SPARK_BAR_COUNT = 24;

const MONTHS_BY_LOCALE: Record<Locale, string[]> = {
  id: ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"],
  en: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
};

const COPY: Record<
  Locale,
  {
    headerTitle: string;
    headerSubtitle: string;
    inputTitle: string;
    unsyncedBadge: string;
    clearLabel: string;
    presets: { high: string; moderate: string; low: string; critical: string };
    purchaseLabel: string;
    handoffLabel: string;
    estimatedLabel: string;
    submitIdle: string;
    submitLoading: string;
    delayTitle: string;
    delayAria: string;
    emptyDelayHint: string;
    highRisk: string;
    lowRisk: string;
    slackTitle: string;
    stateLabels: Record<string, string>;
    slackSubtext: (remaining: number, total: number) => string;
    deadlineTitle: string;
    onTrack: string;
    overdue: string;
    deadlineSubtext: (days: number) => string;
    simulatorTitle: string;
    simulatorAria: string;
    emptySimulatorHint: string;
    safeDeadlinePrefix: string;
    resetLabel: string;
    sliderStart: string;
    sliderEnd: string;
    footer: string;
    errors: Record<ValidationErrorCode, string>;
  }
> = {
  id: {
    headerTitle: "Prediksi Risiko Keterlambatan",
    headerSubtitle: "Estimasi peluang keterlambatan saat serah ke kurir.",
    inputTitle: "Tanggal Pengiriman",
    unsyncedBadge: "Klik Hitung Risiko",
    clearLabel: "Bersihkan",
    presets: {
      high: "Sisa Tinggi",
      moderate: "Sisa Sedang",
      low: "Sisa Rendah",
      critical: "Sisa Kritis",
    },
    purchaseLabel: "Tanggal Pesan",
    handoffLabel: "Serah ke Kurir",
    estimatedLabel: "Estimasi Tiba",
    submitIdle: "Hitung Risiko",
    submitLoading: "Menghitung...",
    delayTitle: "Peluang Terlambat",
    delayAria: "Visualisasi peluang keterlambatan",
    emptyDelayHint: "Isi tanggal atau pilih contoh untuk melihat estimasi.",
    highRisk: "Risiko Tinggi",
    lowRisk: "Risiko Rendah",
    slackTitle: "Sisa Waktu Kirim",
    stateLabels: {
      [STATE_CRITICAL_SLACK]: "Sisa Kritis",
      [STATE_LOW_SLACK]: "Sisa Rendah",
      [STATE_MODERATE_SLACK]: "Sisa Sedang",
      [STATE_HIGH_SLACK]: "Sisa Tinggi",
    },
    slackSubtext: (remaining, total) => `${remaining} dari ${total} hari`,
    deadlineTitle: "Batas Aman Serah Kurir",
    onTrack: "Aman",
    overdue: "Lewat Batas",
    deadlineSubtext: (days) => `Min. ${days} hari sebelum estimasi`,
    simulatorTitle: "Simulasi Tanggal Serah",
    simulatorAria: "Simulasi tanggal serah ke kurir",
    emptySimulatorHint: "Hitung risiko terlebih dahulu untuk menjalankan simulasi.",
    safeDeadlinePrefix: "Batas Aman",
    resetLabel: "Reset",
    sliderStart: "Pesan",
    sliderEnd: "Estimasi",
    footer:
      "Estimasi probabilistik berbasis data historis Olist (Markov Chain 8-state), bukan pelacakan GPS real-time.",
    errors: {
      missing_dates: "Lengkapi ketiga tanggal pengiriman terlebih dahulu.",
      invalid_date: "Format tanggal kalender tidak valid.",
      window_non_positive: "Estimasi tiba harus lebih lambat dari tanggal pesan.",
      handoff_before_purchase: "Tanggal serah ke kurir tidak boleh sebelum tanggal pesan.",
      estimated_before_handoff: "Estimasi tiba tidak boleh lebih awal dari serah ke kurir.",
      network_error: "Gagal terhubung ke server prediksi.",
    },
  },
  en: {
    headerTitle: "Delivery Risk Predictor",
    headerSubtitle: "Estimated delay probability at carrier handoff.",
    inputTitle: "Shipment Dates",
    unsyncedBadge: "Click Calculate Risk",
    clearLabel: "Clear",
    presets: {
      high: "High Slack",
      moderate: "Moderate Slack",
      low: "Low Slack",
      critical: "Critical Slack",
    },
    purchaseLabel: "Order Purchase",
    handoffLabel: "Carrier Handoff",
    estimatedLabel: "Estimated Delivery",
    submitIdle: "Calculate Risk",
    submitLoading: "Calculating...",
    delayTitle: "Delay Probability",
    delayAria: "Delay probability visualization",
    emptyDelayHint: "Enter dates or pick a preset to view estimate.",
    highRisk: "High Risk",
    lowRisk: "Low Risk",
    slackTitle: "Remaining Slack",
    stateLabels: {
      [STATE_CRITICAL_SLACK]: "Critical Slack",
      [STATE_LOW_SLACK]: "Low Slack",
      [STATE_MODERATE_SLACK]: "Moderate Slack",
      [STATE_HIGH_SLACK]: "High Slack",
    },
    slackSubtext: (remaining, total) => `${remaining} of ${total} days`,
    deadlineTitle: "Safe Handoff Deadline",
    onTrack: "On Track",
    overdue: "Overdue",
    deadlineSubtext: (days) => `Min. ${days} days before estimate`,
    simulatorTitle: "Handoff Date Simulator",
    simulatorAria: "Simulate carrier handoff date",
    emptySimulatorHint: "Calculate risk first to run the simulator.",
    safeDeadlinePrefix: "Safe Deadline",
    resetLabel: "Reset",
    sliderStart: "Purchase",
    sliderEnd: "Estimated",
    footer:
      "Probabilistic estimate based on historical Olist data (8-state Markov Chain), not real-time GPS tracking.",
    errors: {
      missing_dates: "Please complete all three shipment dates first.",
      invalid_date: "Please enter valid calendar dates.",
      window_non_positive: "Estimated delivery date must be after order purchase date.",
      handoff_before_purchase: "Carrier handoff date cannot be earlier than order purchase date.",
      estimated_before_handoff: "Estimated delivery date cannot be earlier than carrier handoff date.",
      network_error: "Unable to connect to the prediction server.",
    },
  },
};

function getLocalTodayIso(): string {
  const now = new Date();
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function formatShortDate(isoDate: string, locale: Locale): string {
  const utcMs = parseStrictCalendarDateUtc(isoDate, "date");
  const dt = new Date(utcMs);
  const day = String(dt.getUTCDate()).padStart(2, "0");
  const month = MONTHS_BY_LOCALE[locale][dt.getUTCMonth()];
  const year = dt.getUTCFullYear();
  return `${day} ${month} ${year}`;
}

function classifyDateValidationError(
  purchase: string,
  handoff: string,
  estimated: string
): ValidationErrorCode {
  if (!purchase || !handoff || !estimated) {
    return "missing_dates";
  }
  try {
    const purchaseUtc = parseStrictCalendarDateUtc(purchase, "order_purchase_date");
    const handoffUtc = parseStrictCalendarDateUtc(handoff, "carrier_handoff_date");
    const estimatedUtc = parseStrictCalendarDateUtc(estimated, "estimated_delivery_date");

    if (estimatedUtc <= purchaseUtc) {
      return "window_non_positive";
    }
    if (handoffUtc < purchaseUtc) {
      return "handoff_before_purchase";
    }
    if (estimatedUtc < handoffUtc) {
      return "estimated_before_handoff";
    }
  } catch {
    return "invalid_date";
  }
  return "invalid_date";
}

function getTierPillClasses(state: string): string {
  switch (state) {
    case STATE_CRITICAL_SLACK:
      return "bg-rose-50 text-rose-700";
    case STATE_LOW_SLACK:
      return "bg-amber-50 text-amber-700";
    case STATE_MODERATE_SLACK:
      return "bg-sky-50 text-sky-700";
    default:
      return "bg-emerald-50 text-emerald-700";
  }
}

function getSparkColorClass(state: string): string {
  switch (state) {
    case STATE_CRITICAL_SLACK:
      return "bg-rose-500";
    case STATE_LOW_SLACK:
      return "bg-amber-400";
    case STATE_MODERATE_SLACK:
      return "bg-sky-500";
    default:
      return "bg-emerald-500";
  }
}

function computeTierPresets(cutoffs: { p5: number; p25: number; p50: number }) {
  const promisedWindow = 20;
  const criticalSlack = Math.max(1, Math.floor(cutoffs.p5 * promisedWindow) - 1);
  const lowSlack = Math.min(
    Math.floor(cutoffs.p25 * promisedWindow),
    Math.floor(((cutoffs.p5 + cutoffs.p25) / 2) * promisedWindow)
  );
  const moderateSlack = Math.min(
    Math.floor(cutoffs.p50 * promisedWindow),
    Math.max(
      Math.floor(cutoffs.p25 * promisedWindow) + 1,
      Math.round(((cutoffs.p25 + cutoffs.p50) / 2) * promisedWindow)
    )
  );
  const highSlack = Math.min(promisedWindow - 1, Math.floor(cutoffs.p50 * promisedWindow) + 1);

  return [
    { key: "high" as const, handoffOffset: promisedWindow - highSlack, promisedWindow },
    { key: "moderate" as const, handoffOffset: promisedWindow - moderateSlack, promisedWindow },
    { key: "low" as const, handoffOffset: promisedWindow - lowSlack, promisedWindow },
    { key: "critical" as const, handoffOffset: promisedWindow - criticalSlack, promisedWindow },
  ];
}

export default function PredictionPanel({ artifacts }: PredictionPanelProps) {
  const cutoffs = artifacts.markov_model.slack_ratio_cutoff_rule.cutoffs;
  const delayProbs = artifacts.markov_model.handoff_delay_probabilities;
  const selectedThreshold = artifacts.threshold_selection.selected_threshold;
  const presets = useMemo(() => computeTierPresets(cutoffs), [cutoffs]);

  const [locale, setLocale] = useState<Locale>("id");
  const [orderPurchaseDate, setOrderPurchaseDate] = useState("");
  const [carrierHandoffDate, setCarrierHandoffDate] = useState("");
  const [estimatedDeliveryDate, setEstimatedDeliveryDate] = useState("");

  const [submittedDates, setSubmittedDates] = useState<{
    purchase: string;
    handoff: string;
    estimated: string;
  } | null>(null);
  const [submittedResult, setSubmittedResult] = useState<PredictionResult | null>(null);
  const [simHandoffOffset, setSimHandoffOffset] = useState<number | null>(null);
  const [hasUnsyncedEdit, setHasUnsyncedEdit] = useState(false);
  const [errorCode, setErrorCode] = useState<ValidationErrorCode | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const t = COPY[locale];

  const clearAll = () => {
    setOrderPurchaseDate("");
    setCarrierHandoffDate("");
    setEstimatedDeliveryDate("");
    setSubmittedDates(null);
    setSubmittedResult(null);
    setSimHandoffOffset(null);
    setHasUnsyncedEdit(false);
    setErrorCode(null);
  };

  const requestPrediction = async (purchase: string, handoff: string, estimated: string) => {
    setErrorCode(null);
    if (!purchase || !handoff || !estimated) {
      setErrorCode("missing_dates");
      return;
    }

    setIsSubmitting(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          order_purchase_date: purchase,
          carrier_handoff_date: handoff,
          estimated_delivery_date: estimated,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        setErrorCode(classifyDateValidationError(purchase, handoff, estimated));
        return;
      }

      const pred = data as PredictionResult;
      setSubmittedResult(pred);
      setSubmittedDates({ purchase, handoff, estimated });
      setSimHandoffOffset(pred.promised_window_days - pred.remaining_slack_days);
      setHasUnsyncedEdit(false);
    } catch {
      setErrorCode("network_error");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDateChange = (field: "purchase" | "handoff" | "estimated", value: string) => {
    const nextPurchase = field === "purchase" ? value : orderPurchaseDate;
    const nextHandoff = field === "handoff" ? value : carrierHandoffDate;
    const nextEstimated = field === "estimated" ? value : estimatedDeliveryDate;

    setOrderPurchaseDate(nextPurchase);
    setCarrierHandoffDate(nextHandoff);
    setEstimatedDeliveryDate(nextEstimated);
    setErrorCode(null);

    if (!nextPurchase && !nextHandoff && !nextEstimated) {
      setSubmittedDates(null);
      setSubmittedResult(null);
      setSimHandoffOffset(null);
      setHasUnsyncedEdit(false);
      return;
    }

    if (!nextPurchase || !nextHandoff || !nextEstimated) {
      setHasUnsyncedEdit(submittedResult !== null);
      return;
    }

    try {
      const pred = predictDeliveryRisk(nextPurchase, nextHandoff, nextEstimated);
      setSubmittedResult(pred);
      setSubmittedDates({
        purchase: nextPurchase,
        handoff: nextHandoff,
        estimated: nextEstimated,
      });
      setSimHandoffOffset(pred.promised_window_days - pred.remaining_slack_days);
      setHasUnsyncedEdit(false);
    } catch {
      setHasUnsyncedEdit(true);
    }
  };

  const applyPreset = async (handoffOffset: number, promisedWindow: number) => {
    let anchorIso = getLocalTodayIso();
    if (orderPurchaseDate.trim().length > 0) {
      try {
        parseStrictCalendarDateUtc(orderPurchaseDate, "order_purchase_date");
        anchorIso = orderPurchaseDate.trim();
      } catch {
        anchorIso = getLocalTodayIso();
      }
    }

    const anchorUtc = parseStrictCalendarDateUtc(anchorIso, "order_purchase_date");
    const handoffIso = formatUtcMsToIsoDate(anchorUtc + handoffOffset * MS_PER_DAY);
    const estimatedIso = formatUtcMsToIsoDate(anchorUtc + promisedWindow * MS_PER_DAY);

    setOrderPurchaseDate(anchorIso);
    setCarrierHandoffDate(handoffIso);
    setEstimatedDeliveryDate(estimatedIso);

    await requestPrediction(anchorIso, handoffIso, estimatedIso);
  };

  const handleSliderChange = (nextOffset: number) => {
    if (!submittedResult || !submittedDates) {
      return;
    }
    const bounded = Math.max(0, Math.min(submittedResult.promised_window_days, nextOffset));
    const purchaseUtc = parseStrictCalendarDateUtc(submittedDates.purchase, "order_purchase_date");
    const nextHandoffIso = formatUtcMsToIsoDate(purchaseUtc + bounded * MS_PER_DAY);
    setSimHandoffOffset(bounded);
    setOrderPurchaseDate(submittedDates.purchase);
    setCarrierHandoffDate(nextHandoffIso);
    setEstimatedDeliveryDate(submittedDates.estimated);
    setHasUnsyncedEdit(false);
    setErrorCode(null);
  };

  const handleSliderReset = () => {
    if (!submittedResult || !submittedDates) {
      return;
    }
    const baseOffset = submittedResult.promised_window_days - submittedResult.remaining_slack_days;
    setSimHandoffOffset(baseOffset);
    setOrderPurchaseDate(submittedDates.purchase);
    setCarrierHandoffDate(submittedDates.handoff);
    setEstimatedDeliveryDate(submittedDates.estimated);
    setHasUnsyncedEdit(false);
    setErrorCode(null);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    await requestPrediction(orderPurchaseDate, carrierHandoffDate, estimatedDeliveryDate);
  };

  const baseHandoffOffset = submittedResult
    ? submittedResult.promised_window_days - submittedResult.remaining_slack_days
    : 0;
  const clampedSimOffset =
    submittedResult && simHandoffOffset !== null
      ? Math.max(0, Math.min(submittedResult.promised_window_days, simHandoffOffset))
      : baseHandoffOffset;

  const simulated = useMemo(() => {
    if (!submittedResult || !submittedDates) {
      return null;
    }
    const purchaseUtc = parseStrictCalendarDateUtc(submittedDates.purchase, "order_purchase_date");
    const simHandoffIso = formatUtcMsToIsoDate(purchaseUtc + clampedSimOffset * MS_PER_DAY);
    const pred = predictDeliveryRisk(
      submittedDates.purchase,
      simHandoffIso,
      submittedDates.estimated
    );
    return {
      handoffIso: simHandoffIso,
      prediction: pred,
    };
  }, [submittedResult, submittedDates, clampedSimOffset]);

  const active = simulated?.prediction ?? null;
  const isHighRisk = active?.risk_category === "High Risk";
  const isWithinSafeDeadline =
    active !== null && simulated !== null && simulated.handoffIso <= active.safe_handoff_deadline;
  const isSimShifted = active !== null && clampedSimOffset !== baseHandoffOffset;
  const hasAnyInputOrResult = Boolean(
    orderPurchaseDate || carrierHandoffDate || estimatedDeliveryDate || active
  );

  const maxProbScale = useMemo(() => {
    const maxTierProb = Math.max(...Object.values(delayProbs), selectedThreshold);
    return maxTierProb * 1.15;
  }, [delayProbs, selectedThreshold]);

  const activeBarCount = active
    ? Math.max(
        1,
        Math.min(
          SPARK_BAR_COUNT,
          Math.round((active.delay_probability / maxProbScale) * SPARK_BAR_COUNT)
        )
      )
    : 0;

  const thresholdBarIdx = Math.max(
    0,
    Math.min(
      SPARK_BAR_COUNT - 1,
      Math.round((selectedThreshold / maxProbScale) * SPARK_BAR_COUNT) - 1
    )
  );

  const safeOffsetDays = active ? active.promised_window_days - active.min_safe_slack_days : 0;
  const safeMarkerPct =
    active && active.promised_window_days > 0
      ? Math.max(0, Math.min(100, (safeOffsetDays / active.promised_window_days) * 100))
      : 0;

  return (
    <div className="mx-auto flex min-h-screen max-w-5xl flex-col px-4 py-10 sm:px-6 lg:py-12">
      <header className="mb-8 flex flex-col justify-between gap-5 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight text-neutral-950">
            {t.headerTitle}
          </h1>
          <p className="mt-1.5 text-sm text-neutral-500">{t.headerSubtitle}</p>
        </div>

        <div
          role="group"
          aria-label="Language toggle"
          className="inline-flex self-start rounded-full border border-neutral-200/80 bg-white p-1 shadow-[0_1px_2px_rgba(0,0,0,0.03)] sm:self-auto"
        >
          {(["id", "en"] as const).map((code) => {
            const isSelected = locale === code;
            return (
              <button
                key={code}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setLocale(code)}
                className={`rounded-full px-3.5 py-1 text-xs font-semibold uppercase tracking-wide transition ${
                  isSelected
                    ? "bg-neutral-950 text-white"
                    : "text-neutral-500 hover:text-neutral-900"
                }`}
              >
                {code.toUpperCase()}
              </button>
            );
          })}
        </div>
      </header>

      <main className="flex-1 space-y-5">
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <section className="flex flex-col justify-between rounded-3xl border border-neutral-200/70 bg-white p-6 shadow-[0_1px_2px_rgba(0,0,0,0.03)] lg:col-span-4">
            <div>
              <div className="mb-5 flex items-center justify-between gap-2">
                <h2 className="text-base font-semibold text-neutral-950">{t.inputTitle}</h2>
                <div className="flex items-center gap-2">
                  {hasUnsyncedEdit && (
                    <span className="rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-700">
                      {t.unsyncedBadge}
                    </span>
                  )}
                  {hasAnyInputOrResult && (
                    <button
                      type="button"
                      onClick={clearAll}
                      className="text-xs font-medium text-neutral-400 transition hover:text-neutral-800"
                    >
                      {t.clearLabel}
                    </button>
                  )}
                </div>
              </div>

              <div className="mb-5 grid grid-cols-2 gap-2">
                {presets.map((preset) => (
                  <button
                    key={preset.key}
                    type="button"
                    disabled={isSubmitting}
                    onClick={() => applyPreset(preset.handoffOffset, preset.promisedWindow)}
                    className="w-full rounded-full border border-neutral-200 bg-neutral-50 px-3 py-1.5 text-center text-xs font-medium whitespace-nowrap text-neutral-700 transition hover:border-neutral-300 hover:bg-neutral-100 disabled:opacity-50"
                  >
                    {t.presets[preset.key]}
                  </button>
                ))}
              </div>

              <form onSubmit={handleSubmit} className="space-y-3.5" noValidate>
                <div>
                  <label
                    htmlFor="order_purchase_date"
                    className="mb-1 block text-xs font-medium text-neutral-500"
                  >
                    {t.purchaseLabel}
                  </label>
                  <input
                    id="order_purchase_date"
                    type="date"
                    required
                    value={orderPurchaseDate}
                    onChange={(e) => handleDateChange("purchase", e.target.value)}
                    className="w-full rounded-2xl border border-neutral-200 bg-neutral-50/60 px-3.5 py-2.5 text-sm text-neutral-950 outline-none transition focus:border-neutral-900 focus:bg-white"
                  />
                </div>

                <div>
                  <label
                    htmlFor="carrier_handoff_date"
                    className="mb-1 block text-xs font-medium text-neutral-500"
                  >
                    {t.handoffLabel}
                  </label>
                  <input
                    id="carrier_handoff_date"
                    type="date"
                    required
                    value={carrierHandoffDate}
                    onChange={(e) => handleDateChange("handoff", e.target.value)}
                    className="w-full rounded-2xl border border-neutral-200 bg-neutral-50/60 px-3.5 py-2.5 text-sm text-neutral-950 outline-none transition focus:border-neutral-900 focus:bg-white"
                  />
                </div>

                <div>
                  <label
                    htmlFor="estimated_delivery_date"
                    className="mb-1 block text-xs font-medium text-neutral-500"
                  >
                    {t.estimatedLabel}
                  </label>
                  <input
                    id="estimated_delivery_date"
                    type="date"
                    required
                    value={estimatedDeliveryDate}
                    onChange={(e) => handleDateChange("estimated", e.target.value)}
                    className="w-full rounded-2xl border border-neutral-200 bg-neutral-50/60 px-3.5 py-2.5 text-sm text-neutral-950 outline-none transition focus:border-neutral-900 focus:bg-white"
                  />
                </div>

                {errorCode && (
                  <p
                    role="alert"
                    className="rounded-2xl bg-rose-50 px-3.5 py-2 text-xs font-medium text-rose-700"
                  >
                    {t.errors[errorCode]}
                  </p>
                )}

                <button
                  type="submit"
                  disabled={isSubmitting}
                  className="mt-2 w-full rounded-full bg-neutral-950 px-5 py-3 text-sm font-medium text-white transition hover:bg-neutral-800 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {isSubmitting ? t.submitLoading : t.submitIdle}
                </button>
              </form>
            </div>
          </section>

          <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:col-span-8">
            <article className="flex flex-col justify-between rounded-3xl border border-neutral-200/70 bg-white p-6 shadow-[0_1px_2px_rgba(0,0,0,0.03)] sm:col-span-2">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <span className="flex h-9 w-9 items-center justify-center rounded-full bg-neutral-100 text-neutral-700">
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.6"
                      className="h-4 w-4"
                      aria-hidden="true"
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        d="M3 17l6-6 4 4 8-8m0 0h-5m5 0v5"
                      />
                    </svg>
                  </span>
                  <span className="text-sm font-medium text-neutral-500">{t.delayTitle}</span>
                </div>
                {active && (
                  <span
                    className={`rounded-full px-3 py-1 text-xs font-medium ${
                      isHighRisk ? "bg-rose-50 text-rose-700" : "bg-emerald-50 text-emerald-700"
                    }`}
                  >
                    {isHighRisk ? t.highRisk : t.lowRisk}
                  </span>
                )}
              </div>

              <div className="mt-5 flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
                <div>
                  <p
                    className={`text-5xl font-semibold tracking-tight tabular-nums ${
                      active ? "text-neutral-950" : "text-neutral-300"
                    }`}
                  >
                    {active ? `${active.delay_probability_percent.toFixed(2)}%` : "—"}
                  </p>
                  {!active && <p className="mt-2 text-xs text-neutral-400">{t.emptyDelayHint}</p>}
                </div>

                <div
                  className="flex h-10 w-full items-end gap-1 sm:max-w-xs"
                  aria-label={t.delayAria}
                >
                  {Array.from({ length: SPARK_BAR_COUNT }).map((_, idx) => {
                    const isFilled = active !== null && idx < activeBarCount;
                    const isThresholdTick = active !== null && idx === thresholdBarIdx;
                    const heightPct = 35 + ((idx + 1) / SPARK_BAR_COUNT) * 65;
                    return (
                      <span
                        key={idx}
                        style={{ height: `${heightPct}%` }}
                        className={`flex-1 rounded-full transition-colors ${
                          isFilled && active ? getSparkColorClass(active.state) : "bg-neutral-100"
                        } ${isThresholdTick ? "ring-1 ring-neutral-900/40 ring-offset-1" : ""}`}
                      />
                    );
                  })}
                </div>
              </div>
            </article>

            <article className="flex flex-col justify-between rounded-3xl border border-neutral-200/70 bg-white p-6 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <span className="flex h-9 w-9 items-center justify-center rounded-full bg-neutral-100 text-neutral-700">
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.6"
                      className="h-4 w-4"
                      aria-hidden="true"
                    >
                      <circle cx="12" cy="12" r="9" />
                      <path strokeLinecap="round" strokeLinejoin="round" d="M12 7v5l3 2" />
                    </svg>
                  </span>
                  <span className="text-sm font-medium text-neutral-500">{t.slackTitle}</span>
                </div>
                {active && (
                  <span
                    className={`rounded-full px-3 py-1 text-xs font-medium ${getTierPillClasses(
                      active.state
                    )}`}
                  >
                    {t.stateLabels[active.state] ?? active.state}
                  </span>
                )}
              </div>

              <div className="mt-6">
                <p
                  className={`text-4xl font-semibold tracking-tight sm:text-5xl tabular-nums ${
                    active ? "text-neutral-950" : "text-neutral-300"
                  }`}
                >
                  {active ? `${(active.remaining_slack_ratio * 100).toFixed(1)}%` : "—"}
                </p>
                <p className="mt-2 min-h-[1rem] text-xs text-neutral-500 tabular-nums">
                  {active
                    ? t.slackSubtext(active.remaining_slack_days, active.promised_window_days)
                    : ""}
                </p>
              </div>
            </article>

            <article className="flex flex-col justify-between rounded-3xl border border-neutral-200/70 bg-white p-6 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <span className="flex h-9 w-9 items-center justify-center rounded-full bg-neutral-100 text-neutral-700">
                    <svg
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.6"
                      className="h-4 w-4"
                      aria-hidden="true"
                    >
                      <rect x="3" y="5" width="18" height="16" rx="3" />
                      <path strokeLinecap="round" d="M8 3v4M16 3v4M3 10h18" />
                    </svg>
                  </span>
                  <span className="text-sm font-medium text-neutral-500">{t.deadlineTitle}</span>
                </div>
                {active && (
                  <span
                    className={`rounded-full px-3 py-1 text-xs font-medium ${
                      isWithinSafeDeadline
                        ? "bg-emerald-50 text-emerald-700"
                        : "bg-rose-50 text-rose-700"
                    }`}
                  >
                    {isWithinSafeDeadline ? t.onTrack : t.overdue}
                  </span>
                )}
              </div>

              <div className="mt-6">
                <p
                  className={`text-3xl font-semibold tracking-tight sm:text-4xl tabular-nums ${
                    active ? "text-neutral-950" : "text-neutral-300"
                  }`}
                >
                  {active ? formatShortDate(active.safe_handoff_deadline, locale) : "—"}
                </p>
                <p className="mt-2 min-h-[1rem] text-xs text-neutral-500 tabular-nums">
                  {active ? t.deadlineSubtext(active.min_safe_slack_days) : ""}
                </p>
              </div>
            </article>
          </div>
        </div>

        <section className="rounded-3xl border border-neutral-200/70 bg-white p-6 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <span className="flex h-9 w-9 items-center justify-center rounded-full bg-neutral-100 text-neutral-700">
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  className="h-4 w-4"
                  aria-hidden="true"
                >
                  <path strokeLinecap="round" d="M4 12h16M9 7v10M15 9v6" />
                </svg>
              </span>
              <h2 className="text-base font-semibold text-neutral-950">{t.simulatorTitle}</h2>
            </div>

            {active && simulated && (
              <div className="flex flex-wrap items-center gap-2 tabular-nums">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-50 px-3 py-1 text-xs font-medium text-rose-700">
                  <span className="h-1.5 w-1.5 rounded-full bg-rose-500" aria-hidden="true" />
                  {t.safeDeadlinePrefix}: {formatShortDate(active.safe_handoff_deadline, locale)}
                </span>
                <span
                  className={`rounded-full px-3.5 py-1 text-xs font-medium ${
                    isWithinSafeDeadline
                      ? "bg-neutral-100 text-neutral-900"
                      : "bg-rose-100 text-rose-800"
                  }`}
                >
                  {formatShortDate(simulated.handoffIso, locale)}
                </span>
                {isSimShifted && (
                  <button
                    type="button"
                    onClick={handleSliderReset}
                    className="rounded-full border border-neutral-200 px-3 py-1 text-xs font-medium text-neutral-600 transition hover:bg-neutral-100"
                  >
                    {t.resetLabel}
                  </button>
                )}
              </div>
            )}
          </div>

          {active && submittedResult && submittedDates ? (
            <div className="mt-6">
              <div className="relative flex h-6 items-center">
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-neutral-100">
                  <div
                    style={{ width: `${safeMarkerPct}%` }}
                    className="h-full bg-emerald-200/80"
                  />
                </div>

                <div
                  style={{ left: `${safeMarkerPct}%` }}
                  className="pointer-events-none absolute top-1/2 h-4 w-0.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-rose-500"
                />

                <input
                  type="range"
                  aria-label={t.simulatorAria}
                  min={0}
                  max={submittedResult.promised_window_days}
                  step={1}
                  value={clampedSimOffset}
                  onChange={(e) => handleSliderChange(Number(e.target.value))}
                  className="whatif-slider absolute inset-0 w-full"
                />
              </div>

              <div className="mt-3 flex items-center justify-between gap-2 text-xs tabular-nums">
                <div className="text-left">
                  <p className="font-medium text-neutral-900">{t.sliderStart}</p>
                  <p className="text-[11px] text-neutral-400">
                    {formatShortDate(submittedDates.purchase, locale)}
                  </p>
                </div>

                <div className="text-right">
                  <p className="font-medium text-neutral-900">{t.sliderEnd}</p>
                  <p className="text-[11px] text-neutral-400">
                    {formatShortDate(submittedDates.estimated, locale)}
                  </p>
                </div>
              </div>
            </div>
          ) : (
            <div className="mt-5">
              <div className="relative flex h-6 items-center opacity-45">
                <div className="h-1.5 w-full rounded-full bg-neutral-100" />
                <input
                  type="range"
                  aria-label={t.simulatorAria}
                  min={0}
                  max={10}
                  value={0}
                  disabled
                  readOnly
                  className="whatif-slider pointer-events-none absolute inset-0 w-full cursor-not-allowed"
                />
              </div>
              <p className="mt-2.5 text-xs text-neutral-400">{t.emptySimulatorHint}</p>
            </div>
          )}
        </section>
      </main>

      <footer className="mt-10 pt-4 text-center text-xs text-neutral-400">{t.footer}</footer>
    </div>
  );
}
