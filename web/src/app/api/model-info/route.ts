import { NextResponse } from "next/server";

import { getModelArtifacts } from "@/lib/model";

export async function GET() {
  const artifacts = getModelArtifacts();
  return NextResponse.json({
    schema_version: artifacts.schema_version,
    metadata: artifacts.metadata,
    slack_ratio_cutoff_rule: artifacts.markov_model.slack_ratio_cutoff_rule,
    selected_threshold: artifacts.threshold_selection.selected_threshold,
    threshold_selection: artifacts.threshold_selection,
    handoff_delay_probabilities: artifacts.markov_model.handoff_delay_probabilities,
    historical_delay_severity: artifacts.markov_model.historical_delay_severity,
    states: artifacts.markov_model.states,
    handoff_states: artifacts.markov_model.handoff_states,
    absorbing_states: artifacts.markov_model.absorbing_states,
    transition_matrix: artifacts.markov_model.transition_matrix,
    transition_counts: artifacts.markov_model.transition_counts,
    row_sums: artifacts.markov_model.row_sums,
    baseline: artifacts.baseline,
    split_summary: artifacts.split_summary,
    preprocessing_audit: artifacts.preprocessing_audit,
    test_evaluation: artifacts.test_evaluation,
  });
}
