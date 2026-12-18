export type ReportKind = "lost" | "found";

export interface ReportEntry {
  id: string;
  kind: ReportKind;
  sentence: string;
  createdAt: string;
}

export interface TypoFix {
  from: string;
  to: string;
  confidence: number;
}

export interface NormalizedReport {
  category: string;
  description: string;
  colour: string;
  location: string;
  datetime: string;
}

export interface FeatureScore {
  name: string;
  value: number;
  reason: string;
}

export interface InputNeuronTrace {
  index: number;
  name: string;
  value: number;
  sensitivity_dP_dx: number;
  logit_sensitivity: number;
}

export interface HiddenNeuronTrace {
  index: number;
  pre_activation: number;
  activation: number;
  bias: number;
  output_weight: number;
  contribution_to_logit: number;
  incoming_weights: number[];
}

export interface OutputNeuronTrace {
  bias: number;
  logit: number;
  probability: number;
  likelihood_pct: number;
  threshold: number;
  notify: boolean;
}

export interface TypoInputGroupTrace {
  index: number;
  name: string;
  dim_range: string;
  value: number;
  active_dims: number;
  energy_pct: number;
  sensitivity_dP_dx: number;
  reason: string;
}

export interface TypoHiddenNeuronTrace {
  index: number;
  pre_activation: number;
  activation: number;
  bias: number;
  output_weight: number;
  contribution_to_logit: number;
  incoming_group_weights: number[];
}

export interface TypoOutputPrediction {
  index: number;
  word: string;
  bias: number;
  logit: number;
  probability: number;
  confidence_pct: number;
}

export interface TypoEvaluationRecord {
  id: string;
  side: ReportKind;
  token: string;
  applied_word: string;
  gate_status: "corrected" | "rejected_gate" | "verified_clean";
  gate_reason: string;
  neural_trace: {
    architecture: {
      input_neurons: number;
      input_groups: number;
      hidden_neurons: number;
      output_classes: number;
      hidden_activation: string;
      output_activation: string;
    };
    token: string;
    input_groups: TypoInputGroupTrace[];
    hidden_neurons: TypoHiddenNeuronTrace[];
    output_neuron: {
      target_word: string;
      target_index: number;
      bias: number;
      logit: number;
      probability: number;
      likelihood_pct: number;
      threshold: number;
      num_classes: number;
    };
    top_predictions: TypoOutputPrediction[];
  };
}

export interface ReportedPairRun {
  id: string;
  lost: ReportEntry;
  found: ReportEntry;
  status: string;
  typo_corrections: {
    lost: TypoFix[];
    found: TypoFix[];
  };
  typo_traces?: TypoEvaluationRecord[];
  normalized_lost: NormalizedReport;
  normalized_found: NormalizedReport;
  feature_breakdown: FeatureScore[];
  neural_trace: {
    architecture: {
      input_neurons: number;
      hidden_neurons: number;
      output_neurons: number;
      hidden_activation: string;
      output_activation: string;
    };
    input_neurons: InputNeuronTrace[];
    hidden_neurons: HiddenNeuronTrace[];
    output_neuron: OutputNeuronTrace;
  };
}

export interface AppBackendState {
  reports: ReportEntry[];
  pair_runs: ReportedPairRun[];
}
