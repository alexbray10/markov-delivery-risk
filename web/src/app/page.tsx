import PredictionPanel from "@/components/PredictionPanel";
import { getModelArtifacts } from "@/lib/model";

export default function HomePage() {
  const artifacts = getModelArtifacts();
  return <PredictionPanel artifacts={artifacts} />;
}
