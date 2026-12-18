import type { Metadata } from "next";
import { Guide } from "@/components/site/Guide";
import { SITE_URL } from "@/lib/project";

export const metadata: Metadata = {
  // Product name first, as on every page of the owner's sites, so a search result reads
  // "BioSphere AI" before it is cut short.
  title: { absolute: "BioSphere AI — Rehber: kendi bilgisayarınızda çalıştırın" },
  description: "BioSphere'i Windows, Linux ya da macOS'ta adım adım kurun ve ilk 360° turunuzu oluşturun.",
  alternates: { canonical: `${SITE_URL}/rehber` },
};

/** The step-by-step guide: BioSphere is software you run yourself, not a hosted service. */
export default function GuidePage() {
  return <Guide />;
}
