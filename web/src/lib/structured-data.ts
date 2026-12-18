/**
 * The public site's JSON-LD (schema.org), rendered once by the `(site)` layout.
 *
 * The software node reuses the `@id` the owner's personal site gives this project
 * (`#work-biosphere`) and names its author by the personal site's `#person` id, so this page,
 * the project archive and the personal site describe one project by one person rather than
 * three look-alikes. The person is restated here only by name, address and profile; the full
 * description lives on www.bilalgurkansanli.com.
 */

import { SHOTS } from "@/components/site/copy";
import {
  AUTHOR,
  OWNER_PERSON_ID,
  OWNER_SITE,
  PROJECT_WORK_ID,
  REPO_URL,
  SITE_DESCRIPTION,
  SITE_URL,
} from "@/lib/project";

const WEBSITE_ID = `${SITE_URL}/#website`;

export const SITE_JSON_LD = {
  "@context": "https://schema.org",
  "@graph": [
    {
      "@type": "WebSite",
      "@id": WEBSITE_ID,
      url: SITE_URL,
      name: "BioSphere AI",
      description: SITE_DESCRIPTION,
      inLanguage: ["tr", "en"],
      publisher: { "@id": OWNER_PERSON_ID },
      about: { "@id": PROJECT_WORK_ID },
    },
    {
      "@type": "SoftwareApplication",
      "@id": PROJECT_WORK_ID,
      name: "BioSphere AI",
      description: SITE_DESCRIPTION,
      url: SITE_URL,
      applicationCategory: "MultimediaApplication",
      operatingSystem: "Windows, Linux, macOS",
      softwareRequirements: "Python 3.11–3.13, Node.js 22+, FFmpeg 6+",
      license: "https://spdx.org/licenses/MIT.html",
      isAccessibleForFree: true,
      image: `${SITE_URL}/brand/logo-mark.png`,
      screenshot: SHOTS.map((shot) => `${SITE_URL}${shot.src}`),
      author: { "@id": OWNER_PERSON_ID },
      creator: { "@id": OWNER_PERSON_ID },
      sameAs: [REPO_URL],
      subjectOf: { "@id": WEBSITE_ID },
    },
    {
      "@type": "Person",
      "@id": OWNER_PERSON_ID,
      name: AUTHOR.name,
      url: `${OWNER_SITE}/`,
      sameAs: [AUTHOR.url],
    },
  ],
} as const;

/** The graph as a `<script type="application/ld+json">` body, with `<` escaped. */
export const siteJsonLdHtml = (): string => JSON.stringify(SITE_JSON_LD).replace(/</g, "\\u003c");
